"""End-to-end ablation (configs A-D), threshold tuning, failure analysis and charts.

Runs are resumable: answered questions are appended to reports/metrics/e2e_runs/<split>_<cfg>.jsonl
and LLM responses are disk-cached, so free-tier daily limits just pause the run.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import time
from pathlib import Path
from typing import Any

from finsight.config import AppConfig, get_config
from finsight.eval.dataset import EvalRecord, get_split
from finsight.eval.generation_metrics import (
    abstention_prf,
    citation_accuracy,
    false_premise_handled,
    numeric_accuracy,
)
from finsight.eval.retrieval_metrics import relevant
from finsight.utils.logging_setup import setup_logging
from finsight.utils.timing import percentile

log = logging.getLogger(__name__)

CONFIGS: dict[str, dict[str, Any]] = {
    "A": {
        "label": "A naive",
        "strategy": "fixed_512",
        "mode": "dense",
        "guardrails": False,
        "prompt": "naive",
    },
    "B": {
        "label": "B hybrid",
        "strategy": None,  # None = the dev-selected default chunking
        "mode": "hybrid",
        "guardrails": False,
        "prompt": "grounded",
    },
    "C": {
        "label": "C +rerank",
        "strategy": None,
        "mode": "hybrid_rerank",
        "guardrails": False,
        "prompt": "grounded",
    },
    "D": {
        "label": "D final",
        "strategy": None,
        "mode": "hybrid_rerank",
        "guardrails": True,
        "prompt": "grounded",
    },
}


def runs_dir(cfg: AppConfig) -> Path:
    """reports/metrics/e2e_runs/."""
    d = cfg.path("reports/metrics/e2e_runs")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open() if line.strip()]


def run_config(
    cfg: AppConfig,
    records: list[EvalRecord],
    name: str,
    split: str,
    wait_quota_hours: float = 0.0,
) -> list[dict]:
    """Answer every record with config `name` (resumable); returns all rows for the split."""
    from finsight.generation.answer import Answerer, AnswerSettings
    from finsight.generation.llm_client import LLMClient
    from finsight.generation.providers import ProviderError
    from finsight.retrieval.retriever import Retriever

    spec = CONFIGS[name]
    cfg.llm.use_cache = True
    path = runs_dir(cfg) / f"{split}_{name}.jsonl"
    done = {r["qid"] for r in _load_rows(path)}
    todo = [r for r in records if r.qid not in done]
    log.info("config %s: %d done, %d to go", name, len(done), len(todo))
    if todo:
        retriever = Retriever(cfg, spec["strategy"] or cfg.retrieval.default_strategy)
        answerer = Answerer(cfg, retriever, LLMClient(cfg))
        settings = AnswerSettings(
            mode=spec["mode"], guardrails=spec["guardrails"], prompt=spec["prompt"]
        )
        with path.open("a") as f:
            deadline = time.time() + wait_quota_hours * 3600
            for rec in todo:
                res = None
                while res is None:
                    try:
                        res = answerer.answer(rec.question, settings=settings)
                    except ProviderError as e:
                        if e.retryable and time.time() < deadline:
                            log.warning("quota exhausted at %s; sleeping 10 min", rec.qid)
                            time.sleep(600)
                            continue
                        log.error(
                            "stopping %s at %s (provider error, likely quota): %s",
                            name,
                            rec.qid,
                            str(e)[:200],
                        )
                        break
                if res is None:
                    break
                f.write(json.dumps(_row(rec, res, name), ensure_ascii=False) + "\n")
                f.flush()
    return _load_rows(path)


def _row(rec: EvalRecord, res: Any, name: str) -> dict[str, Any]:
    chunks = res.context_chunks
    return {
        "qid": rec.qid,
        "config": name,
        "category": rec.category,
        "question": rec.question,
        "answerable": rec.answerable,
        "gold_answer": rec.gold_answer,
        "answer": res.answer,
        "abstained": res.abstained,
        "flags": res.flags,
        "citations": [
            {k: c[k] for k in ("source_id", "doc_id", "page", "page_end", "chunk_id")}
            for c in res.citations
        ],
        "numeric_accuracy": (
            numeric_accuracy(res.answer, rec.gold_numbers)
            if rec.answerable and not res.abstained and rec.category != "adversarial"
            else (0.0 if rec.gold_numbers and rec.category != "adversarial" else None)
        ),
        "citation_accuracy": citation_accuracy(res.citations, rec),
        "citation_coverage": res.citation_coverage if not res.abstained else None,
        "false_premise_handled": false_premise_handled(res.answer, res.abstained, rec),
        "retrieval_hit": (
            any(relevant(c, rec.gold_evidence) for c in chunks) if rec.gold_evidence else None
        ),
        "top_score": res.top_score,
        "latency_ms": res.latency_ms,
        "tokens": res.tokens,
        "est_cost_usd": res.est_cost_usd,
        "model": res.model,
        "prompt_version": res.prompt_version,
        "contexts": [c["display_text"] for c in chunks],
        "context_ids": [c["chunk_id"] for c in chunks],
    }


def _mean(vals: list[float | None]) -> float | None:
    v = [x for x in vals if x is not None]
    return round(sum(v) / len(v), 4) if v else None


def summarize(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    """Aggregate one config's rows into the ablation table row."""
    answered = [r for r in rows if not r["abstained"]]
    lat = [r["latency_ms"].get("total", 0.0) for r in rows]
    llm_lat = [r["latency_ms"].get("llm", 0.0) for r in rows if r["latency_ms"].get("llm")]
    prf = abstention_prf([(not r["answerable"], r["abstained"]) for r in rows])
    out: dict[str, Any] = {
        "config": CONFIGS[name]["label"],
        "n": len(rows),
        "numeric_accuracy": _mean([r["numeric_accuracy"] for r in rows]),
        "citation_accuracy": _mean([r["citation_accuracy"] for r in rows]),
        "citation_coverage": _mean([r["citation_coverage"] for r in answered]),
        "false_premise_handled": _mean([r["false_premise_handled"] for r in rows]),
        **{k: round(v, 4) for k, v in prf.items()},
        "answer_rate_answerable": _mean(
            [0.0 if r["abstained"] else 1.0 for r in rows if r["answerable"]]
        ),
        "unsupported_number_rate": _mean(
            [1.0 if "unsupported_number" in r["flags"] else 0.0 for r in answered]
        ),
    }
    out["ragas_n"] = sum(1 for r in rows if r.get("ragas"))  # RAGAS covers answered rows only
    for m in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
        out[m] = _mean([r.get("ragas", {}).get(m) for r in rows])
    out.update(
        {
            "latency_p50_ms": round(statistics.median(lat), 1) if lat else None,
            "latency_p95_ms": round(percentile(lat, 95), 1) if lat else None,
            "llm_latency_p50_ms": round(statistics.median(llm_lat), 1) if llm_lat else None,
            "mean_tokens_in": _mean([r["tokens"]["in"] for r in rows]),
            "mean_tokens_out": _mean([r["tokens"]["out"] for r in rows]),
            "cost_per_100_usd": round(
                100 * sum(r["est_cost_usd"] for r in rows) / max(1, len(rows)), 4
            ),
        }
    )
    return out


def add_ragas(
    cfg: AppConfig, split: str, name: str, limit: int | None = None
) -> None:  # pragma: no cover
    """Score saved rows with RAGAS (answered, answerable rows only); writes scores back."""
    from finsight.eval.generation_metrics import RagasScorer

    path = runs_dir(cfg) / f"{split}_{name}.jsonl"
    rows = _load_rows(path)
    scorer = RagasScorer(cfg)
    n = 0
    for r in rows:
        if r.get("ragas") or r["abstained"] or not r["answerable"] or not r["contexts"]:
            continue
        if limit is not None and n >= limit:
            break
        r["ragas"] = scorer.score(r["question"], r["answer"], r["contexts"], r["gold_answer"])
        r["ragas_judge"] = scorer.judge_model
        n += 1
        path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
        log.info("RAGAS %s %s: %s", name, r["qid"], r["ragas"])


# ------------------------------------------------------------- threshold tuning
def tune_threshold(cfg: AppConfig, records: list[EvalRecord]) -> dict[str, Any]:
    """Abstention F1 vs pre-generation threshold on the top reranker probability (no LLM)."""
    from finsight.retrieval.retriever import Retriever

    retriever = Retriever(cfg, cfg.retrieval.default_strategy)
    scores = []
    for r in records:
        res = retriever.search(r.question, mode="hybrid_rerank", k=5)
        scores.append((not r.answerable, res.top_rerank_score or 0.0, r.qid))
    grid = [round(x * 0.01, 2) for x in range(0, 61)]
    curve = []
    for t in grid:
        prf = abstention_prf([(should, s < t) for should, s, _ in scores])
        answerable_kept = [s >= t for should, s, _ in scores if not should]
        curve.append(
            {
                "threshold": t,
                **prf,
                "answerable_kept": sum(answerable_kept) / max(1, len(answerable_kept)),
            }
        )
    # best F1; tie-break: keep more answerable questions, then the lower threshold
    best = max(
        curve, key=lambda c: (round(c["abstention_f1"], 6), c["answerable_kept"], -c["threshold"])
    )
    return {
        "best": best,
        "curve": curve,
        "scores": [{"qid": q, "unanswerable": u, "top_score": round(s, 4)} for u, s, q in scores],
    }


def plot_threshold(result: dict[str, Any], path: Path) -> None:
    """Abstention precision/recall/F1 + answerable-kept vs threshold."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = result["curve"]
    x = [p["threshold"] for p in c]
    fig, ax = plt.subplots(figsize=(7, 4))
    for key, color in (
        ("abstention_precision", "#4C78A8"),
        ("abstention_recall", "#F58518"),
        ("abstention_f1", "#54A24B"),
        ("answerable_kept", "#B279A2"),
    ):
        ax.plot(x, [p[key] for p in c], label=key.replace("abstention_", ""), color=color)
    ax.axvline(result["best"]["threshold"], ls="--", color="grey")
    ax.set_xlabel("pre-generation threshold on sigmoid(top rerank score)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.set_title(f"Abstention threshold tuning (dev) - chosen {result['best']['threshold']}")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# -------------------------------------------------------------------- failures
def label_failure(r: dict[str, Any]) -> str:
    """Heuristic failure label (reviewed by hand in the notebook)."""
    if r["answerable"] and r["abstained"]:
        return "retrieval_miss" if r.get("retrieval_hit") is False else "over_abstention"
    if r.get("retrieval_hit") is False:
        return "retrieval_miss"
    if "unsupported_number" in r["flags"]:
        return "hallucinated_number"
    if r.get("numeric_accuracy") == 0.0:
        return (
            "wrong_period"
            if any(y in r["answer"] for y in ("2023", "2024", "2026"))
            else ("table_parse_error")
        )
    if not r["answerable"] and not r["abstained"]:
        return "other"
    return "other"


def failure_score(r: dict[str, Any]) -> float:
    """Lower = worse."""
    s = 1.0
    if r.get("numeric_accuracy") == 0.0:
        s -= 0.6
    faith = r.get("ragas", {}).get("faithfulness")
    if faith is not None:
        s -= 0.5 * (1 - faith)
    if r["answerable"] and r["abstained"]:
        s -= 0.5
    if not r["answerable"] and not r["abstained"] and r["category"] == "unanswerable":
        s -= 0.7
    if r.get("false_premise_handled") == 0.0:
        s -= 0.5
    ca = r.get("citation_accuracy")
    if ca is not None and ca < 1.0:
        s -= 0.3 * (1 - ca)
    if "unsupported_number" in r.get("flags", []):
        s -= 0.2
    return s


def write_failures(rows: list[dict[str, Any]], path: Path, n: int = 15) -> list[dict]:
    """The n worst cases with a failure_reason label."""
    worst = sorted([r for r in rows if failure_score(r) < 1.0], key=failure_score)[:n]
    reviewed_path = path.parent / "failure_labels.json"  # hand-reviewed labels override heuristics
    reviewed = json.loads(reviewed_path.read_text()) if reviewed_path.exists() else {}
    out = []
    for r in worst:
        key = f"{r.get('split', '')}:{r['qid']}"
        manual = reviewed.get(key) or reviewed.get(r["qid"]) or {}
        out.append(
            {
                k: r.get(k)
                for k in (
                    "qid",
                    "config",
                    "category",
                    "question",
                    "gold_answer",
                    "answer",
                    "abstained",
                    "flags",
                    "numeric_accuracy",
                    "citation_accuracy",
                    "retrieval_hit",
                    "top_score",
                    "split",
                )
            }
            | {
                "failure_reason": manual.get("label", label_failure(r)),
                "heuristic_label": label_failure(r),
                "note": manual.get("note", ""),
                "score": round(failure_score(r), 3),
            }
        )
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out))
    return out


# ----------------------------------------------------------------------- charts
def plot_e2e(summary: list[dict[str, Any]], path: Path) -> None:
    """Grouped bars per metric, one bar per config."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [
        "numeric_accuracy",
        "citation_accuracy",
        "abstention_f1",
        "false_premise_handled",
        "faithfulness",
        "answer_relevancy",
        "context_recall",
    ]
    metrics = [m for m in metrics if any(s.get(m) is not None for s in summary)]
    colors = ["#BAB0AC", "#4C78A8", "#F58518", "#54A24B"]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    w = 0.8 / max(1, len(summary))
    for i, s in enumerate(summary):
        ax.bar(
            [j + i * w for j in range(len(metrics))],
            [s.get(m) or 0 for m in metrics],
            w,
            label=s["config"],
            color=colors[i % len(colors)],
        )
    ax.set_xticks(
        [j + w * (len(summary) - 1) / 2 for j in range(len(metrics))],
        [m.replace("_", "\n") for m in metrics],
        fontsize=8,
    )
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, ncol=4)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("End-to-end ablation (dev): naive -> final")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_latency(rows: list[dict[str, Any]], path: Path) -> None:
    """Median latency per stage for the final config."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stages = ["retrieve", "rerank", "llm"]
    med = [statistics.median([r["latency_ms"].get(s, 0.0) for r in rows]) for s in stages]
    p95 = [percentile([r["latency_ms"].get(s, 0.0) for r in rows], 95) for s in stages]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(stages, p95, color="#E0E0E0", label="p95")
    ax.barh(stages, med, color="#4C78A8", label="p50")
    for i, (m, p) in enumerate(zip(med, p95, strict=True)):
        ax.text(p, i, f"  p50 {m:.0f} / p95 {p:.0f} ms", va="center", fontsize=8)
    ax.set_xlabel("ms")
    ax.set_title("Latency per stage (final config, CPU)")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_xlim(0, max(p95) * 1.6 if p95 else 1)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# -------------------------------------------------------------------------- CLI
def run_e2e_cli(cfg: AppConfig, records: list[EvalRecord], config: str, split: str) -> None:
    """Used by `make eval-e2e`: answer + summarize one config on a split."""
    rows = run_config(cfg, records, config, split)
    s = summarize([r for r in rows if r["qid"] in {x.qid for x in records}], config)
    out = cfg.path(f"reports/metrics/e2e_{split}_{config}.json")
    out.write_text(json.dumps(s, indent=2))
    log.info("summary %s", json.dumps(s, indent=2))


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--configs", default="A,B,C,D")
    ap.add_argument("--ragas", default="", help="configs to score with RAGAS, e.g. 'A,D'")
    ap.add_argument("--ragas-limit", type=int, default=None)
    ap.add_argument("--tune-threshold", action="store_true")
    ap.add_argument("--report-only", action="store_true", help="re-aggregate saved runs")
    ap.add_argument(
        "--wait-quota-hours",
        type=float,
        default=0.0,
        help="on free-tier daily limits, sleep and resume for up to N hours",
    )
    args = ap.parse_args()
    cfg = get_config()
    setup_logging(cfg.env.log_level)
    records = get_split(cfg.path("data/eval/eval_set.jsonl"), args.split)
    metrics_dir = cfg.path("reports/metrics")
    figs = cfg.path("reports/figures")
    figs.mkdir(parents=True, exist_ok=True)

    if args.tune_threshold:
        if args.split != "dev":
            raise SystemExit("threshold tuning is only allowed on the dev split")
        res = tune_threshold(cfg, records)
        (metrics_dir / "abstention_threshold.json").write_text(json.dumps(res, indent=2))
        plot_threshold(res, figs / "abstention_threshold_curve.png")
        log.info("best threshold: %s", res["best"])
        return

    names = [c.strip() for c in args.configs.split(",") if c.strip()]
    all_rows: dict[str, list[dict]] = {}
    for name in names:
        rows = _load_rows(runs_dir(cfg) / f"{args.split}_{name}.jsonl")
        if not args.report_only:
            rows = run_config(cfg, records, name, args.split, args.wait_quota_hours)
        all_rows[name] = rows
    for name in [c for c in args.ragas.split(",") if c]:
        add_ragas(cfg, args.split, name, args.ragas_limit)
        all_rows[name] = _load_rows(runs_dir(cfg) / f"{args.split}_{name}.jsonl")

    # Compare configs on the same questions: if some runs are incomplete (free-tier daily
    # quota), restrict every config to the qids answered by all of them.
    present = [n for n in names if all_rows[n]]
    common = (
        set.intersection(*[{r["qid"] for r in all_rows[n]} for n in present]) if present else set()
    )
    paired = {n: [r for r in all_rows[n] if r["qid"] in common] for n in present}
    if any(len(paired[n]) < len(all_rows[n]) for n in present):
        log.warning("incomplete runs: comparing %d common questions", len(common))
    summary = [summarize(paired[n], n) for n in present]
    if args.split == "dev" and "D" in all_rows and all_rows["D"]:
        full = summarize(all_rows["D"], "D")
        full["config"] = "D final (all dev)"
        (metrics_dir / "e2e_dev_D_full.json").write_text(json.dumps(full, indent=2) + "\n")
    if args.split == "dev":
        import csv

        with (metrics_dir / "e2e_ablation.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            w.writeheader()
            w.writerows(summary)
        plot_e2e(summary, figs / "e2e_ablation.png")
    else:
        (metrics_dir / "test_final.json").write_text(json.dumps(summary, indent=2))
    final = all_rows.get("D") or next(iter(all_rows.values()))
    plot_latency(final, figs / "latency_breakdown.png")
    # failure analysis pools the final config's answers on dev and test
    pool = []
    for split_name in ("dev", "test"):
        for r in _load_rows(runs_dir(cfg) / f"{split_name}_D.jsonl"):
            pool.append({**r, "split": split_name})
    write_failures(pool or final, metrics_dir / "failures.jsonl")
    for s in summary:
        log.info("%s", json.dumps(s))


if __name__ == "__main__":
    main()
