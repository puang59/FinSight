"""Evaluation runner: retrieval ablations (no LLM) and end-to-end answer evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from finsight.config import AppConfig, get_config
from finsight.eval.dataset import EvalRecord, get_split
from finsight.eval.retrieval_metrics import aggregate, evaluate_ranking
from finsight.utils.logging_setup import setup_logging

log = logging.getLogger(__name__)
KS = (1, 3, 5, 10)


@dataclass
class RetrievalExperiment:
    """One retrieval configuration to evaluate."""

    group: str
    name: str
    strategy: str
    mode: str
    embed_model: str | None = None
    k_candidates: int | None = None
    rerank_top_n: int | None = None
    bm25_overrides: dict[str, Any] = field(default_factory=dict)
    reranker_overrides: dict[str, Any] = field(default_factory=dict)


def default_experiments(cfg: AppConfig) -> list[RetrievalExperiment]:
    """The retrieval ablation grid from the brief."""
    best = "structure_512"
    exps = [
        RetrievalExperiment("chunking", s, s, "hybrid_rerank")
        for s in ("fixed_256", "fixed_512", "recursive_512", "structure_512", "structure_1024")
    ]
    exps += [
        RetrievalExperiment("mode", m, best, m)
        for m in ("dense", "bm25", "hybrid", "hybrid_rerank")
    ]
    exps += [
        RetrievalExperiment("context_header", "header_on", best, "hybrid_rerank"),
        RetrievalExperiment("context_header", "header_off", "structure_512_nohdr", "hybrid_rerank"),
    ]
    exps += [
        RetrievalExperiment("embedder", f"{m.split('/')[-1]}_{mode}", best, mode, embed_model=m)
        for m in ("BAAI/bge-small-en-v1.5", "BAAI/bge-base-en-v1.5")
        for mode in ("dense", "hybrid_rerank")
    ]
    exps += [
        RetrievalExperiment(
            "rerank_pool",
            f"pool_{n}",
            best,
            "hybrid_rerank",
            k_candidates=max(n, cfg.retrieval.k_candidates),
            rerank_top_n=n,
        )
        for n in (10, 20, 30, 50)
    ]
    bge, mini = "BAAI/bge-reranker-base", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    exps += [
        RetrievalExperiment(
            "reranker",
            f"{name}_{fusion}",
            best,
            "hybrid_rerank",
            reranker_overrides={"model": model, "fusion": fusion},
        )
        for name, model in (("bge-base", bge), ("minilm", mini))
        for fusion in ("replace", "rrf")
    ]
    # combine the best settings from the groups above (all chosen on dev)
    exps += [
        RetrievalExperiment(
            "combined",
            f"{strat}|{name}-{fu}|pool{n}",
            strat,
            "hybrid_rerank",
            rerank_top_n=n,
            reranker_overrides={"model": model, "fusion": fu},
        )
        for strat in ("structure_512", "recursive_512")
        for name, model, fu, n in (
            ("bge-base", bge, "replace", 20),
            ("minilm", mini, "rrf", 20),
            ("minilm", mini, "replace", 20),
        )
    ]
    exps += [
        RetrievalExperiment(
            "bm25_stemming", f"stem_{s}", best, "bm25", bm25_overrides={"stemming": s}
        )
        for s in (False, True)
    ]
    return exps


def _retriever_for(
    cfg: AppConfig, exp: RetrievalExperiment, cache: dict[tuple, Any]
):  # noqa: ANN202
    from finsight.index.bm25_store import BM25Store
    from finsight.index.build import bm25_path
    from finsight.retrieval.retriever import Retriever

    key = (
        exp.strategy,
        exp.embed_model,
        json.dumps(exp.bm25_overrides, sort_keys=True),
        json.dumps(exp.reranker_overrides, sort_keys=True),
    )
    if key not in cache:
        bm25 = BM25Store.load(bm25_path(cfg, exp.strategy))
        if exp.bm25_overrides:
            new_cfg = cfg.retrieval.bm25.model_copy(update=exp.bm25_overrides)
            rebuilt = BM25Store(new_cfg)
            rebuilt.build(bm25.chunks)
            bm25 = rebuilt
        r = Retriever(cfg, exp.strategy, embed_model=exp.embed_model, bm25=bm25)
        if exp.reranker_overrides:
            from finsight.retrieval.rerank import Reranker

            rcfg = cfg.retrieval.reranker.model_copy(update=exp.reranker_overrides)
            r.reranker = Reranker(rcfg, r.embedder.cfg.device)
            r.cfg = cfg.model_copy(deep=True)
            r.cfg.retrieval.reranker = rcfg
        cache[key] = r
    return cache[key]


def run_retrieval_eval(
    cfg: AppConfig, records: list[EvalRecord], experiments: list[RetrievalExperiment]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run each experiment over answerable records; returns (summary rows, per-category rows)."""
    answerable = [r for r in records if r.answerable and r.gold_evidence]
    cache: dict[tuple, Any] = {}
    summary: list[dict[str, Any]] = []
    per_cat: list[dict[str, Any]] = []
    for exp in experiments:
        retriever = _retriever_for(cfg, exp, cache)
        retriever.search("warmup query", mode=exp.mode, k=10)
        rows: list[dict[str, float]] = []
        by_cat: dict[str, list[dict[str, float]]] = defaultdict(list)
        latencies: list[float] = []
        for r in answerable:
            res = retriever.search(
                r.question,
                mode=exp.mode,
                k=max(KS),
                k_candidates=exp.k_candidates,
                rerank_top_n=exp.rerank_top_n,
            )
            ranked = [s.chunk for s in res.results]
            m = evaluate_ranking(ranked, r.gold_evidence, KS)
            rows.append(m)
            by_cat[r.category].append(m)
            latencies.append(res.latency_ms["total"])
        agg = aggregate(rows)
        row = {
            "group": exp.group,
            "config": exp.name,
            "strategy": exp.strategy,
            "mode": exp.mode,
            "embedder": exp.embed_model or cfg.retrieval.embedder.model,
            "n_queries": len(rows),
            **{k: round(v, 4) for k, v in agg.items()},
            "latency_p50_ms": round(statistics.median(latencies), 1),
            "latency_p95_ms": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 1),
        }
        summary.append(row)
        for cat, cat_rows in sorted(by_cat.items()):
            a = aggregate(cat_rows)
            per_cat.append(
                {
                    "group": exp.group,
                    "config": exp.name,
                    "category": cat,
                    "n": len(cat_rows),
                    **{k: round(v, 4) for k, v in a.items()},
                }
            )
        log.info(
            "%-15s %-28s hit@5=%.3f recall@5=%.3f mrr=%.3f p50=%.0fms",
            exp.group,
            exp.name,
            agg["hit@5"],
            agg["recall@5"],
            agg["mrr"],
            row["latency_p50_ms"],
        )
    return summary, per_cat


def _merge(path: Path, new: list[dict[str, Any]], groups: list[str]) -> list[dict[str, Any]]:
    """Existing CSV rows of other groups + the new rows (group order preserved)."""
    if not path.exists():
        return new
    with path.open() as f:
        old = [r for r in csv.DictReader(f) if r["group"] not in groups]
    keys = list(new[0].keys()) if new else []

    def num(v: str) -> Any:
        try:
            return float(v)
        except ValueError:
            return v

    return [{k: num(r.get(k, "")) for k in keys} for r in old] + new


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write dict rows to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot_retrieval(rows: list[dict[str, Any]], path: Path) -> None:
    """Grouped bar chart of Hit@1 / Recall@5 / MRR per experiment group."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = list(dict.fromkeys(r["group"] for r in rows))
    fig, axes = plt.subplots(len(groups), 1, figsize=(10, 2.6 * len(groups)))
    metrics = [("hit@1", "#4C78A8"), ("recall@5", "#F58518"), ("mrr", "#54A24B")]
    for ax, g in zip(axes, groups, strict=True):
        sub = [r for r in rows if r["group"] == g]
        x = range(len(sub))
        w = 0.27
        for i, (m, color) in enumerate(metrics):
            ax.bar([xi + (i - 1) * w for xi in x], [r[m] for r in sub], w, label=m, color=color)
        ax.set_xticks(list(x), [r["config"] for r in sub], fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(g, fontsize=10, loc="left")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(ncol=3, fontsize=8, loc="upper right")
    fig.suptitle("Retrieval ablation (dev split)", fontsize=12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["retrieval", "e2e"], required=True)
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--groups", nargs="*", help="retrieval experiment groups to run")
    ap.add_argument("--config", default="D", help="e2e config name (A-D)")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    cfg = get_config()
    setup_logging(cfg.env.log_level)
    records = get_split(cfg.path("data/eval/eval_set.jsonl"), args.split)
    if args.limit:
        records = records[: args.limit]
    reports = cfg.path("reports")
    if args.mode == "retrieval":
        exps = default_experiments(cfg)
        if args.groups:
            exps = [e for e in exps if e.group in args.groups]
        summary, per_cat = run_retrieval_eval(cfg, records, exps)
        suffix = "" if args.split == "dev" else f"_{args.split}"
        if args.groups:  # merge into existing results instead of overwriting other groups
            summary = _merge(
                reports / "metrics" / f"retrieval_ablation{suffix}.csv", summary, args.groups
            )
            per_cat = _merge(
                reports / "metrics" / f"retrieval_by_category{suffix}.csv", per_cat, args.groups
            )
        write_csv(reports / "metrics" / f"retrieval_ablation{suffix}.csv", summary)
        write_csv(reports / "metrics" / f"retrieval_by_category{suffix}.csv", per_cat)
        plot_retrieval(summary, reports / "figures" / f"retrieval_ablation{suffix}.png")
    else:
        from finsight.eval.ablation import run_e2e_cli

        run_e2e_cli(cfg, records, args.config, args.split)


if __name__ == "__main__":
    main()
