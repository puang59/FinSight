"""Render README/SYSTEM_CARD result tables from reports/ (so the docs never show stale numbers).

Replaces the content between `<!-- METRICS:<name> -->` and `<!-- /METRICS:<name> -->` markers.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "reports" / "metrics"


INT_KEYS = {"n", "ragas_n", "Cases"}
MS_KEYS = {"latency_p50_ms", "latency_p95_ms", "llm_latency_p50_ms"}


def _fmt(v: object, pct: bool = False, key: str = "") -> str:
    if v in (None, ""):
        return "–"
    if key in INT_KEYS or key in MS_KEYS:
        try:
            return f"{float(v):,.0f}"  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return str(v)
    try:
        f = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return str(v)
    return f"{f:.3f}" if not pct else f"{f * 100:.1f}%"


def table(rows: list[dict], cols: list[tuple[str, str]]) -> str:
    """Markdown table from dict rows; cols = [(key, header)]."""
    head = "| " + " | ".join(h for _, h in cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    body = [
        "| "
        + " | ".join(
            _fmt(r.get(k), key=k) if k not in ("config", "group", "category") else str(r.get(k, ""))
            for k, _ in cols
        )
        + " |"
        for r in rows
    ]
    return "\n".join([head, sep, *body])


def retrieval_table() -> str:
    rows = list(csv.DictReader((M / "retrieval_ablation.csv").open()))
    return table(
        rows,
        [
            ("group", "Experiment"),
            ("config", "Config"),
            ("hit@1", "Hit@1"),
            ("hit@5", "Hit@5"),
            ("recall@5", "Recall@5"),
            ("mrr", "MRR"),
            ("ndcg@5", "nDCG@5"),
            ("latency_p50_ms", "p50 ms"),
        ],
    )


def e2e_table() -> str:
    rows = list(csv.DictReader((M / "e2e_ablation.csv").open()))
    return table(
        rows,
        [
            ("config", "Config"),
            ("n", "n"),
            ("ragas_n", "RAGAS n"),
            ("faithfulness", "Faithfulness"),
            ("answer_relevancy", "Answer rel."),
            ("context_recall", "Ctx recall"),
            ("numeric_accuracy", "Numeric acc."),
            ("citation_accuracy", "Citation acc."),
            ("abstention_f1", "Abstention F1"),
            ("false_premise_handled", "Adversarial pass"),
            ("latency_p50_ms", "p50 ms"),
            ("cost_per_100_usd", "$ / 100 q"),
        ],
    )


def test_table() -> str:
    rows = json.loads((M / "test_final.json").read_text())
    return e2e_table_from(rows)


def e2e_table_from(rows: list[dict]) -> str:
    return table(
        rows,
        [
            ("config", "Config"),
            ("n", "n"),
            ("ragas_n", "RAGAS n"),
            ("faithfulness", "Faithfulness"),
            ("answer_relevancy", "Answer rel."),
            ("numeric_accuracy", "Numeric acc."),
            ("citation_accuracy", "Citation acc."),
            ("citation_coverage", "Citation cov."),
            ("abstention_f1", "Abstention F1"),
            ("false_premise_handled", "Adversarial pass"),
            ("latency_p50_ms", "p50 ms"),
            ("latency_p95_ms", "p95 ms"),
        ],
    )


def failures_table() -> str:
    rows = [json.loads(line) for line in (M / "failures.jsonl").open() if line.strip()]
    from collections import Counter

    c = Counter(r["failure_reason"] for r in rows)
    return table(
        [{"category": k, "n": v} for k, v in c.most_common()],
        [("category", "Failure label"), ("n", "Cases")],
    )


RENDERERS = {
    "retrieval": retrieval_table,
    "e2e": e2e_table,
    "test": test_table,
    "failures": failures_table,
}


def render(path: Path) -> None:
    """Replace every marker block in a file."""
    text = path.read_text()
    for name, fn in RENDERERS.items():
        start, end = f"<!-- METRICS:{name} -->", f"<!-- /METRICS:{name} -->"
        if start not in text:
            continue
        try:
            body = fn()
        except FileNotFoundError:
            continue
        a = text.index(start) + len(start)
        b = text.index(end)
        text = text[:a] + "\n" + body + "\n" + text[b:]
    path.write_text(text)


if __name__ == "__main__":
    for f in ("README.md", "SYSTEM_CARD.md"):
        if (ROOT / f).exists():
            render(ROOT / f)
    print("rendered metric tables")
