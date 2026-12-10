"""Monitoring report from logs/queries.jsonl + logs/feedback.jsonl (no paid tools needed).

Prints queries/day, abstention rate, flag rates, latency p50/p95 per stage, thumbs ratio and
low-confidence retrieval patterns; optionally writes reports/figures/usage.png.
  python scripts/report_usage.py [--logs logs] [--plot]
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open() if line.strip()]


def pct(values: list[float], q: float) -> float:
    """Nearest-rank percentile."""
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, round(q / 100 * (len(s) - 1)))]


def build_report(queries: list[dict], feedback: list[dict], low_score: float = 0.1) -> dict:
    """Aggregate the logs into a dict of monitoring metrics."""
    answers = [q for q in queries if q.get("endpoint") in ("/query", "/query/stream")]
    per_day = Counter(q["ts"][:10] for q in queries)
    flags = Counter(f for q in answers for f in q.get("flags", []))
    lat: dict[str, list[float]] = defaultdict(list)
    for q in answers:
        for k, v in (q.get("latency_ms") or {}).items():
            lat[k].append(float(v))
    fb = Counter(f["rating"] for f in feedback)
    low = [q for q in queries if q.get("top_score") is not None and q["top_score"] < low_score]
    return {
        "n_queries": len(queries),
        "n_answers": len(answers),
        "queries_per_day": dict(sorted(per_day.items())),
        "abstention_rate": round(
            sum(1 for q in answers if q.get("abstained")) / max(1, len(answers)), 3
        ),
        "flag_rates": {k: round(v / max(1, len(answers)), 3) for k, v in flags.items()},
        "latency_ms": {
            k: {"p50": round(statistics.median(v), 1), "p95": round(pct(v, 95), 1)}
            for k, v in lat.items()
            if v
        },
        "feedback": {
            "up": fb.get("up", 0),
            "down": fb.get("down", 0),
            "up_ratio": round(fb.get("up", 0) / max(1, sum(fb.values())), 3),
        },
        "low_confidence_retrievals": len(low),
        "low_confidence_question_hashes": Counter(q["question_hash"] for q in low).most_common(10),
    }


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=str(ROOT / "logs"))
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()
    logs = Path(args.logs)
    rep = build_report(_read(logs / "queries.jsonl"), _read(logs / "feedback.jsonl"))
    print(json.dumps(rep, indent=2))
    if args.plot and rep["queries_per_day"]:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
        days = list(rep["queries_per_day"])
        ax[0].bar(days, [rep["queries_per_day"][d] for d in days], color="#4C78A8")
        ax[0].set_title("Queries per day")
        ax[0].tick_params(axis="x", rotation=45, labelsize=7)
        stages = list(rep["latency_ms"])
        ax[1].barh(
            stages, [rep["latency_ms"][s]["p95"] for s in stages], color="#E0E0E0", label="p95"
        )
        ax[1].barh(
            stages, [rep["latency_ms"][s]["p50"] for s in stages], color="#F58518", label="p50"
        )
        ax[1].set_title("Latency per stage (ms)")
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        out = ROOT / "reports" / "figures" / "usage.png"
        fig.savefig(out, dpi=130)
        print("wrote", out)


if __name__ == "__main__":
    main()
