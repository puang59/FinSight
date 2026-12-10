"""Dev helper: grep parsed pages + tables for a regex, printing doc/page and context.

Usage: python scripts/find_evidence.py "net interest margin" [--doc icici_mda_fy2025] [--width 200]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Print matches with context."""
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern")
    ap.add_argument("--doc", default=None)
    ap.add_argument("--width", type=int, default=160)
    ap.add_argument("--max", type=int, default=15)
    args = ap.parse_args()
    rx = re.compile(args.pattern, re.I)
    n = 0
    for f in sorted((ROOT / "data" / "parsed").glob("*.jsonl")):
        doc = f.stem.replace("_tables", "")
        if args.doc and doc != args.doc:
            continue
        for line in f.open():
            r = json.loads(line)
            text = r.get("text") or r.get("markdown", "")
            for m in rx.finditer(text):
                a, b = max(0, m.start() - args.width), m.end() + args.width
                kind = "T" if "markdown" in r else "P"
                print(f"[{doc} p{r['page']} {kind}] ...{text[a:b]}...".replace("\n", " ⏎ "))
                n += 1
                if n >= args.max:
                    return


if __name__ == "__main__":
    main()
