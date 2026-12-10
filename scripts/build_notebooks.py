"""Generate the exploration notebooks (then execute with `jupyter nbconvert --execute --inplace`)."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = """import json, sys, collections
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
import matplotlib.pyplot as plt
pd.set_option("display.max_colwidth", 120)
def jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]
"""


def nb(cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    """Build a notebook from (kind, source) pairs."""
    n = nbf.v4.new_notebook()
    n.cells = [
        nbf.v4.new_markdown_cell(s) if k == "md" else nbf.v4.new_code_cell(s) for k, s in cells
    ]
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return n


PARSING = [
    (
        "md",
        "# 01 · Parsing inspection\nRaw PyMuPDF text vs FinSight's parsed page text (reading "
        "order, header/footer removal, rupee-glyph repair, tables removed from page text).",
    ),
    (
        "code",
        SETUP + "from finsight.config import load_config\ncfg = load_config(ROOT)\n"
        "import pymupdf",
    ),
    ("md", "## Pages and tables per document"),
    (
        "code",
        """rows = []
for d in cfg.corpus.documents:
    pages = jsonl(ROOT / f"data/parsed/{d.doc_id}.jsonl")
    tables = jsonl(ROOT / f"data/parsed/{d.doc_id}_tables.jsonl")
    with pymupdf.open(ROOT / d.local_path) as pdf:
        n_pdf = pdf.page_count
    rows.append({"doc_id": d.doc_id, "pdf_pages": n_pdf, "parsed_pages": len(pages),
                 "tables": len(tables), "pages_with_tables": sum(p["has_tables"] for p in pages),
                 "scanned_pages": sum(p.get("is_scanned", False) for p in pages)})
df = pd.DataFrame(rows)
assert (df.pdf_pages == df.parsed_pages).all(), "page counts must match the PDFs"
df.loc["total"] = df.sum(numeric_only=True)
df""",
    ),
    ("md", "## Five sample pages: raw vs parsed"),
    (
        "code",
        """samples = [("icici_mda_fy2025", 4), ("hdfc_ar_fy2025", 15), ("rbi_gold_2025", 7),
           ("icici_fs_fy2025", 41), ("kotak_pl_agreement", 9)]
for doc_id, page in samples:
    d = cfg.corpus.by_id()[doc_id]
    with pymupdf.open(ROOT / d.local_path) as pdf:
        raw = pdf[page - 1].get_text()
    parsed = next(p for p in jsonl(ROOT / f"data/parsed/{doc_id}.jsonl") if p["page"] == page)
    print(f"===== {doc_id} p.{page} | section: {parsed['section_path']!r}")
    print("--- RAW (first 500 chars)\\n" + raw[:500])
    print("--- PARSED (first 500 chars)\\n" + parsed["text"][:500] + "\\n")""",
    ),
    (
        "md",
        "## Header/footer removal effect\nLines repeated at the same position on >50% of odd "
        "or even pages are dropped (running heads alternate on mirrored layouts).",
    ),
    (
        "code",
        """from finsight.ingest.parse_pdf import page_blocks, find_repeated_lines
d = cfg.corpus.by_id()["icici_mda_fy2025"]
with pymupdf.open(ROOT / d.local_path) as pdf:
    pages = [(p.rect.height, page_blocks(p)) for p in pdf]
rep = find_repeated_lines(pages, cfg.ingest.parse)
pd.DataFrame(sorted(rep), columns=["zone/position", "line signature"])""",
    ),
    ("md", "## Five sample tables (Markdown)"),
    (
        "code",
        """for doc_id, page in [("icici_mda_fy2025", 4), ("rbi_gold_2025", 7), ("icici_fs_fy2025", 41),
                     ("hdfc_ar_fy2025", 502), ("icici_mda_fy2024", 4)]:
    for t in jsonl(ROOT / f"data/parsed/{doc_id}_tables.jsonl"):
        if t["page"] == page:
            print(f"===== {doc_id} p.{page} #{t['table_index']} caption={t['caption'][:60]!r}")
            print(t["markdown"][:700], "\\n")
            break""",
    ),
    (
        "md",
        "**Observations.** PyMuPDF `find_tables` keeps row labels and merged headers that "
        "pdfplumber's default settings dropped on these reports, so it is the default engine. "
        "Remaining issues: unit rows (`₹ crore`) sometimes become the header row; "
        "infographic pages yield short fragments; RBI PDFs put every line in its own block.",
    ),
]

CHUNKING = [
    (
        "md",
        "# 02 · Chunking analysis\nToken-length distributions per strategy, chunks per "
        "document and example splits.",
    ),
    (
        "code",
        SETUP + "strategies = ['fixed_256','fixed_512','recursive_512','structure_512',"
        "'structure_1024']\nchunks = {s: jsonl(ROOT / f'data/chunks/{s}.jsonl') for s in "
        "strategies}",
    ),
    (
        "code",
        """fig, axes = plt.subplots(1, len(strategies), figsize=(16, 3), sharey=True)
for ax, s in zip(axes, strategies):
    ax.hist([c["n_tokens"] for c in chunks[s]], bins=40, color="#4C78A8")
    ax.set_title(s, fontsize=9); ax.set_xlabel("tokens")
axes[0].set_ylabel("chunks")
fig.suptitle("Chunk length (cl100k tokens incl. contextual header)")
fig.tight_layout()
fig.savefig(ROOT / "reports/figures/chunk_length_hist.png", dpi=140)""",
    ),
    (
        "code",
        """summary = pd.DataFrame([{"strategy": s, "chunks": len(c),
    "table_chunks": sum(x["chunk_type"] == "table" for x in c),
    "median_tokens": pd.Series([x["n_tokens"] for x in c]).median(),
    "two_page_chunks": sum(x["page_end"] > x["page_start"] for x in c)} for s, c in chunks.items()])
summary""",
    ),
    (
        "code",
        """per_doc = pd.DataFrame({s: collections.Counter(c["doc_id"] for c in chunks[s])
                        for s in strategies})
per_doc""",
    ),
    ("md", "## A good split vs a bad split"),
    (
        "code",
        """good = next(c for c in chunks["structure_512"] if c["chunk_type"] == "table"
            and "Net interest margin" in c["text"])
print("GOOD (table kept whole with its header and caption):\\n", good["text"][:800])
bad = next(c for c in chunks["fixed_256"] if "|" in c["text"] and c["text"].count("\\n") > 3)
print("\\nBAD (fixed window cuts a table mid-row, header lost):\\n", bad["text"][:800])""",
    ),
]


EVAL = [
    (
        "md",
        "# 03 · Evaluation results\nRetrieval ablation, end-to-end ablation (naive → final), "
        "held-out test results, abstention threshold tuning and error analysis. Everything "
        "here is read from `reports/` (produced by `make eval-retrieval` and `make ablation`).",
    ),
    (
        "code",
        SETUP
        + "from IPython.display import Image, Markdown, display\nM = ROOT / 'reports/metrics'; F = ROOT / 'reports/figures'",
    ),
    ("md", "## Retrieval ablation (dev, 40 answerable questions)"),
    (
        "code",
        """ret = pd.read_csv(M / "retrieval_ablation.csv")
ret[["group", "config", "hit@1", "hit@5", "recall@5", "mrr", "ndcg@5", "latency_p50_ms"]]""",
    ),
    ("code", "display(Image(F / 'retrieval_ablation.png'))"),
    (
        "code",
        """cat = pd.read_csv(M / "retrieval_by_category.csv")
cat[cat.group == "mode"].pivot(index="category", columns="config", values="hit@5")""",
    ),
    ("md", "## Abstention threshold (dev)"),
    (
        "code",
        """thr = json.loads((M / "abstention_threshold.json").read_text())
print("chosen:", thr["best"])
display(Image(F / "abstention_threshold_curve.png"))""",
    ),
    ("md", "## End-to-end ablation (dev)"),
    ("code", "e2e = pd.read_csv(M / 'e2e_ablation.csv'); e2e"),
    ("code", "display(Image(F / 'e2e_ablation.png')); display(Image(F / 'latency_breakdown.png'))"),
    ("md", "## Final config on the held-out test split"),
    ("code", "pd.DataFrame(json.loads((M / 'test_final.json').read_text()))"),
    ("md", "## Error analysis\nThe 15 worst cases of the final config, with a failure label."),
    (
        "code",
        """fails = pd.DataFrame(jsonl(M / "failures.jsonl"))
print(fails.failure_reason.value_counts())
fails[["qid", "category", "failure_reason", "question", "answer", "gold_answer"]]""",
    ),
    ("md", "ERROR_ANALYSIS_PLACEHOLDER"),
]


def main() -> None:
    """Write notebooks 01 and 02 (03 is written after the evaluation runs)."""
    NB.mkdir(exist_ok=True)
    nbf.write(nb(PARSING), NB / "01_parsing_inspection.ipynb")
    nbf.write(nb(CHUNKING), NB / "02_chunking_analysis.ipynb")
    analysis = ROOT / "reports" / "metrics" / "error_analysis.md"
    if analysis.exists():
        cells = [
            (k, analysis.read_text() if v == "ERROR_ANALYSIS_PLACEHOLDER" else v) for k, v in EVAL
        ]
        nbf.write(nb(cells), NB / "03_eval_results.ipynb")
    print("wrote notebooks")


if __name__ == "__main__":
    main()
