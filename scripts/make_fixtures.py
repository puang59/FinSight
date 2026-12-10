"""Generate the two tiny synthetic fixture PDFs (+ manifest + 10 questions) used by tests and CI.

The content is fictional and written for this project, so it is free of licensing issues.
Run: python scripts/make_fixtures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf

OUT = Path(__file__).resolve().parents[1] / "data" / "eval" / "fixtures"

BANK_PAGES: list[dict] = [
    {
        "heading": "LETTER FROM THE CHAIRMAN",
        "paras": [
            "Dear Shareholders, fiscal 2024 was a year of disciplined growth for Acme Bank. "
            "Our deposit franchise expanded steadily and we opened 112 new branches across "
            "semi-urban India, taking the total network to 1,480 branches.",
            "The Board has recommended a dividend of Rs. 8.50 per equity share for fiscal 2024, "
            "compared with Rs. 7.00 per share for fiscal 2023.",
        ],
    },
    {
        "heading": "KEY FINANCIAL HIGHLIGHTS",
        "paras": ["The table below summarises key performance indicators of the Bank."],
        "table": [
            ["Particulars", "Fiscal 2023", "Fiscal 2024"],
            ["Net interest income (Rs. crore)", "9,812.40", "11,204.75"],
            ["Net profit (Rs. crore)", "3,150.10", "3,904.62"],
            ["Gross NPA ratio (%)", "2.41", "1.98"],
            ["Net NPA ratio (%)", "0.72", "0.55"],
            ["CET1 ratio (%)", "14.10", "15.32"],
            ["Provision coverage ratio (%)", "(1,234)", "78.4"],
        ],
    },
    {
        "heading": "RISK MANAGEMENT",
        "subheading": "Liquidity Risk",
        "paras": [
            "Liquidity risk is the risk that the Bank cannot meet its obligations as they fall "
            "due. The Bank maintained an average liquidity coverage ratio (LCR) of 118.6% during "
            "fiscal 2024, well above the regulatory minimum of 100%.",
            "The Asset Liability Management Committee (ALCO) reviews the structural liquidity "
            "gap statement every fortnight and sets limits on the reliance on bulk depo-\n"
            "sits and inter-bank borrowings.",
        ],
    },
    {
        "heading": "RISK MANAGEMENT",
        "subheading": "Credit Risk",
        "paras": [
            "Credit risk arises from the possibility that a borrower fails to repay. The Bank "
            "uses an internal rating scale of AAA to D for corporate borrowers and a scorecard "
            "for retail loans.",
            "Exposure to the commercial real estate sector was capped at 8% of total advances; "
            "the actual exposure at March 31, 2024 was 6.3%.",
        ],
    },
    {
        "heading": "CAPITAL ADEQUACY",
        "paras": [
            "The capital adequacy ratio under Basel III stood at 17.85% at March 31, 2024, of "
            "which Tier-1 capital was 16.02%. The Bank raised Rs. 2,500 crore through a "
            "qualified institutions placement in August 2023.",
        ],
    },
    {
        "heading": "CORPORATE SOCIAL RESPONSIBILITY",
        "paras": [
            "The Bank spent Rs. 64.3 crore on CSR activities in fiscal 2024, focused on financial "
            "literacy, rural healthcare and skilling. Over 2.1 lakh women were trained under the "
            "Acme Udaan programme.",
        ],
    },
]

CIRCULAR_PAGES: list[dict] = [
    {
        "heading": "GOLD LOAN DIRECTIONS, 2024",
        "paras": [
            "These directions apply to all scheduled commercial banks and non-banking financial "
            "companies extending loans against the pledge of gold jewellery and ornaments.",
            "The directions shall come into force from January 1, 2025.",
        ],
    },
    {
        "heading": "LOAN TO VALUE RATIO",
        "paras": [
            "The loan to value (LTV) ratio for loans against gold jewellery shall not exceed "
            "75 per cent of the value of the gold at any point during the tenor of the loan.",
            "For consumption loans up to Rs. 2.5 lakh, the LTV ratio may be up to 85 per cent, "
            "provided the loan tenor does not exceed 12 months.",
        ],
    },
    {
        "heading": "VALUATION OF GOLD",
        "paras": [
            "Gold shall be valued at the average of the closing price of 22 carat gold for the "
            "preceding 30 days as quoted by the India Bullion and Jewellers Association.",
            "Lenders shall issue a standard assay certificate to the borrower at the time of "
            "sanction of the loan.",
        ],
    },
    {
        "heading": "AUCTION PROCEDURE",
        "paras": [
            "Before auctioning the pledged gold, the lender shall give a notice of at least 14 "
            "days to the borrower. The reserve price shall not be less than 90 per cent of the "
            "current value of the gold.",
        ],
    },
]

QUESTIONS = [
    (
        "f01",
        "What dividend per share did Acme Bank recommend for fiscal 2024?",
        "acme_ar_fy2024",
        1,
    ),
    ("f02", "What was Acme Bank's net interest income in fiscal 2024?", "acme_ar_fy2024", 2),
    ("f03", "What was the gross NPA ratio of Acme Bank in fiscal 2024?", "acme_ar_fy2024", 2),
    ("f04", "What was the average liquidity coverage ratio maintained?", "acme_ar_fy2024", 3),
    ("f05", "How often does ALCO review the structural liquidity gap?", "acme_ar_fy2024", 3),
    ("f06", "What is the cap on commercial real estate exposure?", "acme_ar_fy2024", 4),
    ("f07", "What was the Tier-1 capital ratio at March 31, 2024?", "acme_ar_fy2024", 5),
    ("f08", "What is the maximum LTV ratio for gold jewellery loans?", "fixture_gold_circ", 2),
    (
        "f09",
        "How many days notice must be given before auctioning pledged gold?",
        "fixture_gold_circ",
        4,
    ),
    ("f10", "How is gold valued for gold loans?", "fixture_gold_circ", 3),
]


def _write_pdf(path: Path, title: str, pages: list[dict]) -> None:
    doc = pymupdf.open()
    for i, spec in enumerate(pages, start=1):
        page = doc.new_page(width=595, height=842)
        page.insert_text((50, 30), title, fontsize=8)  # running header
        page.insert_text((280, 820), f"{i}", fontsize=8)  # page number footer
        y = 80.0
        page.insert_text((50, y), spec["heading"], fontsize=16, fontname="hebo")
        y += 30
        if "subheading" in spec:
            page.insert_text((50, y), spec["subheading"], fontsize=13, fontname="hebo")
            y += 24
        for para in spec["paras"]:
            rect = pymupdf.Rect(50, y, 545, y + 140)
            page.insert_textbox(rect, para, fontsize=10, fontname="helv")
            y += 20 + 14 * (len(para) // 85 + 1 + para.count("\n"))
        if "table" in spec:
            y += 10
            rows = spec["table"]
            col_w = [240, 120, 120]
            row_h = 20
            x0 = 50
            for r, row in enumerate(rows):
                x = x0
                for c, cell in enumerate(row):
                    rect = pymupdf.Rect(x, y + r * row_h, x + col_w[c], y + (r + 1) * row_h)
                    page.draw_rect(rect, color=(0, 0, 0), width=0.7)
                    page.insert_textbox(
                        rect + (4, 4, -4, 0),
                        cell,
                        fontsize=9,
                        fontname="hebo" if r == 0 else "helv",
                    )
                    x += col_w[c]
    doc.set_metadata({"title": title, "producer": "finsight fixture generator"})
    doc.save(path, garbage=4, deflate=True, no_new_id=True)
    doc.close()


def main() -> None:
    """Write fixture PDFs, the fixture corpus manifest and the 10 fixture questions."""
    OUT.mkdir(parents=True, exist_ok=True)
    _write_pdf(OUT / "acme_ar_fy2024.pdf", "Acme Bank Annual Report 2023-24", BANK_PAGES)
    _write_pdf(OUT / "fixture_gold_circ.pdf", "Fictional Gold Loan Directions 2024", CIRCULAR_PAGES)
    manifest = {
        "documents": [
            {
                "doc_id": "acme_ar_fy2024",
                "title": "Acme Bank Annual Report 2023-24",
                "company": "Acme Bank",
                "aliases": ["Acme"],
                "doc_type": "annual_report",
                "fiscal_year": 2024,
                "jurisdiction": "IN",
                "source_url": "",
                "local_path": "data/eval/fixtures/acme_ar_fy2024.pdf",
                "license_note": "Synthetic fixture created for this project",
            },
            {
                "doc_id": "fixture_gold_circ",
                "title": "Fictional Gold Loan Directions 2024",
                "company": "Fictional Regulator",
                "aliases": [],
                "doc_type": "regulatory_circular",
                "fiscal_year": 2025,
                "jurisdiction": "IN",
                "source_url": "",
                "local_path": "data/eval/fixtures/fixture_gold_circ.pdf",
                "license_note": "Synthetic fixture created for this project",
            },
        ]
    }
    import yaml

    (OUT / "corpus.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True))
    with (OUT / "questions.jsonl").open("w") as f:
        for qid, q, doc_id, page in QUESTIONS:
            rec = {"qid": qid, "question": q, "gold_evidence": [{"doc_id": doc_id, "page": page}]}
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
