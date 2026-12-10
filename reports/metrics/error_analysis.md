### What broke, why, and what would fix it

15 worst cases of the final config (dev + test), each reviewed by hand. Labels and notes are in
`reports/metrics/failure_labels.json`; the heuristic label is kept alongside for comparison.

**1. Infographic numbers lose their period (wrong_period: q033, q023).** HDFC's integrated reports
put headline KPIs in 3-year bar charts. Text extraction keeps the numbers but not their column
alignment, so "60,812 FY24 / 44,109 FY23" becomes an ambiguous list and the model picked the FY23
value for an FY24 question. *Fixes:* detect chart regions and drop them from the text index (the
same numbers appear in proper tables and prose elsewhere); add the fiscal year to each table row
at chunk time; add a check that the period in the question matches the period in the cited text.

**2. Page drift in 2-page chunks (found via q033, now fixed).** 35% of `recursive_512` chunks span
two pages, and citations always reported `page_start`. Chunks now carry page offsets and each
citation reports the page its best-matching sentence comes from (tested in `test_citations.py`).

**3. Table structure noise (over_abstention: q066).** The RBI LTV table parsed with empty spacer
columns, so a correct row (">₹5 lakh -> 75 per cent") was present but hard to read. The model
abstained instead of correcting the false premise. *Fixes:* collapse empty columns and merge
header cells more aggressively; try `docling` on the regulatory PDFs.

**4. Single-page gold evidence under-counts correct citations (q032, q002, q015, q011).** Annual
reports repeat headline numbers (MD&A, highlights, financial statements, letters). Several
"citation accuracy = 0" cases cite a different page that does state the fact. *Fix:* list every
supporting page in the gold set (or accept any page where the gold number appears). Exact-page
citation accuracy is therefore a lower bound.

**5. The strict numeric guardrail flags arithmetic and refutations (q052, q049, q065).** Derived
values ("a decline of 4.1 percentage points") and the user's own wrong figure quoted to refute it
are not literally in the sources. This is intended for a strict grounding policy. A softer
version could allow differences and sums of cited numbers, and numbers that come from the
question.

**6. Retrieval misses on incidental facts (q008).** The ICICI employee count is a parenthetical
inside a salary-cost paragraph, so neither BM25 nor the dense model connects "how many employees"
to it. The model abstained, which is the right failure mode. *Fix:* query rewriting/expansion
(e.g. "staff strength"), or a stronger reranker: in the lite-profile experiment
`bge-reranker-v2-m3-int8` raised dev Recall@5 from 0.833 to 0.917 over MiniLM-L-12, but was about
8× slower on CPU.

**7. Evaluation bugs found by reviewing failures (q035, q020).** A truncated gold number (q035)
made numeric scoring impossible, and "FY 24" with a space was read as the amount 24 (q020). Both
were fixed; the q035 label was corrected after the test run and is disclosed here. The re-score
used cached LLM responses, so no answer changed.
