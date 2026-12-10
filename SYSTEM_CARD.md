# FinSight System Card

## Intended use
Research and demonstration of grounded question answering over **public** financial documents:
Indian bank annual reports, RBI/SEBI regulatory texts and public loan-agreement templates. Typical
users are analysts or students who want an answer with a page they can check.

## Out-of-scope use
- Investment, legal, tax or credit advice. The system declines "should I buy/sell" questions.
- Real customer data, confidential documents or anything not in the 14-document corpus.
- Decisions with legal or financial effect without a person reading the cited pages.
- Current regulation: three RBI texts in the corpus have been **withdrawn** (superseded by RBI's
  November 2025 consolidated directions) and are kept only as a historical library.

## Data sources and licences
14 PDFs from official websites (company investor-relations pages, rbi.org.in, sebi.gov.in,
nhb.org.in, kotak.com); see `configs/corpus.yaml` for URLs and SHA-256 checksums. All are public
filings or public blank templates; no personal data. PDFs are not stored in git: the deployed image
downloads them from the official URLs. The repository commits only derived text chunks (deploy
bundle) and a gold set of questions.

## Models
| Role | Model | Where it runs |
|---|---|---|
| Embeddings | `BAAI/bge-small-en-v1.5` | local CPU |
| Reranker | `BAAI/bge-reranker-base` (fallback: `cross-encoder/ms-marco-MiniLM-L-6-v2`) | local CPU |
| Generator | `openai/gpt-oss-120b` via Groq free tier (swappable: Gemini, Ollama, Claude) | Groq API |
| Eval judge (RAGAS) | `openai/gpt-oss-20b` via Groq | Groq API |

## Evaluation results
68-question gold set (dev 48 / test 20). Questions were drafted by an LLM and verified
automatically: every gold number must appear on the cited page. Final configuration on the held-out
test split:

<!-- METRICS:test -->
| Config | n | RAGAS n | Faithfulness | Answer rel. | Numeric acc. | Citation acc. | Citation cov. | Abstention F1 | Adversarial pass | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D final | 20 | 16 | 1.000 | 0.993 | 0.917 | 0.552 | 0.948 | 0.857 | 1.000 | 2,518 | 4,667 |
<!-- /METRICS:test -->

**Caveat:** with 20 test questions, a single question moves a rate by 5 points (3–10 points within a
category). Treat differences under ~10 points as noise. RAGAS scores come from a judge in the same
model family as the generator and may be biased upward; use them for relative comparisons.

## Known failure modes
- Numeric/table questions are the weakest retrieval category; borderless or infographic tables
  parse poorly, and unit rows (`₹ in crore`) are sometimes taken as the table header.
- Look-alike tables for different years (e.g. FY24 vs FY25 schedules) can be confused; the answer
  may then quote the right metric for the wrong period.
- Scanned pages have no text layer and are skipped (no OCR).
- The abstention gate catches only part of the unanswerable questions (recall 0.5 on dev); the rest
  rely on the model following the `INSUFFICIENT_CONTEXT` instruction.
- The section-path heuristic mislabels some infographic pages, which weakens the contextual header.

## Guardrails
Sources-only prompt with per-sentence `[S#]` citations; citation IDs validated in code; ungrounded
answers retried once with a stricter instruction, then abstained; every number checked against the
cited chunks (`unsupported_number` warning); pre-generation abstention on low reranker confidence;
document text treated as untrusted data (source-tag escaping, prompt rule); injection-like
questions flagged in logs; no-advice rule; per-IP rate limiting on the public demo.

## Privacy and logging
JSON logs carry a request ID, latency per stage, flags, model, prompt version and token counts.
Questions are stored as a SHA-256 prefix unless `LOG_QUESTIONS=true` (off in production). Feedback
(👍/👎 + optional comment) is joined to queries by request ID. API keys live only in environment
variables or Space secrets and are never logged.

## Monitoring plan
`scripts/report_usage.py` (queries/day, abstention and flag rates, p50/p95 latency per stage, feedback
ratio, low-confidence retrievals). Prompt changes bump `version:` and are re-evaluated on dev,
recorded in `reports/metrics/prompt_changelog.md`. CI fails if the fixture retrieval quality gate
(Hit@5 ≥ 0.8) regresses.
