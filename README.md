# FinSight: cited Q&A over financial documents

[![CI](https://github.com/puang59/FinSight/actions/workflows/ci.yml/badge.svg)](https://github.com/puang59/FinSight/actions/workflows/ci.yml)
![coverage](https://img.shields.io/badge/coverage-90%25-brightgreen)
![python](https://img.shields.io/badge/python-3.11-blue)
![cost](https://img.shields.io/badge/running%20cost-%240-success)

**Ask questions about Indian bank annual reports, RBI/SEBI circulars and loan agreements and get
answers written only from the documents, with every claim cited to a page, an explicit
"not in the documents" when the answer is missing, and a debug view of how it was found.**

Hybrid retrieval (BM25 + dense, RRF) → cross-encoder rerank → abstention gate → grounded prompt →
citation and numeric checks done in code. Retrieval, fusion, reranking, prompting and the checks are
written from scratch, without LangChain or LlamaIndex, and run on free tools end to end.

| | |
|---|---|
| **Live demo** | **https://finsightdemo1.streamlit.app/** (Streamlit Community Cloud, free) |
| **API** | FastAPI with Swagger at `/docs` when run locally or with `docker compose up` |

![FinSight demo: a cited answer, the source PDF page, and a refusal when the answer is not in the documents](docs/demo.gif)

*Recorded on the local full-profile app with `LLM_USE_CACHE=true`. Groq's free daily quota was
used up by evaluation runs, so the answers are genuine `gpt-oss-120b` outputs from those runs,
replayed from the response cache for the identical prompts. Retrieval, citations and guardrails ran
live.*

> The free demo sleeps when idle. The first visit after a sleep takes about a minute to wake;
> a fresh container also downloads the two ONNX models once (a few minutes).

---

## Why

Analysts spend hours searching 500-page annual reports and dense regulatory circulars. Generic
chatbots answer fluently but invent numbers, mix up fiscal years and cite nothing. In financial
services a wrong number with no source is worse than no answer. FinSight is built around three
rules:
1. **Answer from the documents or not at all.**
2. **Cite every claim to a page you can open.**
3. **Check numbers in code, not by trusting the model.**

## Architecture

```mermaid
flowchart LR
  A[14 public PDFs<br/>1,943 pages] --> B[PyMuPDF parsing<br/>reading order · headings<br/>header/footer removal]
  A --> C[Table extraction<br/>1,396 tables → Markdown]
  B --> D[Chunking<br/>fixed / recursive / structure<br/>+ contextual header]
  C --> D
  D --> E[bge-small embeddings<br/>Qdrant]
  D --> F[BM25<br/>finance-aware tokenizer]
  Q[Question] --> E & F
  E --> G[RRF fusion]
  F --> G
  G --> H[bge-reranker-base<br/>cross-encoder, top-20]
  H --> I{Abstention gate<br/>top score < 0.28?}
  I -- yes --> X[Not found in the documents]
  I -- no --> J[Grounded prompt<br/>numbered sources, untrusted]
  J --> K[LLM via provider abstraction<br/>Groq free tier by default]
  K --> L[Citation validation<br/>+ numeric consistency]
  L --> M[FastAPI · SSE] --> N[Streamlit UI]
```

| Layer | Choice |
|---|---|
| Parsing | PyMuPDF (text, spans, page images) + PyMuPDF `find_tables` (pdfplumber kept as a fallback engine) |
| Chunking | `recursive_512` (headings → paragraphs → sentences, merged within a section, ≤2 pages), 3 strategies × sizes ablated |
| Embeddings | `BAAI/bge-small-en-v1.5` (384-d, CPU), query instruction prefix, disk cache |
| Sparse | `rank_bm25` BM25Okapi, keeps numbers and terms like `tier-1`, `cet1`, `npa` |
| Vector DB | Qdrant: embedded mode in the deployed image, server mode in docker compose |
| Fusion / rerank | Reciprocal Rank Fusion (k=60) → `BAAI/bge-reranker-base` on the top-20 |
| LLM | `LLMProvider` protocol: **groq** (default, free), gemini, ollama, anthropic (optional, paid), fake (tests) |
| Eval | 68-question verified gold set, Recall@k/MRR/nDCG, RAGAS, custom numeric/citation/abstention metrics |
| Serving | FastAPI (+SSE streaming), Streamlit, Docker, GitHub Actions, Streamlit Community Cloud (free) |

## Corpus

14 public PDFs from official sources (approved manifest: [`configs/corpus.yaml`](configs/corpus.yaml)).
HDFC Bank and ICICI Bank have two consecutive years each, so year-over-year questions work.

| Document | Type | FY | Pages | Tables | Chunks |
|---|---|---|---|---|---|
| HDFC Bank Integrated Annual Report 2023-24 | annual report | 2024 | 585 | 389 | 1,166 |
| HDFC Bank Integrated Annual Report 2024-25 | annual report | 2025 | 590 | 406 | 1,127 |
| ICICI Bank AR 2023-24: Management's Discussion & Analysis | annual report | 2024 | 20 | 21 | 54 |
| ICICI Bank AR 2024-25: Management's Discussion & Analysis | annual report | 2025 | 21 | 21 | 55 |
| ICICI Bank AR 2023-24: Financial Statements | annual report | 2024 | 192 | 214 | 396 |
| ICICI Bank AR 2024-25: Financial Statements | annual report | 2025 | 202 | 225 | 423 |
| ICICI Bank AR 2024-25: Board's Report | annual report | 2025 | 49 | 53 | 114 |
| RBI Lending Against Gold & Silver Collateral Directions, 2025 *(withdrawn)* | regulatory | – | 16 | 4 | 21 |
| RBI Digital Lending Directions, 2025 *(withdrawn)* | regulatory | – | 24 | 3 | 21 |
| RBI Master Circular, IRACP norms, Apr 2025 *(withdrawn)* | regulatory | – | 77 | 25 | 99 |
| RBI Commercial Banks IRACP Directions, 2025 | regulatory | – | 52 | 14 | 48 |
| SEBI circular: minimum information for RPT approval (Oct 2025) | regulatory | – | 5 | 0 | 5 |
| Kotak Mahindra Bank personal loan agreement (blank template) | loan agreement | – | 31 | 5 | 55 |
| NHB report on standardised housing-loan documents (model agreement) | loan agreement | – | 79 | 16 | 97 |
| **Total** | | | **1,943** | **1,396** | **3,681** |

Three RBI documents carry a diagonal "Withdrawn" watermark: RBI consolidated them into new
directions in November 2025. They are kept on purpose, because a real regulatory library holds
superseded texts too, and the titles mark them so answers can say so.

## Design decisions & trade-offs

- **Hybrid search.** On the dev set, BM25 alone (Hit@5 0.775) beats dense alone (0.600).
  Finance questions are full of exact tokens like "CET1", "SMA-1", "₹2.5 lakh" and circular numbers.
  Dense retrieval still catches paraphrases. RRF fusion beats both (0.825) without tuning score scales.
- **Reranker, but a smaller pool.** Reranking all 30 fused candidates added no Hit@5 over plain RRF
  and *lowered* Hit@1. The damage was concentrated in numeric/table questions (MRR 0.46 → 0.30 on
  `structure_512`), which suggests the cross-encoder scores Markdown table chunks poorly.
  Reranking only the top 20 lifted Recall@5 from 0.804 to 0.892. The ms-marco MiniLM cross-encoder is
  about 5× faster (≈0.4 s vs ≈1.9 s p50 on CPU) but has lower Recall@5, so it is the configured
  fallback rather than the default.
- **Chunking.** `recursive_512` (tables kept inline with their surrounding text) beat `structure_512`
  (each table as its own chunk) on dev: Recall@5 0.921 vs 0.892, with the same reranker settings. The
  brief expected the opposite. Keeping a table next to the sentence that introduces it ("the
  following table sets forth the key ratios…") seems to help more than isolating it on this corpus.
  Large tables are still split by row groups with the header repeated. `structure_1024` was clearly
  worse (0.667): long chunks dilute both BM25 and the cross-encoder.
- **Contextual header** `[title | section | p.N]` on every embedded chunk: on vs off, Recall@5
  0.804 vs 0.767 and MRR 0.542 vs 0.453. It is cheap and helps generic sections ("Key ratios") get
  matched to the right bank and year.
- **Embedding model.** bge-base was no better than bge-small here (Recall@5 0.767 vs 0.804), so the
  smaller, faster model stays.
- **Table parser.** PyMuPDF `find_tables` kept row labels and merged headers that pdfplumber's
  default settings dropped on these reports, at similar speed. The brief suggested pdfplumber, but the
  evidence favoured PyMuPDF; pdfplumber remains a config switch.
- **Glyph repair.** Some report fonts render ₹ as a stray `H`, `K`, `J` or `` ` `` glued to the number
  ("H67,347.4 crore"). Without repair, BM25 indexes junk tokens and the numeric check cannot match
  amounts. A narrow regex fixes only amounts with digit grouping.
- **Abstention threshold** (0.28 on the sigmoid of the top rerank score) was tuned on dev for best
  abstention F1 and rejects no answerable dev question. Questions the gate lets through can still
  abstain via the `INSUFFICIENT_CONTEXT` template.
- **No framework for the core.** Each stage is a small, tested module, so every number above can be
  traced to a few lines of code. The design maps onto LangChain/LlamaIndex abstractions (retriever →
  reranker → prompt → output parser) if a team prefers them.
- **Free-tier constraints.** Groq's free tier allows about 8K tokens/min and 1K requests/day. The LLM
  client has an RPM + TPM limiter, retries only on 429/5xx/timeouts, and caches responses on disk, so
  evaluation runs resume where they stopped instead of re-spending quota. RAGAS uses
  `openai/gpt-oss-20b` as the judge, a separate free quota from the 120b generator.

## Evaluation

**Gold set.** 68 questions over all 14 documents ([`data/eval/eval_set.jsonl`](data/eval/eval_set.jsonl)):
20 factual, 15 numeric/table, 10 regulatory, 8 comparison/multi-hop, 10 unanswerable and
5 adversarial (false premise, investment advice, prompt injection). An LLM drafted the questions
while reading the parsed pages. [`scripts/build_eval_set.py`](scripts/build_eval_set.py) then checks
that every gold number literally appears on the cited page, so records are labelled
`source: llm_verified`, not `human`. The split is stratified 70/30 (dev 48 / test 20, `SEED=42`).
All tuning used dev; test was run once at the end.

### Retrieval ablation (dev, 40 answerable questions, no LLM)
A hit means a retrieved chunk's page range covers a gold evidence page. Latencies are CPU p50 on an
Apple-silicon laptop and include embedding the query. Some rows ran while other jobs shared the CPU,
so compare latencies within a group.

<!-- METRICS:retrieval -->
| Experiment | Config | Hit@1 | Hit@5 | Recall@5 | MRR | nDCG@5 | p50 ms |
|---|---|---|---|---|---|---|---|
| chunking | fixed_256 | 0.575 | 0.825 | 0.796 | 0.690 | 0.691 | 1,656 |
| chunking | fixed_512 | 0.425 | 0.800 | 0.758 | 0.584 | 0.598 | 3,585 |
| chunking | recursive_512 | 0.450 | 0.900 | 0.871 | 0.645 | 0.690 | 3,219 |
| chunking | structure_512 | 0.325 | 0.825 | 0.804 | 0.542 | 0.586 | 3,201 |
| chunking | structure_1024 | 0.350 | 0.700 | 0.667 | 0.519 | 0.532 | 3,301 |
| mode | dense | 0.200 | 0.600 | 0.600 | 0.376 | 0.401 | 9 |
| mode | bm25 | 0.425 | 0.775 | 0.762 | 0.577 | 0.610 | 4 |
| mode | hybrid | 0.400 | 0.825 | 0.796 | 0.566 | 0.615 | 12 |
| mode | hybrid_rerank | 0.325 | 0.825 | 0.804 | 0.542 | 0.586 | 3,046 |
| context_header | header_on | 0.325 | 0.825 | 0.804 | 0.542 | 0.586 | 3,431 |
| context_header | header_off | 0.250 | 0.800 | 0.767 | 0.453 | 0.505 | 5,914 |
| embedder | bge-small-en-v1.5_dense | 0.200 | 0.600 | 0.600 | 0.376 | 0.401 | 21 |
| embedder | bge-small-en-v1.5_hybrid_rerank | 0.325 | 0.825 | 0.804 | 0.542 | 0.586 | 5,442 |
| embedder | bge-base-en-v1.5_dense | 0.225 | 0.600 | 0.575 | 0.370 | 0.406 | 20 |
| embedder | bge-base-en-v1.5_hybrid_rerank | 0.325 | 0.800 | 0.767 | 0.518 | 0.560 | 6,062 |
| rerank_pool | pool_10 | 0.350 | 0.850 | 0.829 | 0.558 | 0.612 | 2,193 |
| rerank_pool | pool_20 | 0.350 | 0.900 | 0.892 | 0.567 | 0.628 | 2,191 |
| rerank_pool | pool_30 | 0.325 | 0.825 | 0.804 | 0.542 | 0.586 | 3,260 |
| rerank_pool | pool_50 | 0.300 | 0.825 | 0.792 | 0.514 | 0.564 | 5,238 |
| bm25_stemming | stem_False | 0.425 | 0.775 | 0.762 | 0.577 | 0.610 | 4 |
| bm25_stemming | stem_True | 0.400 | 0.750 | 0.738 | 0.545 | 0.578 | 3 |
| reranker | bge-base_replace | 0.325 | 0.825 | 0.804 | 0.542 | 0.586 | 3,058 |
| reranker | bge-base_rrf | 0.450 | 0.850 | 0.829 | 0.614 | 0.654 | 3,020 |
| reranker | minilm_replace | 0.500 | 0.800 | 0.767 | 0.645 | 0.650 | 590 |
| reranker | minilm_rrf | 0.500 | 0.825 | 0.796 | 0.638 | 0.662 | 614 |
| combined | structure_512|bge-base-replace|pool20 | 0.350 | 0.900 | 0.892 | 0.567 | 0.628 | 1,848 |
| combined | structure_512|minilm-rrf|pool20 | 0.500 | 0.850 | 0.821 | 0.640 | 0.672 | 416 |
| combined | structure_512|minilm-replace|pool20 | 0.500 | 0.825 | 0.792 | 0.652 | 0.660 | 412 |
| combined | recursive_512|bge-base-replace|pool20 | 0.475 | 0.950 | 0.921 | 0.667 | 0.717 | 1,917 |
| combined | recursive_512|minilm-rrf|pool20 | 0.500 | 0.800 | 0.783 | 0.636 | 0.656 | 436 |
| combined | recursive_512|minilm-replace|pool20 | 0.475 | 0.825 | 0.792 | 0.632 | 0.649 | 428 |
<!-- /METRICS:retrieval -->

![retrieval ablation](reports/figures/retrieval_ablation.png)

### End-to-end ablation (dev): naive → final
- **A**: dense, fixed_512, basic prompt, no guardrails.
- **B**: hybrid RRF, grounded prompt.
- **C**: B + reranker.
- **D**: C + abstention gate, citation validation, ungrounded retry and numeric check.

LLM: `openai/gpt-oss-120b` on Groq (free tier). RAGAS judge: `openai/gpt-oss-20b`, with local bge
embeddings. A judge from the same model family can be biased toward the generator, so RAGAS numbers
are a relative signal across configs, not an absolute score. In practice the judge gave every scored answer of the final config a faithfulness of 1.000. Treat that as a sanity check, not evidence of perfection. The deterministic numeric and citation checks are the stricter measures. `–` means not measured; RAGAS covers
answered, answerable questions only.

All configs are scored on the same questions: while a run is incomplete (Groq's free tier caps
generation at 200K tokens/day), the table uses only questions every listed config has answered (the
`n` column). Configs missing from the table are still waiting for quota (`make ablation-resume`).
The final config's full-dev numbers are in `reports/metrics/e2e_dev_D_full.json`.

<!-- METRICS:e2e -->
| Config | n | RAGAS n | Faithfulness | Answer rel. | Ctx recall | Numeric acc. | Citation acc. | Abstention F1 | Adversarial pass | p50 ms | $ / 100 q |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C +rerank | 46 | 0 | – | – | – | 0.933 | 0.556 | 0.933 | 0.500 | 2,610 | 0.000 |
| D final | 46 | 38 | 1.000 | 0.854 | 1.000 | 0.933 | 0.554 | 0.933 | 0.500 | 2,320 | 0.000 |
<!-- /METRICS:e2e -->

![e2e ablation](reports/figures/e2e_ablation.png)

### Final config on the held-out test split (20 questions, run once)
<!-- METRICS:test -->
| Config | n | RAGAS n | Faithfulness | Answer rel. | Numeric acc. | Citation acc. | Citation cov. | Abstention F1 | Adversarial pass | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D final | 20 | 16 | 1.000 | 0.993 | 0.917 | 0.552 | 0.948 | 0.857 | 1.000 | 2,518 | 4,667 |
<!-- /METRICS:test -->

![abstention threshold](reports/figures/abstention_threshold_curve.png)
![latency](reports/figures/latency_breakdown.png)

## Error analysis
The 15 worst cases of the final config are in
[`reports/metrics/failures.jsonl`](reports/metrics/failures.jsonl), and
[`notebooks/03_eval_results.ipynb`](notebooks/03_eval_results.ipynb) discusses them.

<!-- METRICS:failures -->
| Failure label | Cases |
|---|---|
| other | 10 |
| hallucinated_number | 2 |
| retrieval_miss | 1 |
| over_abstention | 1 |
| wrong_period | 1 |
<!-- /METRICS:failures -->

Most of the 15 cases labelled `other` are evaluation artifacts rather than model errors. Annual
reports repeat headline numbers on many pages, but the gold set lists one evidence page per
question, so a correct citation to another page scores 0. The strict numeric check also flags
derived values such as "a decline of 4.1 percentage points". The real model and pipeline failures
are:
- an FY23 figure read off a 3-year infographic for an FY24 question (`wrong_period`)
- a table whose spacer columns hid the right row (`over_abstention`)
- an incidental fact that retrieval never surfaced (`retrieval_miss`)

Reviewing these cases also found three bugs, now fixed: page drift in 2-page chunks, a "FY 24"
number false positive, and a truncated gold label. The notebook covers what broke, why, and what
would fix it.

## Guardrails & security
- **Grounding:** sources-only system prompt; every factual sentence needs `[S#]`. Citation IDs are
  validated against the sources actually sent, invalid ones are stripped and flagged, and zero valid
  citations trigger one stricter retry and then an abstention.
- **Numbers:** every number in the answer (₹, %, crore/lakh/million/billion, `(1,234)` negatives,
  Indian digit grouping) must appear in a *cited* chunk; otherwise the answer is flagged
  `unsupported_number` and shown with a warning.
- **Abstention:** pre-generation gate on reranker confidence, plus the `INSUFFICIENT_CONTEXT` template.
- **Prompt injection:** document text is wrapped in `<source>` tags with any source tags inside the
  text escaped, and the prompt says to ignore instructions inside sources. Suspicious questions are
  logged with a flag, not blocked.
- **No investment advice:** the prompt declines and offers facts instead. The adversarial subset
  tests this.
- **Logging policy:** JSON logs with a request ID. Questions are stored as a hash unless
  `LOG_QUESTIONS=true`, and API keys are never logged.
- **Abuse/cost:** per-IP rate limit (10 requests/min on the public demo); 503 with the retrieved
  sources if the LLM provider fails.

More detail in [SYSTEM_CARD.md](SYSTEM_CARD.md).

## API usage

```bash
API=https://puang59-finsight-api.hf.space

# full answer with citations (+ retrieval debug)
curl -s -X POST $API/query -H 'content-type: application/json' \
  -d '{"question": "What was ICICI Bank'\''s net interest margin in fiscal 2025?", "debug": false}'
# → {"request_id": "...", "answer": "ICICI Bank's net interest margin was 4.32% in fiscal 2025 [S1].",
#    "abstained": false, "citations": [{"source_id": "S1", "doc_id": "icici_mda_fy2025", "page": 4,
#    "snippet": "Net interest margin decreased by 21 basis points from 4.53% in fiscal 2024 to 4.32% ...",
#    ...}], "flags": [], "latency_ms": {...}, "tokens": {...}, "est_cost_usd": 0.0, ...}

# retrieval only: no LLM call, works without any API key
curl -s -X POST $API/retrieve -H 'content-type: application/json' \
  -d '{"question": "maximum LTV for gold loans up to 2.5 lakh", "top_k": 3, "mode": "hybrid_rerank"}'

# streaming (SSE): retrieval -> token* -> done
curl -N -X POST $API/query/stream -H 'content-type: application/json' \
  -d '{"question": "What is the minimum cooling-off period for digital loans?"}'
```

Other endpoints: `GET /health`, `GET /ready`, `GET /documents`,
`GET /documents/{doc_id}/pages/{page}` (PNG), `POST /feedback`.

## Run locally

```bash
python3.11 -m venv .venv && source .venv/bin/activate
make setup                      # pinned deps (CPU torch) + pre-commit
cp .env.example .env            # add GROQ_API_KEY (free at console.groq.com)
make download                   # 14 PDFs from official URLs, checksummed
make ingest                     # parse → chunk → index (default strategy)
make serve                      # API on :8080   (another shell:)
make ui                         # Streamlit on :8501
```

Or run the production-style stack (Qdrant server + API + UI): `docker compose up --build`.

Reproduce the evaluation: `make chunk-all index-all eval-retrieval`, then
`python -m finsight.eval.ablation --split dev --tune-threshold`, `make ablation`, and
`python -m finsight.eval.ablation --split test --configs D`.

## Testing & CI
- `make test`: 100+ tests, ≈90% coverage, **no API keys or network calls to LLMs** (a deterministic
  `FakeProvider` answers). Two synthetic fixture PDFs ([`data/eval/fixtures`](data/eval/fixtures))
  cover parsing, chunking, the index, the API and streaming.
- **Quality gate:** `tests/test_retrieval_quality_gate.py` builds the fixture index and fails CI if
  hybrid_rerank Hit@5 on the 10 fixture questions drops below 0.8.
- GitHub Actions: lint, tests with an 80% coverage floor, a Docker smoke build that starts the
  container and calls `/health` and `/retrieve`, auto-deploy to HF on green `main`, and a manual
  `eval.yml` (kept manual to protect the free LLM quota).
- Monitoring: `python scripts/report_usage.py --plot` reports queries/day, abstention and flag rates,
  latency p50/p95 per stage, the 👍/👎 ratio and low-confidence retrievals from `logs/`.

## Performance
Measured on an Apple-silicon laptop (CPU only); cloud hosts will be slower.

| | Full profile (Docker API) | Lite profile (Streamlit Cloud) |
|---|---|---|
| Models | bge-small + bge-reranker-base (PyTorch) | bge-small + MiniLM-L-12 (ONNX, no torch) |
| End-to-end p50 / p95 (final config, dev) | 2.3 s / 3.2 s | ~1.5–1.8 s per query (smoke test) |
| Of which LLM (Groq, p50) | 0.75 s | similar |
| Dev retrieval Recall@5 | 0.921 | 0.833 |
| Image / install size | 3.14 GB (models, index and PDFs baked in) | ~0.6 GB of dependencies |
| Cold start to ready | 7.5 s (`docker run` → `/ready`) | 2.4 s with cached models; first boot downloads ~0.3 GB of models |
| Memory | ~1.0 GB | ~0.94 GB peak |

The reranker is the slowest stage (see the latency figure). The client-side wait for the Groq
free tier's rate limit is logged separately as `queue` and is not counted in these latencies.

## Deployment
- **Streamlit Community Cloud (free live demo).** Hugging Face Docker Spaces now require a PRO
  plan, so the free demo runs here. The Streamlit app starts the same FastAPI app in-process when
  `API_URL` is unset. It uses the torch-free `lite` profile (`configs/profiles/lite.yaml`, ONNX via
  fastembed) and the committed deploy bundle: chunks plus precomputed float16 vectors, so the index
  builds in about 2 s. Dependencies come from `app/requirements.txt`. The CI `lite` job installs
  exactly that file on Python 3.12 and smoke-tests the in-process app.
  *One-time setup:* at share.streamlit.io choose "Create app", select this repo, branch `main`,
  main file `app/streamlit_app.py`, Python 3.12, and add `GROQ_API_KEY = "..."` under
  *Advanced settings → Secrets*. Later pushes to `main` redeploy automatically.
- **Docker image (full profile).** The API image pre-downloads the models named in
  `configs/retrieval.yaml` (no name drift), builds the embedded Qdrant + BM25 index from the deploy
  bundle, and fetches the PDFs from their official URLs for page previews. It runs anywhere Docker
  runs. `scripts/deploy_hf.py` and the manual `deploy.yml` job push it to Hugging Face Spaces for
  accounts with PRO.
- **Azure Container Apps:** the workflow job (`deploy.yml` → `azure`) is written, but it runs only on
  manual dispatch with `AZURE_CREDENTIALS` set. This project was deliberately kept at $0, so it was
  not deployed.
- Render's free tier (512 MB RAM) cannot hold the embedder and reranker, so it is not a target.
- The free LLM tier is the real constraint: Groq allows 200K tokens/day per model, which is about
  80 questions/day for the demo, and evaluation runs share it. `make ablation-resume` sleeps through
  the daily limit and continues where it stopped.

## Limitations & future work
- No OCR: scanned pages (a few image-only pages in the HDFC reports) are logged and skipped.
- Table extraction misses borderless tables in some infographic-heavy pages; `docling` would help.
- Numeric/table questions are the weakest retrieval category (Hit@5 0.80 vs 1.00 for the other
  categories on dev). A table-aware reranker or table-row chunks would be the next experiment.
- Single-turn only: no multi-turn memory with query rewriting, and no query decomposition for
  comparison questions.
- The gold set is small (68 questions, 20 test): differences of one or two questions move the
  metrics by 2.5–5 points. More questions written by people would tighten the estimates.
- Fine-tuned embeddings on finance text; per-document access control; scaling beyond one machine
  (Qdrant cluster, HNSW tuning, scalar quantization).

## Project structure
```
configs/            corpus manifest, ingest/retrieval/llm params, versioned prompts
src/finsight/
  ingest/           download, parse_pdf, tables, chunking, pipeline
  index/            embedder, vector_store (Qdrant), bm25_store, build
  retrieval/        dense, sparse, fusion (RRF), rerank, filters, retriever
  generation/       providers, llm_client, prompts, answer, citations, guardrails
  eval/             dataset, retrieval_metrics, generation_metrics, run_eval, ablation
  api/              FastAPI app, schemas, state, JSON logging
app/                Streamlit UI
data/eval/          gold set + fixtures      data/deploy/  deploy bundle
reports/            metrics (CSV/JSON) and figures
notebooks/          01 parsing, 02 chunking, 03 eval results + error analysis
docker/ .github/    images and CI/CD          scripts/      helpers (bundle, deploy, notebooks)
```
