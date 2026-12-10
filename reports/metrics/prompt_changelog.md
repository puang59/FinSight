# Prompt changelog

Prompt regression log: every change bumps `version:` in `configs/prompts/answer_system.md`
and is re-evaluated on the dev split (`make eval-e2e`).

| Version | Change | Why | Dev result |
|---|---|---|---|
| answer-v1 | Initial grounded prompt: sources-only, `[S#]` per factual sentence, `INSUFFICIENT_CONTEXT` template, false-premise + no-advice rules, sources are untrusted data | Baseline | Not run end-to-end: the first dev answer (q004) exposed the citation-format issue below |
| answer-v2 | Require plain ASCII square brackets for citation markers | `openai/gpt-oss-120b` emitted `【S1】`, which the citation validator did not parse, so grounded answers were flagged `ungrounded` and turned into abstentions. The parser now also normalizes `【】`/`［］` (defense in depth). | See `reports/metrics/e2e_ablation.csv` (config D) |
