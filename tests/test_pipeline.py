from finsight.ingest.pipeline import load_parsed, read_jsonl, run_chunk, run_parse


def test_parse_and_chunk_pipeline(fixture_cfg) -> None:
    run_parse(fixture_cfg, workers=1)
    pages, tables = load_parsed(fixture_cfg, "acme_ar_fy2024")
    assert len(pages) == 6 and len(tables) == 1
    run_chunk(fixture_cfg, "structure_512")
    chunks = read_jsonl(fixture_cfg.path("data/chunks/structure_512.jsonl"))
    assert {c["doc_id"] for c in chunks} == {"acme_ar_fy2024", "fixture_gold_circ"}
    assert any(c["chunk_type"] == "table" for c in chunks)
