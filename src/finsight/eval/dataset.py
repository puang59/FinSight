"""Gold evaluation set: schema, loading/validation and a seeded dev/test split."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

SEED = 42
Category = Literal[
    "factual_text", "numeric_table", "regulatory", "comparison", "unanswerable", "adversarial"
]


class Evidence(BaseModel):
    """A gold (doc_id, page) evidence location."""

    doc_id: str
    page: int = Field(ge=1)


class EvalRecord(BaseModel):
    """One labelled question."""

    qid: str
    question: str
    category: Category
    gold_answer: str
    gold_numbers: list[str] = Field(default_factory=list)
    gold_unit: str | None = None
    gold_evidence: list[Evidence] = Field(default_factory=list)
    answerable: bool = True
    source: Literal["human", "llm_verified"]
    notes: str | None = None

    @model_validator(mode="after")
    def _check(self) -> EvalRecord:
        if self.answerable and not self.gold_evidence:
            raise ValueError(f"{self.qid}: answerable questions need gold_evidence")
        if self.category == "unanswerable" and self.answerable:
            raise ValueError(f"{self.qid}: unanswerable category must have answerable=false")
        return self


def load_eval_set(path: str | Path) -> list[EvalRecord]:
    """Load and validate eval_set.jsonl (raises on duplicate qids)."""
    records = []
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                records.append(EvalRecord(**json.loads(line)))
    qids = [r.qid for r in records]
    if len(qids) != len(set(qids)):
        raise ValueError("duplicate qids in eval set")
    return records


def split(
    records: list[EvalRecord], dev_frac: float = 0.7, seed: int = SEED
) -> tuple[list[EvalRecord], list[EvalRecord]]:
    """Stratified (by category) deterministic dev/test split."""
    rng = random.Random(seed)
    dev: list[EvalRecord] = []
    test: list[EvalRecord] = []
    by_cat: dict[str, list[EvalRecord]] = {}
    for r in sorted(records, key=lambda r: r.qid):
        by_cat.setdefault(r.category, []).append(r)
    for cat in sorted(by_cat):
        items = by_cat[cat][:]
        rng.shuffle(items)
        n_dev = round(len(items) * dev_frac)
        dev += items[:n_dev]
        test += items[n_dev:]
    return sorted(dev, key=lambda r: r.qid), sorted(test, key=lambda r: r.qid)


def get_split(path: str | Path, name: Literal["dev", "test", "all"]) -> list[EvalRecord]:
    """Convenience: load + return one split."""
    recs = load_eval_set(path)
    if name == "all":
        return recs
    dev, test = split(recs)
    return dev if name == "dev" else test
