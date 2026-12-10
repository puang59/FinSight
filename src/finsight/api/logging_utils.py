"""Structured JSON logging + the query/feedback logs used for monitoring."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

from finsight.utils.cache import sha256_text

_lock = threading.Lock()


class JsonFormatter(logging.Formatter):
    """One JSON object per log line; `extra={"fields": {...}}` is merged in."""

    def format(self, record: logging.LogRecord) -> str:
        data: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            data.update(fields)
        return json.dumps(data, ensure_ascii=False, default=str)


def setup_json_logging(level: str = "INFO") -> None:
    """Route root logging through the JSON formatter."""
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    for noisy in ("httpx", "httpx2", "httpcore", "urllib3", "huggingface_hub", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Thread-safe append of one JSON line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock, path.open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def query_log_record(
    request_id: str, endpoint: str, question: str, log_questions: bool, **fields: Any
) -> dict[str, Any]:
    """Query-log row: question hash always, raw question only if LOG_QUESTIONS=true."""
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
        "request_id": request_id,
        "endpoint": endpoint,
        "question_hash": sha256_text(question.strip().lower())[:16],
        **fields,
    }
    if log_questions:
        rec["question"] = question
    return rec
