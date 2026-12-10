"""Phase 3A text preprocessing: unicode, zero-width/control characters, whitespace (all text, recursively).

Note: the notebook also had steps for 'test_name / unit / result' FIELDS. They looked for fixed key
names, which never exist in a table whose columns come from each report's own header, so they did
nothing. The later steps (NER rules) classify cells by their content instead.
"""
import re
import unicodedata
from datetime import datetime, timezone


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFC", value)
    value = value.replace("​", "").replace("﻿", "").replace(" ", " ")
    value = "".join(c for c in value if unicodedata.category(c) != "Cc" or c in "\n\t")
    return re.sub(r"\s+", " ", value).strip()


def _walk(data):
    if isinstance(data, dict):
        return {key: _walk(value) for key, value in data.items()}
    if isinstance(data, list):
        return [_walk(item) for item in data]
    return normalize_text(data) if isinstance(data, str) else data


def preprocess_report(report: dict) -> dict:
    cleaned = _walk(report)
    cleaned["preprocessing_metadata"] = {"status": "completed",
                                         "processed_at": datetime.now(timezone.utc).isoformat()}
    return cleaned
