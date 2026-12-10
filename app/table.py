"""Phase 2 / table reconstruction: OCR lines (text + boxes) -> rows -> columns -> structured JSON.

Change from the notebook: the header row is found by table-header WORDS (Test, Result, Unit,
Reference Range ...). The notebook picked the "most alphabetic" row, which was often the
patient-details line (NAME / AGE / SEX). Everything above the header is kept separately as
`pre_table_rows`, so patient details never become column names.
"""
import re
import statistics
from datetime import datetime, timezone

from . import config

HEADER_KEYWORDS = {
    "test", "tests", "investigation", "investigations", "parameter", "parameters", "analyte",
    "examination", "result", "results", "value", "observed", "unit", "units", "range", "reference",
    "normal", "flag", "method", "antibiotic", "antiblotic", "sensitivity", "interpretation",
    "description", "medicine", "medication", "drug", "dose", "dosage", "frequency",
}
PATIENT_LABELS = re.compile(
    r"\b(name|age|sex|gender|patient|date|referred|dr|doctor|mr|mrs|ms|phone|mobile|reg)\b", re.I)


def _items(ocr_clean):
    items = []
    for line in ocr_clean["lines"]:
        box, text = line.get("bounding_box"), (line.get("cleaned_text") or "").strip()
        if not text or not box or len(box) != 4:
            continue
        x1, y1, x2, y2 = box
        items.append({"text": text, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                      "center_x": (x1 + x2) / 2, "center_y": (y1 + y2) / 2,
                      "height": y2 - y1, "confidence": line.get("confidence")})
    return items


def group_rows(items):
    """Group boxes with a similar vertical centre into rows (tolerance from the median text height)."""
    heights = [i["height"] for i in items if i["height"] > 0]
    tolerance = (statistics.median(heights) if heights else 10) * 0.6
    rows = []
    for item in sorted(items, key=lambda i: i["center_y"]):
        if rows and abs(item["center_y"] - statistics.mean(b["center_y"] for b in rows[-1])) <= tolerance:
            rows[-1].append(item)
        else:
            rows.append([item])
    for row in rows:
        row.sort(key=lambda i: i["center_x"])
    return rows


def header_score(row):
    """How many boxes of the row look like column titles."""
    score = 0
    for item in row:
        words = re.findall(r"[a-z]+", item["text"].lower())
        if 0 < len(words) <= 4 and HEADER_KEYWORDS.intersection(words):
            score += 1
    return score


def find_header_row(rows):
    for index, row in enumerate(rows):
        if len(row) >= 2 and header_score(row) >= 2:
            return index                       # the first (top-most) table header
    return None


def _fallback_anchor_row(rows):
    """No header words found: use the widest row that does not look like patient details."""
    candidates = [r for r in rows if len(r) >= 3 and not any(PATIENT_LABELS.search(i["text"]) for i in r)]
    return max(candidates or rows, key=len)


def _unique(names):
    seen, result = {}, []
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        result.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    return result


def reconstruct_table(ocr_clean: dict) -> dict:
    rows = group_rows(_items(ocr_clean))
    text_rows = [{"row_number": n, "items": [{"text": i["text"], "confidence": i["confidence"]} for i in row]}
                 for n, row in enumerate(rows, start=1)]

    header_index = find_header_row(rows) if rows else None
    if header_index is not None:
        anchor_row, first_data, header_found = rows[header_index], header_index + 1, True
        names = [i["text"] for i in anchor_row]
    elif rows:
        anchor_row, first_data, header_found = _fallback_anchor_row(rows), 0, False
        names = [f"column_{n}" for n in range(1, len(anchor_row) + 1)]
    else:
        anchor_row, first_data, header_found, names = [], 0, False, []
    names = _unique(names)
    anchors = [(name, item["center_x"]) for name, item in zip(names, anchor_row)]

    medical_tests = []
    for number, row in enumerate(rows[first_data:], start=first_data + 1):
        cells = {name: [] for name, _ in anchors}
        for item in row:
            nearest = min(anchors, key=lambda a: abs(item["center_x"] - a[1]))[0]
            cells[nearest].append(item)
        values, review = {}, False
        for name, boxes in cells.items():
            confidences = [b["confidence"] for b in boxes if b["confidence"] is not None]
            confidence = sum(confidences) / len(confidences) if confidences else None
            manual = confidence is None or confidence < config.OCR_THRESHOLD
            review = review or manual
            values[name] = {"value": " ".join(b["text"] for b in boxes), "confidence": confidence,
                            "manual_review": manual}
        if any(v["value"] for v in values.values()):
            medical_tests.append({"row_number": number, "values": values,
                                  "quality": {"manual_review_required": review}})

    return {
        "report_metadata": {"source_image": ocr_clean.get("source_image"), "total_rows": len(medical_tests),
                            "total_columns": len(names), "header_found": header_found,
                            "processing_date": datetime.now(timezone.utc).isoformat(), "data_source": "OCR"},
        "table_columns": names,
        "pre_table_rows": text_rows[:header_index] if header_index is not None else [],
        "text_rows": text_rows,                 # every row in reading order (used for prescriptions)
        "medical_tests": medical_tests,
    }
