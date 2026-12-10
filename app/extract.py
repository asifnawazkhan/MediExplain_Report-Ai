"""Phase 3C information extraction: connect entities into meaningful records.
test -> result -> unit -> reference range, report metadata, prescriptions, missing fields, validation."""
import re
from datetime import datetime, timezone

from . import config

# ---------- 3C.5 report metadata ----------
FIELDS = {   # field: (label pattern, shape of a valid value)
    "patient_name": (r"patient'?s?\s*name|name|namb",
                     r"(?:(?:mr|mrs|ms|miss|master)\.?\s*)?[A-Za-z][A-Za-z .']{2,40}"),
    "age": (r"age", r"\d{1,3}\s*(?:years?|yrs?|y|months?|days?)?"),
    "gender": (r"sex|gender", r"male|female|m|f|other"),
    "sample_type": (r"sample(?:\s*type)?|specimen", r"[A-Za-z][A-Za-z ]{2,30}"),
    "report_date": (r"report(?:ed|ing)?\s*(?:date|on)|date",
                    r"\d{1,2}[-/. ](?:\d{1,2}|[A-Za-z]{3,9})[-/. ]\d{2,4}"),
    "referred_by": (r"ref(?:erred)?\.?\s*(?:by|dr)\.?", r"(?:dr\.?\s*)?[A-Za-z][A-Za-z .']{2,40}"),
    "patient_id": (r"(?:patient|reg(?:istration)?|lab|mr)\s*(?:id|no|number)\.?",
                   r"[A-Za-z0-9/-]*\d[A-Za-z0-9/-]*"),
}
ANY_LABEL = re.compile(r"^(?:%s)\s*[:.\-]*$" % "|".join(f[0] for f in FIELDS.values()), re.I)


def text_sequence(report):
    """All report text in reading order: lines above the table first, then table cells."""
    seq = []
    pre_rows = report.get("pre_table_rows", [])
    for row in pre_rows:
        for item in row["items"]:
            seq.append((item["text"], f"pre_table_rows[{row['row_number']}]", item["confidence"]))
    if not pre_rows:                                      # old-style JSON: details may sit in column names
        seq += [(str(c), "table_columns", None) for c in report.get("table_columns", [])]
    for i, row in enumerate(report.get("medical_tests", [])):
        for col, cell in row.get("values", {}).items():
            if str(cell.get("value") or "").strip():
                seq.append((str(cell["value"]), f"medical_tests[{i}].values[{col!r}]", cell.get("confidence")))
    return [(t.strip(), p, c) for t, p, c in seq]


def extract_metadata(report):
    seq, meta = text_sequence(report), {}
    for field, (label, valid) in FIELDS.items():
        found = None
        for i, (text, path, conf) in enumerate(seq):
            m = re.match(rf"^(?:{label})(?![A-Za-z])\s*[:.\-]*\s*(.*)$", text, re.I)
            if not m:
                continue
            candidates = [(m.group(1), path, conf)] if m.group(1) else seq[i + 1:i + 2]
            for value, p, c in candidates:
                value = value.strip(" :;-")
                if re.fullmatch(valid, value, re.I) and not ANY_LABEL.match(value):
                    found = {"value": value, "source_path": p, "ocr_confidence": c,
                             "needs_review": c is None or c < config.OCR_THRESHOLD}
            if found:
                break
        meta[field] = found
    return meta


# ---------- 3C.6 prescriptions ----------
FORM = r"\b(tab(?:let)?|cap(?:sule)?|syp|syrup|inj(?:ection)?|drops?|cream|ointment|susp(?:ension)?|inhaler|sachet)\b\.?"
DOSE = r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|iu|units?)\b(?!\s*/)"
FREQUENCY = {
    r"\b(?:od|once (?:a day|daily))\b": "once daily",
    r"\b(?:bd|bid|twice (?:a day|daily))\b": "twice daily",
    r"\b(?:tds|tid|thrice daily|three times (?:a day|daily))\b": "three times daily",
    r"\b(?:qid|qds|four times (?:a day|daily))\b": "four times daily",
    r"\bhs\b|\bat bed ?time\b": "at bedtime",
    r"\b(?:sos|prn|as needed)\b": "only when needed",
}
PATTERN_FREQ = r"(?<![\d.])([01½])\s*[+\-]\s*([01½])\s*[+\-]\s*([01½])(?![\d.])"
DURATION = r"(?:\bfor\b|\bx\b|×)?\s*\b(\d+)\s*(days?|weeks?|months?)\b"


def parse_medicine(line):
    form, dose = re.search(FORM, line, re.I), re.search(DOSE, line, re.I)
    freq_text = freq = None
    p = re.search(PATTERN_FREQ, line)
    if p:
        freq_text, freq = p.group(0), "morning {} - afternoon {} - night {}".format(*p.groups())
    else:
        for pattern, meaning in FREQUENCY.items():
            f = re.search(pattern, line, re.I)
            if f:
                freq_text, freq = f.group(0), meaning
                break
    if not ((form and (dose or freq)) or (dose and freq)):
        return None
    name = line[form.end():] if form and form.start() < 6 else line
    cut = [x.start() for x in (re.search(DOSE, name, re.I), re.search(PATTERN_FREQ, name),
                               re.search(re.escape(freq_text), name) if freq_text else None,
                               re.search(DURATION, name, re.I)) if x]
    name = name[:min(cut)] if cut else name
    name = re.sub(FORM, "", name, flags=re.I).strip(" .,:-0123456789)")
    duration = re.search(DURATION, line, re.I)
    return {"medicine": name or None, "form": form.group(1) if form else None,
            "dosage": dose.group(0) if dose else None, "frequency": freq, "frequency_as_written": freq_text,
            "duration": f"{duration.group(1)} {duration.group(2)}" if duration else None, "source_text": line}


def extract_prescriptions(report, skip_rows):
    found = []
    for row in report.get("text_rows", []):
        if row["row_number"] in skip_rows:
            continue                                  # lab / antibiotic-sensitivity rows are not medicines
        item = parse_medicine(" ".join(i["text"] for i in row["items"]))
        if item:
            confs = [i["confidence"] for i in row["items"] if i["confidence"] is not None]
            item.update(row_number=row["row_number"], ocr_confidence=min(confs) if confs else None,
                        missing_fields=[], status="review_required")   # a person must confirm medicines
            item["missing_fields"] = [k for k in ("medicine", "dosage", "frequency", "duration") if not item[k]]
            found.append(item)
    return found


# ---------- 3C.1 - 3C.4, 3C.7 - 3C.9 ----------
def _source(record, entity_by_id, label):
    for i in record["entity_ids"]:
        e = entity_by_id.get(i)
        if e and e["label"] == label:
            return {"entity_id": i, "source_path": e["source_path"], "ocr_confidence": e["ocr_confidence"]}
    return None


def extract_information(ner_output: dict, report: dict) -> dict:
    entity_by_id = {e["entity_id"]: e for e in ner_output["entities"]}

    relationships = []                                                         # 3C.1
    for r in ner_output["test_records"]:
        linked = [entity_by_id[i] for i in r["entity_ids"]]
        head = next((e for e in linked if e["label"] in ("TEST_NAME", "ANTIBIOTIC")), None)
        if head:
            relationships += [{"row_number": r["row_number"], "from": head["entity_id"], "to": e["entity_id"],
                               "relation": "HAS_" + e["label"]}
                              for e in linked if e["label"] in ("RESULT", "UNIT", "REFERENCE_RANGE", "INTERPRETATION", "FLAG")]

    names = [r["test_name"].lower() for r in ner_output["test_records"]]
    lab_results = []
    for r in ner_output["test_records"]:
        res, ref = r["result"], r["reference_range"]
        head_label = "ANTIBIOTIC" if r["category"] == "ANTIBIOTIC" else "TEST_NAME"
        sources = {"test_name": _source(r, entity_by_id, head_label), "result": _source(r, entity_by_id, "RESULT"),   # 3C.2
                   "unit": _source(r, entity_by_id, "UNIT"),                                                           # 3C.3
                   "reference_range": _source(r, entity_by_id, "REFERENCE_RANGE")}                                     # 3C.4
        missing = []                                                           # 3C.7: missing stays null, never guessed
        if not res:
            missing.append("result")
        if res and res["type"] in ("numeric", "range") and r["category"] != "ANTIBIOTIC":
            if not r["unit"]:
                missing.append("unit")
            if not ref:
                missing.append("reference_range")
        if r["category"] == "ANTIBIOTIC" and not r["interpretation"]:
            missing.append("interpretation")
        issues = set(r["validation_warnings"]) | {f"Missing {f}" for f in missing}      # 3C.9
        if names.count(r["test_name"].lower()) > 1:
            issues.add("Test name appears more than once")
        for field, src in sources.items():
            if src and (src["ocr_confidence"] is None or src["ocr_confidence"] < config.OCR_THRESHOLD):
                issues.add(f"Low OCR confidence: {field}")
        lab_results.append({
            "row_number": r["row_number"], "test_name": r["test_name"], "standard_name": r["canonical_name"],
            "category": r["category"],
            "result": None if not res else {k: res.get(k) for k in ("raw", "type", "value", "low", "high", "comparator")},
            "unit": r["unit"],
            "unit_origin": None if not r["unit"] else "unit_column" if sources["unit"] else "taken_from_result_or_range",
            "reference_range": None if not ref else {k: v for k, v in ref.items() if k != "warning"},
            "interpretation": r["interpretation"], "reported_flag": r["reported_flag"],
            "flag": None if issues else r["computed_flag"],
            "sources": sources, "missing_fields": missing, "issues": sorted(issues),
            "status": "review_required" if issues else "passed"})

    skip = {r["row_number"] for r in lab_results if r["category"] == "ANTIBIOTIC" or r["interpretation"]}
    metadata = extract_metadata(report)
    prescriptions = extract_prescriptions(report, skip)
    kinds = (["lab_report"] if lab_results else []) + \
            (["culture_sensitivity"] if any(r["category"] == "ANTIBIOTIC" for r in lab_results) else []) + \
            (["prescription"] if prescriptions else [])
    final = {
        "document_information": {"processed_at": datetime.now(timezone.utc).isoformat(),
                                 "report_type": kinds or ["unknown"]},                                  # 3C.8
        "report_metadata": metadata,
        "missing_metadata": [k for k, v in metadata.items() if not v],
        "lab_results": lab_results,
        "prescriptions": prescriptions,
        "clinical_findings": [{"text": e["text"], "type": e["label"], "assertion": e["assertion"],
                               "confidence": e["confidence"], "context": e["source_text"],
                               "needs_review": e["validation_status"] != "passed"}
                              for e in ner_output["entities"] if e["method"] == "pretrained"],
        "relationships": relationships,
    }
    final["validation_summary"] = summarize(final, relationships, entity_by_id)
    return final


def summarize(final, relationships=None, entity_by_id=None):
    total = len(final["lab_results"])
    passed = sum(r["status"] == "passed" for r in final["lab_results"])
    summary = {"total_lab_results": total, "passed": passed, "review_required": total - passed,
               "pass_rate_percent": round(100 * passed / total, 1) if total else None,
               "prescriptions_to_confirm": len(final["prescriptions"])}
    if relationships is not None:
        summary["broken_relationships"] = sum(r["from"] not in entity_by_id or r["to"] not in entity_by_id
                                              for r in relationships)
    return summary
