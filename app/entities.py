"""Phase 3B (NER): medical dictionary + regex for results/units/ranges/flags + optional pretrained
biomedical model. Cells are classified by their CONTENT, never by column names, so this works for
any report layout. Output: test_records + entities (each linked to its source cell)."""
import re
import unicodedata
from datetime import datetime, timezone
from difflib import SequenceMatcher

from . import config

# Extend any time: canonical name -> spellings found on reports
MEDICAL_DICTIONARY = {
    "TEST": {
        "Hemoglobin": ["hemoglobin", "haemoglobin", "hb"],
        "Total WBC Count": ["total wbc count", "wbc", "white blood cells", "tlc"],
        "RBC Count": ["rbc", "rbc count", "red blood cells"],
        "Platelet Count": ["platelet count", "platelets", "plt"],
        "Hematocrit": ["hct", "hematocrit", "pcv"],
        "MCV": ["mcv"], "MCH": ["mch"], "MCHC": ["mchc"],
        "RDW-CV": ["rdw cv", "rdw"], "MPV": ["mpv"], "PDW": ["pdw"],
        "Neutrophils": ["neutrophils"], "Lymphocytes": ["lymphocytes"],
        "Eosinophils": ["eosinophils"], "Monocytes": ["monocytes"], "Basophils": ["basophils"],
        "Epithelial Cells": ["epithelial cells"], "Macrophages": ["macrophages"],
        "Bacteria": ["bacteria"], "Yeast Cells": ["yeast cells"], "Mucus": ["mucus"],
        "Color": ["color", "colour"], "Appearance": ["appearance"],
        "Organism Isolated": ["organism isolated"], "Growth": ["growth"],
        "AFB": ["afb", "acid fast bacilli"], "Fungal Culture": ["fungal culture"],
        "GeneXpert MTB/RIF": ["genexpert mtb rif"],
        "Total Cholesterol": ["total cholesterol"], "HDL Cholesterol": ["hdl", "hdl cholesterol"],
        "LDL Cholesterol": ["ldl", "ldl cholesterol"], "Triglycerides": ["triglycerides"],
        "Glucose": ["glucose", "fasting blood sugar", "random blood sugar"],
        "Creatinine": ["creatinine", "serum creatinine"], "Urea": ["urea", "blood urea"],
        "Bilirubin": ["bilirubin", "total bilirubin"], "ALT": ["alt", "sgpt"], "AST": ["ast", "sgot"],
        "TSH": ["tsh"],
    },
    "ANTIBIOTIC": {
        "Penicillin": ["penicillin"], "Amoxicillin": ["amoxicillin"], "Ceftriaxone": ["ceftriaxone"],
        "Levofloxacin": ["levofloxacin"], "Erythromycin": ["erythromycin"],
        "Clarithromycin": ["clarithromycin"], "Ciprofloxacin": ["ciprofloxacin"],
        "Azithromycin": ["azithromycin"],
    },
}


def simplify(text):
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"(?<=\b[a-z])\.", "", text)                  # R.B.C. -> rbc
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def match_dictionary(text, fuzzy_threshold=0.86):
    """Exact match first, then fuzzy match for OCR spelling mistakes (Amoxkillin)."""
    variants = [simplify(text), simplify(re.sub(r"\(.*?\)", "", text))]
    best = None
    for category, entries in MEDICAL_DICTIONARY.items():
        for canonical, aliases in entries.items():
            for alias in aliases:
                for variant in variants:
                    exact = variant == alias
                    if not exact and min(len(variant), len(alias)) < 5:
                        continue                                  # no fuzzy match on short codes
                    score = 1.0 if exact else SequenceMatcher(None, variant, alias).ratio()
                    if score >= fuzzy_threshold and (not best or score > best["match_score"]):
                        best = {"canonical_name": canonical, "category": category,
                                "match_type": "exact" if exact else "fuzzy", "match_score": round(score, 3)}
    return best


# ---------- results ----------
NUMBER = r"\d+(?:,\d{3})*(?:\.\d+)?"
QUALITATIVE = re.compile(
    r"^(negative|positive|not seen|seen|present|absent|nil|none|few|many|moderate|occasional|trace|"
    r"reactive|non[- ]?reactive|no growth|heavy growth|moderate growth|scanty growth|yellowish|"
    r"whitish|white|yellow|clear|turbid|purulent|mucoid)(\s*\(.*\))?$", re.I)
NUMERIC_RESULT = re.compile(
    rf"^(?P<comp><=|>=|≤|≥|<|>)?\s*(?P<num>{NUMBER})(?:\s*-\s*(?P<high>{NUMBER}))?"
    r"\s*(?P<unit>/?\s*[A-Za-z%µμ][\w%µμ./^]*)?$")


def to_float(s):
    return float(s.replace(",", ""))


def extract_result(text):
    m = NUMERIC_RESULT.match(text.strip())
    if m:
        high = m.group("high")
        return {"type": "range" if high else "numeric",
                "value": None if high else to_float(m.group("num")),
                "low": to_float(m.group("num")) if high else None,
                "high": to_float(high) if high else None,
                "comparator": m.group("comp"),
                "embedded_unit": (m.group("unit") or "").lstrip("/ ") or None}
    if QUALITATIVE.match(text.strip()):
        return {"type": "qualitative", "value": text.strip(), "comparator": None, "embedded_unit": None}
    return None


# ---------- units ----------
UNITS = {
    "g/dl": "g/dL", "gm/dl": "g/dL", "gm%": "g%", "g%": "g%", "mg/dl": "mg/dL", "g/l": "g/L",
    "mg/l": "mg/L", "mmol/l": "mmol/L", "µmol/l": "µmol/L", "iu/l": "IU/L", "u/l": "U/L",
    "miu/l": "mIU/L", "ng/ml": "ng/mL", "pg/ml": "pg/mL", "%": "%", "cmm": "/cmm", "/cmm": "/cmm",
    "cells/ul": "cells/µL", "/ul": "/µL", "mil./cmm": "million/cmm", "mill/cmm": "million/cmm",
    "million/cmm": "million/cmm", "fl": "fL", "pg": "pg", "hpf": "/HPF", "/hpf": "/HPF", "mm/hr": "mm/hr",
}


def extract_unit(text):
    if not text:
        return None
    return UNITS.get(text.lower().replace(" ", "").replace("μ", "µ"))


# ---------- reference ranges, flags, interpretation ----------
INTERPRETATIONS = {"sensitive": "Sensitive", "resistant": "Resistant", "intermediate": "Intermediate"}


def extract_interpretation(text):
    t = simplify(text)
    for key, label in INTERPRETATIONS.items():
        if SequenceMatcher(None, t, key).ratio() >= 0.85:          # "Sensitiva" -> Sensitive
            return label
    return None


def extract_flag(text):
    m = re.match(r"^(H|L|HIGH|LOW)\*?$", text.strip(), re.I)
    return m.group(1)[0].upper() if m else None


def extract_range(text):
    t = re.sub(r"[–—−]", "-", text.strip())
    unit = None
    m = re.match(r"^(.*\d)\s*/?\s*([A-Za-z%µ][A-Za-z%µ/.]*)$", t)
    if m and extract_unit(m.group(2)):
        t, unit = m.group(1), extract_unit(m.group(2))
    m = re.match(rf"^({NUMBER})\s*(?:-|to)\s*({NUMBER})$", t, re.I)
    if m:
        low, high = to_float(m.group(1)), to_float(m.group(2))
        return {"type": "interval", "low": low, "high": high, "unit": unit,
                "warning": "lower limit is greater than upper limit" if low > high else None}
    m = re.match(rf"^(<=|>=|≤|≥|<|>)\s*({NUMBER})$", t)
    if m:
        return {"type": "limit", "comparator": m.group(1), "limit": to_float(m.group(2)),
                "unit": unit, "warning": None}
    if "/" in text and all(QUALITATIVE.match(p.strip()) for p in text.split("/")):
        return {"type": "qualitative", "allowed": [p.strip() for p in text.split("/")],
                "unit": None, "warning": None}
    return None


def compute_flag(result, ref):
    """(flag, warnings). Never guesses when the OCR numbers look wrong."""
    if not result or not ref or result["type"] != "numeric" or ref["type"] != "interval":
        return None, []
    value, low, high = result["value"], ref["low"], ref["high"]
    if low > high:
        return None, ["Flag not computed: invalid reference range"]
    if result["comparator"]:
        return None, ["Flag not computed: result has a comparator"]
    if (high > 0 and value > high * 5) or (low > 0 and value < low / 5):
        return None, ["Result is far outside range: check for a missing decimal point"]
    return ("L" if value < low else "H" if value > high else "N"), []


# ---------- rows -> records ----------
SKIP_TEXT = re.compile(
    r"\b(name|age|sex|gender|date|dr\.?|doctor|mob\w*|phone|ref\w*|reg|id|lab\w*|patholog\w*|"
    r"location|center|centre|hospital|report|c/o)\b|\d{7,}|^dr[A-Z]", re.I)
ROW_HEADER_WORDS = {"test", "tests", "result", "results", "unit", "units", "reference range",
                    "normal range", "interpretation", "antibiotic", "antiblotic"}


def load_rows(report):
    """Read only table cells (text + OCR confidence). Column names are ignored."""
    rows = []
    for i, row in enumerate(report.get("medical_tests", [])):
        cells = []
        for column, cell in row.get("values", {}).items():
            text = re.sub(r"^[\s:;]+", "", str(cell.get("value") or "").strip())
            if text:
                cells.append({"text": text, "ocr_confidence": cell.get("confidence"),
                              "source_path": f"medical_tests[{i}].values[{column!r}].value"})
        rows.append({"row_number": row.get("row_number", i + 1), "cells": cells})
    return rows


def make_entity(text, label, row, cell, method="custom", **extra):
    start = max(cell["text"].find(text), 0)
    return {"text": text, "label": label, "confidence": None, "method": method,
            "start": start, "end": start + len(text), "row_number": row["row_number"],
            "source_path": cell["source_path"], "source_text": cell["text"],
            "ocr_confidence": cell["ocr_confidence"], **extra}


def parse_row(row):
    """One table row -> (record, entities)."""
    cells = row["cells"]
    if len(cells) < 2:
        return None, []
    if sum(simplify(c["text"]) in ROW_HEADER_WORDS for c in cells) >= 2:
        return None, []                                                  # repeated table header
    name_cell = cells[0]
    match = match_dictionary(name_cell["text"])
    if not match and any(SKIP_TEXT.search(c["text"]) or
                         re.search(r"\b(years?|yrs?|male|female)\b", c["text"], re.I) for c in cells):
        return None, []                                                  # patient / doctor details
    record = {"row_number": row["row_number"], "test_name": name_cell["text"],
              "canonical_name": match["canonical_name"] if match else None,
              "category": match["category"] if match else "UNKNOWN_TEST",
              "result": None, "unit": None, "reference_range": None, "interpretation": None,
              "reported_flag": None, "computed_flag": None, "unparsed": []}
    found = {}
    for cell in cells[1:]:
        text = cell["text"]
        interp, flag, unit = extract_interpretation(text), extract_flag(text), extract_unit(text)
        ref, res = extract_range(text), extract_result(text)
        if interp:
            record["interpretation"], found["INTERPRETATION"] = interp, cell
        elif flag and record["result"]:
            record["reported_flag"], found["FLAG"] = flag, cell
        elif unit and record["result"]:
            record["unit"], found["UNIT"] = unit, cell
        elif record["result"] is None and res:
            record["result"], found["RESULT"] = {"raw": text, **res}, cell
            if res["embedded_unit"]:
                record["unit"] = extract_unit(res["embedded_unit"])
        elif record["result"] and record["reference_range"] is None:
            record["reference_range"] = {"raw": text, **(ref or {
                "type": "unverified", "unit": None, "warning": "reference range format not recognised"})}
            found["REFERENCE_RANGE"] = cell
        elif record["result"] is None and match:
            record["result"], found["RESULT"] = {"raw": text, "type": "text", "value": text,
                                                 "comparator": None, "embedded_unit": None}, cell
        else:
            record["unparsed"].append(text)
    if not match and not (record["result"] and record["reference_range"]):
        return None, []                                                  # not a test row
    if not record["unit"] and record["reference_range"]:
        record["unit"] = record["reference_range"].get("unit")
    record["computed_flag"], record["flag_warnings"] = compute_flag(record["result"], record["reference_range"])
    entities = [make_entity(name_cell["text"], "ANTIBIOTIC" if record["category"] == "ANTIBIOTIC" else "TEST_NAME",
                            row, name_cell, method="dictionary" if match else "table_position",
                            canonical_name=record["canonical_name"],
                            match_score=match["match_score"] if match else None)]
    for label, cell in found.items():
        entities.append(make_entity(cell["text"], label, row, cell, method="regex"))
    return record, entities


# ---------- pretrained biomedical model ----------
KEEP_LABELS = {"Disease_disorder", "Sign_symptom", "Diagnostic_procedure", "Medication",
               "Biological_structure", "Therapeutic_procedure", "Severity"}


def is_clinical_sentence(text):
    if re.search(r"findings|evidence|suggestive|consistent|diagnos|impression|history|complain", text, re.I):
        return True
    return len(text.split()) >= 5 and not SKIP_TEXT.search(text)


def run_pretrained(rows, pipe, min_score=0.60):
    found = []
    for row in rows:
        for cell in row["cells"]:
            text = cell["text"]
            if not is_clinical_sentence(text):
                continue
            for p in pipe(text, aggregation_strategy="first"):
                if p["entity_group"] not in KEEP_LABELS or p["score"] < min_score:
                    continue
                start, end = int(p["start"]), int(p["end"])
                while start > 0 and text[start - 1].isalnum():
                    start -= 1
                while end < len(text) and text[end].isalnum():
                    end += 1
                found.append({"text": text[start:end], "label": p["entity_group"],
                              "confidence": round(float(p["score"]), 4), "method": "pretrained",
                              "start": start, "end": end, "row_number": row["row_number"],
                              "source_path": cell["source_path"], "source_text": text,
                              "ocr_confidence": cell["ocr_confidence"]})
    return found


# ---------- duplicates, negation, validation ----------
NEGATION = re.compile(r"\b(no evidence of|no|not|without|negative for|absence of)\b", re.I)
UNCERTAIN = re.compile(r"\b(likely|possible|probable|suspected|suggestive of|may)\b", re.I)


def remove_duplicates(entities):
    """Same cell + overlapping span = duplicate. Rules win; the model's answer is kept as extra info."""
    ordered = sorted(entities, key=lambda e: (e["method"] == "pretrained", -(e["confidence"] or 0)))
    kept = []
    for e in ordered:
        dup = next((k for k in kept if k["source_path"] == e["source_path"]
                    and e["start"] < k["end"] and e["end"] > k["start"]), None)
        if dup is None:
            kept.append(dict(e))
        elif e["method"] == "pretrained":
            dup.setdefault("model_predictions", []).append(
                {"text": e["text"], "label": e["label"], "confidence": e["confidence"]})
    return sorted(kept, key=lambda e: (e["row_number"], e["source_path"], e["start"]))


def assertion_status(e):
    """'No evidence of TB' must never be read as 'has TB'."""
    if e["method"] != "pretrained":
        return "not_applicable"
    before = re.split(r"[.;]|\bbut\b", e["source_text"][:e["start"]])[-1]
    if NEGATION.search(before):
        return "negated"
    if UNCERTAIN.search(before):
        return "uncertain"
    return "affirmed"


def validate_entity(e, record):
    warnings = []
    if e["source_text"][e["start"]:e["end"]] != e["text"]:
        warnings.append("Text position mismatch")
    if e["ocr_confidence"] is None or e["ocr_confidence"] < config.OCR_THRESHOLD:
        warnings.append("Low OCR confidence")
    if e["confidence"] is not None and e["confidence"] < 0.80:
        warnings.append("Low model confidence")
    if e.get("match_score") and e["match_score"] < 1:
        warnings.append("Fuzzy dictionary match: verify spelling")
    if e["method"] == "table_position":
        warnings.append("Test name not in dictionary")
    if record and e["label"] == "RESULT":
        warnings += record["flag_warnings"]
        if record["computed_flag"] and record["reported_flag"] and record["computed_flag"] != record["reported_flag"]:
            warnings.append("Printed flag disagrees with computed flag")
        if record["category"] == "ANTIBIOTIC" and re.fullmatch(r"2\d", record["result"]["raw"]):
            warnings.append("Possible OCR misread of the >= sign: check the image")
    if record and e["label"] == "REFERENCE_RANGE" and record["reference_range"]["warning"]:
        warnings.append(record["reference_range"]["warning"])
    return warnings


def build_ner_output(report: dict, ner_pipe=None) -> dict:
    rows = load_rows(report)
    records, custom = [], []
    for row in rows:
        record, entities = parse_row(row)
        if record:
            records.append(record)
            custom.extend(entities)
    pretrained = run_pretrained(rows, ner_pipe) if ner_pipe else []
    entities = remove_duplicates(custom + pretrained)
    record_by_row = {r["row_number"]: r for r in records}
    for i, e in enumerate(entities, 1):
        e["assertion"] = assertion_status(e)
        e["validation_warnings"] = validate_entity(e, record_by_row.get(e["row_number"]))
        e["validation_status"] = "review_required" if e["validation_warnings"] else "passed"
        e["entity_id"] = f"E{i:04d}"
    for r in records:
        issues = {w for e in entities if e["row_number"] == r["row_number"] for w in e["validation_warnings"]}
        issues |= set(r["flag_warnings"])
        if r["result"] is None:
            issues.add("Missing result")
        if r["unparsed"]:
            issues.add("Unparsed cells present")
        r["validation_warnings"] = sorted(issues)
        r["validation_status"] = "review_required" if issues else "passed"
        if issues:
            r["computed_flag"] = None                  # never pass a doubtful flag onward
        r["entity_ids"] = [e["entity_id"] for e in entities if e["row_number"] == r["row_number"]]
    return {"document_information": {"processed_at": datetime.now(timezone.utc).isoformat(),
                                     "pretrained_model_used": ner_pipe is not None,
                                     "total_records": len(records), "total_entities": len(entities)},
            "test_records": records, "entities": entities}
