"""Phase 2 / OCR output cleaning: whitespace, unicode, punctuation, confidence level, suspicious text.
The original OCR text is never changed; the cleaned text is stored next to it."""
import re
import unicodedata

SUSPICIOUS_PATTERNS = {
    "Replacement_Character": r"�",
    "Multiple_Decimal_Points": r"\d+\.\d+\.\d+",
    "Repeated_Characters": r"(.)\1{2,}",
    "Possible_OCR_Character_Confusion": r"\b(?:[0-9]+[OIl]|[OIl][0-9]+|[OIl]{2,})\b",
    "Unusual_Symbols": r"[^\w\s.,:;()/%+\-°µμ^'’≤≥<>=*]",
}


def clean_whitespace(text):
    return re.sub(r"[ \t]+", " ", text.replace(" ", " ")).strip()


def clean_unicode(text):
    text = unicodedata.normalize("NFC", text)
    return text.replace(" ", " ").replace("​", "").replace("﻿", "")


def clean_punctuation(text):
    text = re.sub(r"\s+([,;])", r"\1", text)
    text = re.sub(r"(?<!\d)\s+\.", ".", text)          # keeps decimals such as 129.9
    text = re.sub(r"([,;])(?=\S)", r"\1 ", text)
    text = re.sub(r":(?=\S)", ": ", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def classify_confidence(score):
    if score is None:
        return "Missing"
    return "High" if score >= 0.90 else "Medium" if score >= 0.70 else "Low"


def detect_suspicious_text(text):
    found = []
    for issue, pattern in SUSPICIOUS_PATTERNS.items():
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            found.append({"issue": issue, "matched_text": match.group()})
    return found


def clean_ocr_output(ocr_data: dict) -> dict:
    lines = []
    for line in ocr_data["lines"]:
        text = line["text"]
        cleaned = clean_punctuation(clean_unicode(clean_whitespace(text)))
        findings = detect_suspicious_text(cleaned)
        score = line.get("confidence")
        lines.append({
            **line,
            "cleaned_text": cleaned,
            "confidence_level": classify_confidence(score),
            "suspicious_issues": sorted({f["issue"] for f in findings}),
            "manual_review": bool(findings or score is None or score < 0.70),
        })
    cleaned_data = {**ocr_data, "lines": lines}
    cleaned_data["validation"] = {
        "total_lines_match": ocr_data["total_lines"] == len(lines),
        "lines_needing_review": sum(line["manual_review"] for line in lines),
    }
    return cleaned_data
