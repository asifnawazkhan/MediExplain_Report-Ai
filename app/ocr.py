"""Phase 2 OCR: PaddleOCR locally, or lightweight cloud OCR (Gemini Vision / OCR.space) on low-RAM hosts."""
import base64
import json
import re

import cv2
import httpx

from . import config


def create_ocr():
    from paddleocr import PaddleOCR          # imported here so tests/Render do not need PaddleOCR installed
    return PaddleOCR(lang="en", use_doc_orientation_classify=False,
                     use_doc_unwarping=False, use_textline_orientation=False)


def _ensure_bgr(image):
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image


def _encode_jpeg(image, max_bytes=950_000) -> bytes:
    img = _ensure_bgr(image)
    for scale in (1.0, 0.75, 0.5):
        resized = img if scale == 1.0 else cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        for quality in (88, 72, 55):
            ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            if ok and len(buf) <= max_bytes:
                return buf.tobytes()
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
    if not ok:
        raise RuntimeError("Failed to encode image for OCR.")
    return buf.tobytes()


def _format_result(source_name, lines):
    return {
        "source_image": source_name,
        "total_lines": len(lines),
        "extracted_text": "\n".join(line["text"] for line in lines),
        "lines": lines,
    }


def _run_ocrspace(image, source_name) -> dict:
    jpg = _encode_jpeg(image)
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(
            "https://api.ocr.space/parse/image",
            data={
                "apikey": config.OCRSPACE_API_KEY,
                "language": "eng",
                "isOverlayRequired": "true",
                "OCREngine": "2",
                "scale": "true",
            },
            files={"file": ("report.jpg", jpg, "image/jpeg")},
        )
        resp.raise_for_status()
        payload = resp.json()

    if payload.get("IsErroredOnProcessing"):
        err = payload.get("ErrorMessage") or payload.get("ErrorDetails") or "OCR.space failed"
        raise RuntimeError(str(err))

    parsed = (payload.get("ParsedResults") or [{}])[0]
    overlay_lines = (parsed.get("TextOverlay") or {}).get("Lines") or []
    lines = []
    if overlay_lines:
        for i, item in enumerate(overlay_lines, start=1):
            text = (item.get("LineText") or "").strip()
            if not text:
                continue
            words = item.get("Words") or []
            if words:
                x1 = min(int(w.get("Left", 0)) for w in words)
                y1 = min(int(w.get("Top", 0)) for w in words)
                x2 = max(int(w.get("Left", 0)) + int(w.get("Width", 0)) for w in words)
                y2 = max(int(w.get("Top", 0)) + int(w.get("Height", 0)) for w in words)
            else:
                x1 = y1 = x2 = y2 = 0
            lines.append({"line_number": i, "text": text, "confidence": 0.95, "bounding_box": [x1, y1, x2, y2]})
    else:
        raw_lines = [ln.strip() for ln in (parsed.get("ParsedText") or "").splitlines() if ln.strip()]
        for i, text in enumerate(raw_lines, start=1):
            lines.append({"line_number": i, "text": text, "confidence": 0.90, "bounding_box": [0, i * 20, 400, i * 20 + 16]})
    return _format_result(source_name, lines)


def _run_gemini_ocr(image, source_name) -> dict:
    llm = config.llm_settings()
    key = llm["api_key"]
    model = llm["model"] or "gemini-2.5-flash"
    if not key:
        raise RuntimeError("LLM_API_KEY is required for Gemini OCR.")

    h, w = image.shape[:2]
    b64 = base64.b64encode(_encode_jpeg(image, max_bytes=3_000_000)).decode("ascii")
    prompt = (
        "Read every line of text in this medical report image in top-to-bottom, left-to-right order. "
        "Keep separate columns on the same row as separate entries with their own bounding box. "
        'Return JSON only: {"lines": [{"text": "...", "box_2d": [ymin, xmin, ymax, xmax]}]} '
        "where box_2d uses 0-1000 normalized coordinates."
    )
    gemini_err = None
    models_to_try = [model] if model == "gemini-2.5-flash" else [model, "gemini-2.5-flash"]
    for candidate_model in models_to_try:
        try:
            with httpx.Client(timeout=llm["timeout"]) as client:
                resp = client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{candidate_model}:generateContent",
                    headers={"x-goog-api-key": key},
                    json={
                        "contents": [{
                            "role": "user",
                            "parts": [
                                {"inlineData": {"mimeType": "image/jpeg", "data": b64}},
                                {"text": prompt},
                            ],
                        }],
                        "generationConfig": {
                            "responseMimeType": "application/json",
                            "temperature": 0,
                            "responseSchema": {
                                "type": "OBJECT",
                                "properties": {
                                    "lines": {
                                        "type": "ARRAY",
                                        "items": {
                                            "type": "OBJECT",
                                            "properties": {
                                                "text": {"type": "STRING"},
                                                "box_2d": {"type": "ARRAY", "items": {"type": "INTEGER"}},
                                            },
                                            "required": ["text", "box_2d"],
                                        },
                                    }
                                },
                                "required": ["lines"],
                            },
                        },
                    },
                )
                resp.raise_for_status()
                raw_text = "".join(p.get("text", "") for p in resp.json()["candidates"][0]["content"]["parts"])

            match = re.search(r"\{.*\}", raw_text, re.S)
            parsed = json.loads(match.group(0) if match else raw_text)
            gemini_err = None
            break
        except Exception as exc:
            gemini_err = f"Gemini OCR ({candidate_model}): {type(exc).__name__}: {exc}"
            print(gemini_err)
    if gemini_err is not None:
        try:
            return _run_ocrspace(image, source_name)
        except Exception as ocr_exc:
            raise RuntimeError(f"{gemini_err} | OCR.space fallback: {type(ocr_exc).__name__}: {ocr_exc}") from ocr_exc

    lines = []
    for i, item in enumerate(parsed.get("lines", []), start=1):
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        box = item.get("box_2d") or [0, 0, 0, 0]
        if len(box) < 4:
            box = [0, 0, 0, 0]
        ymin, xmin, ymax, xmax = (float(v) for v in box[:4])
        lines.append({
            "line_number": i,
            "text": text,
            "confidence": 0.95,
            "bounding_box": [int(xmin * w / 1000), int(ymin * h / 1000), int(xmax * w / 1000), int(ymax * h / 1000)],
        })
    return _format_result(source_name, lines)


def run_ocr(image, ocr, source_name=None) -> dict:
    """image -> {"source_image", "total_lines", "extracted_text", "lines":[{line_number,text,confidence,bounding_box}]}"""
    if ocr == "ocrspace":
        return _run_ocrspace(image, source_name)
    if ocr == "gemini":
        return _run_gemini_ocr(image, source_name)

    result = ocr.predict(_ensure_bgr(image))
    data = result[0].json if result else {}
    data = data.get("res", data)
    texts = data.get("rec_texts", [])
    scores = data.get("rec_scores", [])
    boxes = data.get("rec_boxes", [])
    lines = [{"line_number": i + 1, "text": str(text), "confidence": float(scores[i]),
              "bounding_box": [int(v) for v in boxes[i]]} for i, text in enumerate(texts)]
    return _format_result(source_name, lines)
