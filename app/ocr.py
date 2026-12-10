"""Phase 2 OCR (PaddleOCR). The model is created once and reused (see models.py)."""
import cv2


def create_ocr():
    from paddleocr import PaddleOCR          # imported here so tests do not need PaddleOCR installed
    return PaddleOCR(lang="en", use_doc_orientation_classify=False,
                     use_doc_unwarping=False, use_textline_orientation=False)


def run_ocr(image, ocr, source_name=None) -> dict:
    """image -> {"source_image", "total_lines", "extracted_text", "lines":[{line_number,text,confidence,bounding_box}]}"""
    if image.ndim == 2:                       # PaddleOCR needs 3 channels
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    result = ocr.predict(image)
    data = result[0].json if result else {}
    data = data.get("res", data)
    texts = data.get("rec_texts", [])
    scores = data.get("rec_scores", [])
    boxes = data.get("rec_boxes", [])
    lines = [{"line_number": i + 1, "text": str(text), "confidence": float(scores[i]),
              "bounding_box": [int(v) for v in boxes[i]]} for i, text in enumerate(texts)]
    return {"source_image": source_name, "total_lines": len(lines),
            "extracted_text": "\n".join(texts), "lines": lines}
