"""Test helpers: render a fake lab report image and a fake OCR that 'reads' it."""
import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = None
try:
    FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
except Exception:
    FONT = ImageFont.load_default()

BLOOD_REPORT = [   # (x, y, text, ocr confidence)
    (60, 40, "Al Noor Medical Laboratory", 0.99),
    (60, 100, "NAME : Mrs. Ranjana Bhalande", 0.97), (700, 100, "AGE : 54 Years", 0.96),
    (60, 140, "SEX : Female", 0.98), (700, 140, "Date : 28/11/2025", 0.95),
    (60, 180, "Ref By : Dr. Abhijit Kolhe", 0.95),
    (60, 260, "Test", 0.99), (400, 260, "Result", 0.99), (600, 260, "Unit", 0.99), (800, 260, "Reference Range", 0.99),
    (60, 320, "Hemoglobin", 0.99), (400, 320, "12.7", 0.98), (600, 320, "g/dL", 0.97), (800, 320, "12-16", 0.97),
    (60, 370, "Total WBC Count", 0.98), (400, 370, "8100", 0.98), (600, 370, "/cmm", 0.9), (800, 370, "4000-11000", 0.96),
    (60, 420, "Platelet Count", 0.98), (400, 420, "100000", 0.97), (600, 420, "/cmm", 0.9), (800, 420, "150000-400000", 0.96),
    (60, 470, "Bilirubin", 0.98), (400, 470, "3.1", 0.97), (600, 470, "mg/dL", 0.96), (800, 470, "0.2-1.2", 0.96),
    (60, 520, "Lymphocytes", 0.98), (400, 520, "20", 0.97), (600, 520, "%", 0.9), (800, 520, "2040", 0.55),   # OCR lost the dash
]
CULTURE = [
    (60, 60, "Patient Name.", 0.9), (300, 60, "Sutan Ria", 0.95), (600, 60, "Sample Type", 0.95), (850, 60, "Sputum", 0.97),
    (60, 160, "Test", 0.99), (400, 160, "Result", 0.99), (700, 160, "Reference Range", 0.99),
    (60, 220, "Organism Isolated", 0.97), (400, 220, "Streptococcus pneumoniae", 0.96),
    (60, 270, "Penicillin", 0.97), (400, 270, "<=0.06", 0.95), (700, 270, "Sensitive", 0.96),
    (60, 320, "Erythromycin", 0.97), (400, 320, "28", 0.9), (700, 320, "Resistant", 0.96),
]
PRESCRIPTION = [
    (60, 60, "Tab. Panadol 500 mg 1+0+1 for 5 days", 0.93),
    (60, 120, "Cap Amoxil 250mg TDS x 7 days", 0.9),
]


def render(items, size=(1200, 700)):
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    for x, y, text, _ in items:
        draw.text((x, y), text, fill="black", font=FONT)
    return image


def to_png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class FakeResult:
    def __init__(self, data):
        self.json = {"res": data}


class FakeOCR:
    """Behaves like PaddleOCR.predict(), but returns the known text and its real pixel boxes."""
    def __init__(self, items, scale=1.0):
        self.items, self.scale = items, scale

    def predict(self, image):
        draw = ImageDraw.Draw(Image.new("RGB", (10, 10)))
        texts, scores, boxes = [], [], []
        for x, y, text, conf in self.items:
            left, top, right, bottom = draw.textbbox((x, y), text, font=FONT)
            texts.append(text)
            scores.append(conf)
            boxes.append(np.array([left, top, right, bottom]) * self.scale)
        return [FakeResult({"rec_texts": texts, "rec_scores": scores, "rec_boxes": boxes})]
