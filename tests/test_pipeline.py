import json

import pytest

from app import models, pipeline
from app.image_io import InvalidUpload, load_images
from app.table import find_header_row, group_rows
from tests.helpers import BLOOD_REPORT, CULTURE, PRESCRIPTION, FakeOCR, render, to_png


def run(items):
    image = render(items)
    models.set_models(ocr=FakeOCR(items, scale=1.0), ner=None)
    return pipeline.analyze_upload(to_png(image), "report.png")


def lab(info, name):
    return next(r for r in info["lab_results"] if r["standard_name"] == name)


def test_blood_report_extraction():
    info = run(BLOOD_REPORT)
    meta = {k: v and v["value"] for k, v in info["report_metadata"].items()}
    assert meta["patient_name"] == "Mrs. Ranjana Bhalande" and meta["age"] == "54 Years"
    assert meta["gender"] == "Female" and meta["report_date"] == "28/11/2025"
    assert info["document_information"]["report_type"] == ["lab_report"]
    assert len(info["lab_results"]) == 5                      # patient lines are NOT tests
    hb = lab(info, "Hemoglobin")
    assert (hb["result"]["value"], hb["unit"], hb["reference_range"]["raw"], hb["flag"]) == (12.7, "g/dL", "12-16", "N")
    assert lab(info, "Platelet Count")["flag"] == "L"
    assert lab(info, "Bilirubin")["flag"] == "H"
    lymph = lab(info, "Lymphocytes")                          # OCR lost the dash: must NOT get a flag
    assert lymph["flag"] is None and lymph["status"] == "review_required"


def test_culture_report():
    info = run(CULTURE)
    assert "culture_sensitivity" in info["document_information"]["report_type"]
    pen = lab(info, "Penicillin")
    assert pen["interpretation"] == "Sensitive" and pen["status"] == "passed"
    ery = lab(info, "Erythromycin")
    assert ery["interpretation"] == "Resistant" and ery["status"] == "review_required"   # "28" may be ">=8"
    assert info["prescriptions"] == []                        # antibiotic rows are not prescriptions
    assert info["report_metadata"]["sample_type"]["value"] == "Sputum"


def test_prescription():
    info = run(PRESCRIPTION)
    meds = {p["medicine"]: p for p in info["prescriptions"]}
    assert meds["Panadol"]["dosage"] == "500 mg" and meds["Panadol"]["duration"] == "5 days"
    assert meds["Amoxil"]["frequency"] == "three times daily"
    assert all(p["status"] == "review_required" for p in info["prescriptions"])


def test_header_row_is_the_table_header_not_patient_line():
    from tests.helpers import FakeOCR as F
    from app.ocr import run_ocr
    from app.ocr_cleaning import clean_ocr_output
    from app.table import _items
    import numpy as np
    ocr = run_ocr(np.array(render(BLOOD_REPORT)), F(BLOOD_REPORT), "x")
    rows = group_rows(_items(clean_ocr_output(ocr)))
    header = rows[find_header_row(rows)]
    assert [i["text"] for i in header] == ["Test", "Result", "Unit", "Reference Range"]


def test_upload_validation():
    with pytest.raises(InvalidUpload):
        load_images(b"hello", "x.txt")
    with pytest.raises(InvalidUpload):
        load_images(b"not an image", "x.png")
    with pytest.raises(InvalidUpload):
        load_images(b"", "x.png")
    with pytest.raises(InvalidUpload):
        load_images(b"%PDF-broken", "x.pdf")


def test_pdf_pages(tmp_path):
    import pymupdf
    doc = pymupdf.open()
    for text in ("page one", "page two"):
        doc.new_page().insert_text((72, 72), text)
    images = load_images(doc.tobytes(), "two.pdf")
    assert len(images) == 2 and images[0].ndim == 3


def test_pretrained_ner_plumbing_and_negation():
    items = BLOOD_REPORT[:15] + [(60, 600, "X-ray findings: no evidence of tuberculosis in the lungs", 0.95)]
    image = render(items)

    def fake_ner(text, aggregation_strategy=None):
        i = text.find("tuberculosis")
        return [{"entity_group": "Disease_disorder", "score": 0.97, "start": i, "end": i + 12}] if i >= 0 else []
    models.set_models(ocr=FakeOCR(items), ner=fake_ner)
    info = pipeline.analyze_upload(to_png(image), "r.png")
    finding = info["clinical_findings"][0]
    assert finding["text"] == "tuberculosis" and finding["assertion"] == "negated"
