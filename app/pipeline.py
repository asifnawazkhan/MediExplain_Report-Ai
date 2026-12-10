"""The whole project in one place: image/PDF bytes -> information JSON -> explanation."""
from . import config, models
from .explain import explain_report
from .extract import extract_information, summarize
from .entities import build_ner_output
from .image_io import load_images
from .image_quality import preprocess_image
from .ocr import run_ocr
from .ocr_cleaning import clean_ocr_output
from .table import reconstruct_table
from .text_preprocess import preprocess_report


def analyze_image(image, ocr, ner_pipe, name="upload"):
    prep = preprocess_image(image)
    ocr_input = prep["processed_image"] if config.OCR_ON_PREPROCESSED else image
    ocr_data = run_ocr(ocr_input, ocr, source_name=name)
    cleaned = clean_ocr_output(ocr_data)
    report = preprocess_report(reconstruct_table(cleaned))
    ner_output = build_ner_output(report, ner_pipe)
    info = extract_information(ner_output, report)
    info["image_quality"] = {"assessment": prep["quality_assessment"], "techniques": prep["selected_techniques"]}
    info["ocr_summary"] = {"lines": ocr_data["total_lines"], **cleaned["validation"]}
    return info


def merge_pages(infos):
    """A multi-page PDF becomes one result (each row remembers its page)."""
    if len(infos) == 1:
        return infos[0]
    merged = {**infos[0], "lab_results": [], "prescriptions": [], "clinical_findings": [],
              "relationships": [], "pages": len(infos)}
    kinds = []
    for page, info in enumerate(infos, start=1):
        for key in ("lab_results", "prescriptions", "clinical_findings"):
            merged[key] += [{**row, "page": page} for row in info[key]]
        kinds += [k for k in info["document_information"]["report_type"] if k not in kinds and k != "unknown"]
        for field, value in info["report_metadata"].items():
            if value and not merged["report_metadata"].get(field):
                merged["report_metadata"][field] = value
    merged["document_information"] = {**infos[0]["document_information"], "report_type": kinds or ["unknown"]}
    merged["missing_metadata"] = [k for k, v in merged["report_metadata"].items() if not v]
    merged["validation_summary"] = summarize(merged)
    return merged


def analyze_upload(data: bytes, filename: str) -> dict:
    images = load_images(data, filename)
    ocr, ner_pipe = models.get_ocr(), models.get_ner()
    return merge_pages([analyze_image(img, ocr, ner_pipe, name=f"page_{n}")
                        for n, img in enumerate(images, start=1)])


def explain_upload(data: bytes, filename: str, lang="roman_urdu", use_llm=True) -> dict:
    info = analyze_upload(data, filename)
    return {"extraction": info, "explanation": explain_report(info, lang=lang, use_llm=use_llm)}
