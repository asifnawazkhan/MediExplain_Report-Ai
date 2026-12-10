"""Heavy models are created ONCE (at server start) and reused for every request."""
from . import config

_state = {"ocr": None, "ner": None, "ner_loaded": False}


def get_ocr():
    if _state["ocr"] is None:
        backend = config.OCR_BACKEND
        if backend == "auto":
            try:
                import paddleocr  # noqa: F401
                backend = "paddle"
            except ImportError:
                llm = config.llm_settings()
                backend = "gemini" if llm["provider"] == "gemini" and llm["api_key"] else "ocrspace"
        if backend == "paddle":
            from .ocr import create_ocr
            _state["ocr"] = create_ocr()
        else:
            _state["ocr"] = backend
    return _state["ocr"]


def get_ner():
    """Pretrained biomedical NER pipeline, or None if disabled / not installed."""
    if not config.NER_ENABLED:
        return None
    if not _state["ner_loaded"]:
        try:
            import torch
            from transformers import pipeline
            _state["ner"] = pipeline("token-classification", model=config.NER_MODEL_NAME,
                                     tokenizer=config.NER_MODEL_NAME, aggregation_strategy="simple",
                                     device=0 if torch.cuda.is_available() else -1)
        except Exception as error:                         # the rule-based extraction still works
            print("NER model not loaded:", type(error).__name__)
            _state["ner"] = None
        _state["ner_loaded"] = True
    return _state["ner"]


def load_all():
    get_ocr()
    get_ner()


def set_models(ocr=None, ner=None):
    """Used by tests to plug in fake models."""
    _state.update(ocr=ocr, ner=ner, ner_loaded=True)
