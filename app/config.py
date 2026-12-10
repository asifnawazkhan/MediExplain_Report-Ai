"""All settings in one place. Change them with environment variables, not by editing code."""
import os
from pathlib import Path

try:                                   # optional: read settings from a .env file
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))              # only used when SAVE_RESULTS=true
SAVE_RESULTS = os.getenv("SAVE_RESULTS", "false").lower() == "true"

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_PIXELS = int(os.getenv("MAX_PIXELS", str(25_000_000)))
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "5"))
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".pdf"}

OCR_THRESHOLD = 0.80                                          # below this a value needs review
OCR_ON_PREPROCESSED = os.getenv("OCR_ON_PREPROCESSED", "true").lower() == "true"
OCR_BACKEND = os.getenv("OCR_BACKEND", "auto").lower()        # auto | paddle | gemini | ocrspace
OCRSPACE_API_KEY = os.getenv("OCRSPACE_API_KEY", "helloworld")

NER_ENABLED = os.getenv("NER_ENABLED", "true").lower() == "true"
NER_MODEL_NAME = os.getenv("NER_MODEL_NAME", "d4data/biomedical-ner-all")
LOAD_MODELS_ON_STARTUP = os.getenv("LOAD_MODELS_ON_STARTUP", "true").lower() == "true"

CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",") if o.strip()]


def llm_settings():
    """Read at call time so a changed .env / secret is picked up."""
    provider = os.getenv("LLM_PROVIDER", "none").lower()          # none | anthropic | openai | gemini
    default_model = "claude-sonnet-5-5" if provider == "anthropic" else ""
    return {
        "provider": provider,
        "model": os.getenv("LLM_MODEL", default_model),
        "api_key": os.getenv("LLM_API_KEY", ""),
        "base_url": os.getenv("LLM_BASE_URL", ""),                # OpenAI-compatible server (Ollama, vLLM...)
        "timeout": float(os.getenv("LLM_TIMEOUT", "60")),
    }
