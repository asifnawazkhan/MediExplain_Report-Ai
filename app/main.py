"""FastAPI server.  Run:  uvicorn app.main:app --host 0.0.0.0 --port 8000"""
import json
import traceback
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool

from . import config, models, pipeline
from .explain import LANGUAGES
from .image_io import InvalidUpload


@asynccontextmanager
async def lifespan(app):
    if config.LOAD_MODELS_ON_STARTUP:
        await run_in_threadpool(models.load_all)           # slow: done once, not per request
    yield


app = FastAPI(title="AI Medical Report Explainer", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])


async def _read_upload(file: UploadFile) -> bytes:
    data = await file.read(config.MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File is too large (maximum {config.MAX_UPLOAD_MB} MB).")
    return data


def _save(result: dict):
    if config.SAVE_RESULTS:                                # off by default: reports are private
        folder = config.DATA_DIR / "results"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{uuid.uuid4().hex}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


@app.get("/health")
def health():
    return {"status": "ok", "llm_provider": config.llm_settings()["provider"],
            "languages": list(LANGUAGES)}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    """Image/PDF -> extracted medical data (no LLM)."""
    data = await _read_upload(file)
    try:
        result = await run_in_threadpool(pipeline.analyze_upload, data, file.filename)
    except InvalidUpload as error:
        raise HTTPException(422, str(error))
    except Exception as error:
        traceback.print_exc()
        raise HTTPException(502, f"{type(error).__name__}: {error}")
    _save(result)
    return result


@app.post("/explain")
async def explain(file: UploadFile = File(...), lang: str = Form("roman_urdu"), use_llm: bool = Form(True)):
    """Image/PDF -> extracted data + simple explanation (urdu | roman_urdu | english)."""
    if lang not in LANGUAGES:
        raise HTTPException(422, f"lang must be one of {list(LANGUAGES)}")
    data = await _read_upload(file)
    try:
        result = await run_in_threadpool(pipeline.explain_upload, data, file.filename, lang, use_llm)
    except InvalidUpload as error:
        raise HTTPException(422, str(error))
    except Exception as error:
        traceback.print_exc()
        raise HTTPException(502, f"{type(error).__name__}: {error}")
    _save(result)
    return result
