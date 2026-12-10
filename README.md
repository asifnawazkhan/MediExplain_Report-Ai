# AI Medical Report Explainer: FastAPI project

Upload a lab report / prescription (JPG, PNG, PDF) and get the extracted data plus a simple
Urdu / Roman Urdu / English explanation.

```
image/PDF -> image_quality -> ocr -> ocr_cleaning -> table -> text_preprocess
          -> entities (NER) -> extract -> explain (LLM or rule-based) -> JSON
```

## Run on your computer
```bash
python -m venv .venv && .venv\Scripts\activate        # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                                  # Linux/Mac: cp
uvicorn app.main:app --reload                           # docs: http://127.0.0.1:8000/docs
```
The first start downloads the OCR and NER models (a few minutes, once).

Endpoints: `GET /health`, `POST /analyze` (file), `POST /explain` (file, `lang`, `use_llm`).

## Use the same code in Google Colab
```python
!unzip -q medical_explainer.zip && %cd medical_explainer
!pip install -q -r requirements.txt
from app import pipeline
result = pipeline.explain_upload(open("/content/Test.jpg", "rb").read(), "Test.jpg", lang="roman_urdu")
```
Colab secrets: set `LLM_PROVIDER`, `LLM_API_KEY` with `os.environ[...] = userdata.get(...)` before the import.
Drive is only for your own test images. The server does not use it.

## Notebook cells -> files
| Notebook cells | File | Main change |
|---|---|---|
| 1-27 upload, checks, PDF | `app/image_io.py` | `files.upload()` -> `UploadFile`; no Drive saving |
| 30-79 quality, decision, preprocessing | `app/image_quality.py` | one function `preprocess_image(image)`, same thresholds |
| 81-97 PaddleOCR | `app/ocr.py`, `app/models.py` | model loaded once at startup |
| 100-172 OCR cleaning | `app/ocr_cleaning.py` | no pandas/matplotlib; removed hard-coded `review_terms` |
| 174-238 table reconstruction | `app/table.py` | header found by header words; patient lines kept separately |
| 241-264 text preprocessing | `app/text_preprocess.py` | recursive text clean only |
| 267-320, 322 NER | `app/models.py`, `app/entities.py` | per-cell NER, dictionary and regex rules |
| 324 information extraction | `app/extract.py` | same 3C logic as functions |
| new | `app/explain.py`, `app/pipeline.py`, `app/main.py` | LLM/rule-based explanation, one pipeline, API |

## Settings (environment variables, see `.env.example`)
`LLM_PROVIDER` (none/anthropic/openai/gemini), `LLM_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL`
(OpenAI-compatible server such as Ollama), `SAVE_RESULTS` (default false), `NER_ENABLED`,
`CORS_ORIGINS`, `MAX_UPLOAD_MB`.

## Tests
`python -m pytest -q tests` uses a rendered sample report and a simulated OCR (no model downloads).

## Privacy
Reports are medical data. Nothing is stored unless `SAVE_RESULTS=true`. Patient name, id, age, gender
and doctor are never sent to the LLM. Use HTTPS when you deploy.
