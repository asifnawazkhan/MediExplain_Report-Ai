import json

import httpx
from fastapi.testclient import TestClient

from app import explain, models
from app.main import app
from tests.helpers import BLOOD_REPORT, CULTURE, FakeOCR, render, to_png
from tests.test_pipeline import run

client = TestClient(app)


def setup_module():
    models.set_models(ocr=FakeOCR(BLOOD_REPORT), ner=None)


def post(path, items, **data):
    models.set_models(ocr=FakeOCR(items), ner=None)
    return client.post(path, files={"file": ("report.png", to_png(render(items)), "image/png")}, data=data)


def test_template_explanations_all_languages(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "none")
    info = run(BLOOD_REPORT)
    for lang in ("urdu", "roman_urdu", "english"):
        out = explain.explain_report(info, lang=lang)
        by = {t["name"]: t for t in out["tests"]}
        assert by["Hemoglobin"]["status"] == "normal" and by["Platelet Count"]["status"] == "low"
        assert by["Bilirubin"]["status"] == "high" and by["Lymphocytes"]["status"] == "unclear"
        assert out["disclaimer"] and out["summary_source"] == "template"
        assert all(t["explanation_source"] == "template" for t in out["tests"])


def llm_transport(answer, seen):
    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"content": [{"type": "text", "text": json.dumps(answer)}]})
    return httpx.MockTransport(handler)


def test_llm_never_sees_personal_data_and_unclear_tests(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic"); monkeypatch.setenv("LLM_API_KEY", "test-key")
    info = run(BLOOD_REPORT)
    seen = []
    answer = {"summary": "Most results are fine, two need a doctor.",
              "tests": [{"id": 0, "explanation": "Hemoglobin 12.7 is in range."},
                        {"id": 4, "explanation": "Lymphocytes look fine."}],      # id 4 is unclear: must be ignored
              "questions_for_doctor": ["Should I repeat the platelet test?"]}
    out = explain.explain_report(info, lang="english", transport=llm_transport(answer, seen))
    sent = json.dumps(seen[0])
    for private in ("Ranjana", "Bhalande", "Abhijit", "54 Years", "Female", "28/11/2025"):
        assert private not in sent
    tests = {t["name"]: t for t in out["tests"]}
    assert tests["Hemoglobin"]["explanation_source"] == "llm"
    assert tests["Lymphocytes"]["explanation_source"] == "template" and tests["Lymphocytes"]["status"] == "unclear"
    assert out["summary_source"] == "llm" and out["questions_for_doctor"] == ["Should I repeat the platelet test?"]


def test_llm_invented_number_is_rejected(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic"); monkeypatch.setenv("LLM_API_KEY", "k")
    info = run(BLOOD_REPORT)
    answer = {"summary": "Your hemoglobin is 9.1, very low.", "tests": [{"id": 0, "explanation": "It is 99."}],
              "questions_for_doctor": []}
    out = explain.explain_report(info, lang="english", transport=llm_transport(answer, []))
    assert out["summary_source"] == "template" and out["tests"][0]["explanation_source"] == "template"
    assert any("rejected" in w for w in out["warnings"])


def test_llm_failure_falls_back(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic"); monkeypatch.setenv("LLM_API_KEY", "k")
    info = run(BLOOD_REPORT)
    broken = httpx.MockTransport(lambda r: httpx.Response(500, text="boom"))
    out = explain.explain_report(info, lang="urdu", transport=broken)
    assert out["tests"][0]["explanation_source"] == "template" and out["warnings"]


def test_openai_compatible_and_gemini_parsing(monkeypatch):
    info = run(BLOOD_REPORT)
    good = {"summary": "ok", "tests": [], "questions_for_doctor": []}
    for provider, body in (("openai", {"choices": [{"message": {"content": json.dumps(good)}}]}),
                           ("gemini", {"candidates": [{"content": {"parts": [{"text": json.dumps(good)}]}}]})):
        monkeypatch.setenv("LLM_PROVIDER", provider); monkeypatch.setenv("LLM_API_KEY", "k")
        monkeypatch.setenv("LLM_MODEL", "some-model")
        out = explain.explain_report(info, lang="english", transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body)))
        assert out["summary"] == "ok" and not out["warnings"]


def test_api_endpoints(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "none")
    assert client.get("/health").json()["status"] == "ok"
    r = post("/analyze", BLOOD_REPORT)
    assert r.status_code == 200 and len(r.json()["lab_results"]) == 5
    r = post("/explain", CULTURE, lang="urdu")
    body = r.json()
    assert r.status_code == 200 and body["explanation"]["language"] == "urdu"
    assert {t["status"] for t in body["explanation"]["tests"]} >= {"Sensitive", "unclear"}   # Erythromycin "28" may be ">=8": held back for review
    assert post("/explain", BLOOD_REPORT, lang="klingon").status_code == 422
    bad = client.post("/analyze", files={"file": ("x.txt", b"hi", "text/plain")})
    assert bad.status_code == 422
    corrupt = client.post("/analyze", files={"file": ("x.png", b"garbage", "image/png")})
    assert corrupt.status_code == 422
