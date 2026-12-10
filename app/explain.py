"""LLM phase: turn the extracted JSON into a simple explanation (Urdu / Roman Urdu / English).

Safety design (medical content):
  * personal details (name, id, doctor, age, gender) are NEVER sent to the LLM;
  * the LLM only writes free text. Test names, values, ranges and statuses come from the data;
  * tests marked "unclear" are never explained by the LLM (fixed warning text instead);
  * medicines are listed from the prescription text, never explained by the LLM;
  * every number in the LLM text must exist in the data, otherwise the LLM text is thrown away
    and the rule-based (template) explanation is used instead;
  * the disclaimer is added by code, not by the LLM.
"""
import json
import re

import httpx

from . import config

LANGUAGES = {"urdu": "Urdu (Urdu script)", "roman_urdu": "Roman Urdu (Urdu written in English letters)",
             "english": "simple English"}

TEXT = {
    "english": {
        "normal": "is within the normal range", "high": "is higher than the normal range",
        "low": "is lower than the normal range",
        "unclear": "This value could not be read clearly from the report. Please check the original report.",
        "no_compare": "No normal range was found on the report to compare with.",
        "Sensitive": "This antibiotic works against the germ found (Sensitive).",
        "Resistant": "This antibiotic does not work against the germ found (Resistant).",
        "Intermediate": "This antibiotic works only partly against the germ found (Intermediate).",
        "disclaimer": "This explanation is general information only. It is not a diagnosis or treatment advice. "
                      "Please talk to your doctor.",
        "summary_ok": "All the tests that could be read are within their normal ranges.",
        "summary_out": "{n} test(s) are outside the normal range. Please show this report to your doctor.",
        "summary_unclear": "{n} test(s) could not be read clearly. Please check them on the original report.",
        "summary_none": "No lab tests could be read from this report.",
        "summary_read": "{n} test(s) were read. See each test below.",
        "summary_resistant": "{n} antibiotic(s) do not work against the germ found.",
        "rx": "Medicine: {medicine}, dose: {dosage}, how often: {frequency}, for: {duration}. "
              "This was read from the prescription. Confirm with your doctor or pharmacist before taking it.",
        "not_found": "not found", "questions": [
            "What do the tests outside the normal range mean for me?", "Do I need any follow-up tests?"],
    },
    "roman_urdu": {
        "normal": "normal range ke andar hai", "high": "normal range se zyada hai",
        "low": "normal range se kam hai",
        "unclear": "Yeh value report se wazeh taur par nahi parhi ja saki. Baraye meherbani asal report dekhein.",
        "no_compare": "Muqabla karne ke liye normal range report mein nahi mili.",
        "Sensitive": "Yeh antibiotic is jaraseem par asar karti hai (Sensitive).",
        "Resistant": "Yeh antibiotic is jaraseem par asar nahi karti (Resistant).",
        "Intermediate": "Yeh antibiotic is jaraseem par sirf juzvi asar rakhti hai (Intermediate).",
        "disclaimer": "Yeh wazahat sirf aam maloomat ke liye hai, tashkhees ya ilaj ka mashwara nahi. "
                      "Baraye meherbani apne doctor se rujoo karein.",
        "summary_ok": "Report mein jo tests parhe gaye woh sab normal range ke andar hain.",
        "summary_out": "{n} test normal range se bahar hain. Baraye meherbani report doctor ko dikhayein.",
        "summary_unclear": "{n} test ki value wazeh nahi thi. Unhein asal report se check karein.",
        "summary_none": "Is report se koi lab test nahi parha ja saka.",
        "summary_read": "{n} test parhe gaye. Har test neeche dekhein.",
        "summary_resistant": "{n} antibiotic paaye gaye jaraseem par asar nahi karti.",
        "rx": "Dawa: {medicine}, miqdar: {dosage}, istemal: {frequency}, muddat: {duration}. "
              "Yeh parchi se parha gaya hai. Dawa lene se pehle doctor ya pharmacist se tasdeeq karein.",
        "not_found": "nahi mila", "questions": [
            "Jo tests normal range se bahar hain unka mere liye kya matlab hai?",
            "Kya mujhe mazeed tests ya follow-up ki zaroorat hai?"],
    },
    "urdu": {
        "normal": "نارمل حد کے اندر ہے", "high": "نارمل حد سے زیادہ ہے", "low": "نارمل حد سے کم ہے",
        "unclear": "یہ قدر رپورٹ سے واضح طور پر نہیں پڑھی جا سکی۔ براہِ کرم اصل رپورٹ دیکھیں۔",
        "no_compare": "موازنے کے لیے نارمل رینج رپورٹ میں نہیں ملی۔",
        "Sensitive": "یہ اینٹی بائیوٹک ملنے والے جراثیم پر اثر کرتی ہے (Sensitive)۔",
        "Resistant": "یہ اینٹی بائیوٹک ملنے والے جراثیم پر اثر نہیں کرتی (Resistant)۔",
        "Intermediate": "یہ اینٹی بائیوٹک ملنے والے جراثیم پر صرف جزوی اثر رکھتی ہے (Intermediate)۔",
        "disclaimer": "یہ وضاحت صرف عام معلومات کے لیے ہے، تشخیص یا علاج کا مشورہ نہیں۔ "
                      "براہِ کرم اپنے ڈاکٹر سے رجوع کریں۔",
        "summary_ok": "رپورٹ میں جو ٹیسٹ پڑھے گئے وہ سب نارمل حد کے اندر ہیں۔",
        "summary_out": "{n} ٹیسٹ نارمل حد سے باہر ہیں۔ براہِ کرم رپورٹ اپنے ڈاکٹر کو دکھائیں۔",
        "summary_unclear": "{n} ٹیسٹ کی قدر واضح نہیں تھی۔ انہیں اصل رپورٹ سے چیک کریں۔",
        "summary_none": "اس رپورٹ سے کوئی لیب ٹیسٹ نہیں پڑھا جا سکا۔",
        "summary_read": "{n} ٹیسٹ پڑھے گئے۔ ہر ٹیسٹ نیچے دیکھیں۔",
        "summary_resistant": "{n} اینٹی بائیوٹک ملنے والے جراثیم پر اثر نہیں کرتیں۔",
        "rx": "دوا: {medicine}، مقدار: {dosage}، استعمال: {frequency}، مدت: {duration}۔ "
              "یہ پرچی سے پڑھا گیا ہے۔ دوا لینے سے پہلے ڈاکٹر یا فارماسسٹ سے تصدیق کریں۔",
        "not_found": "نہیں ملا", "questions": [
            "جو ٹیسٹ نارمل حد سے باہر ہیں ان کا میرے لیے کیا مطلب ہے؟",
            "کیا مجھے مزید ٹیسٹ یا فالو اپ کی ضرورت ہے؟"],
    },
}
FLAG_WORD = {"N": "normal", "H": "high", "L": "low"}


# ---------- what the LLM is allowed to see ----------
def _result_text(test):
    if not test["result"]:
        return None
    raw = test["result"]["raw"]
    return raw if not test["unit"] or test["unit"].lower() in raw.lower() else f"{raw} {test['unit']}"


def test_state(test):
    if test["status"] != "passed" or not test["result"]:
        return "unclear"
    if test["interpretation"]:
        return test["interpretation"]
    return FLAG_WORD.get(test["flag"], "no_compare")


def build_llm_input(info):
    """Only test data. No patient name/id/age/gender/doctor, no source text, no file names."""
    tests = []
    for i, t in enumerate(info["lab_results"]):
        tests.append({"id": i, "test": t["standard_name"] or t["test_name"], "result": _result_text(t),
                      "reference_range": t["reference_range"]["raw"] if t["reference_range"] else None,
                      "status": test_state(t), "unclear": test_state(t) == "unclear"})
    return {"tests": tests}


SYSTEM_PROMPT = """You explain medical lab results to a patient in simple language.
Rules:
1. Use ONLY the JSON you are given. Never invent tests, numbers, causes or diseases.
2. Do not diagnose. Do not suggest treatment. Never tell the patient to start, stop or change a medicine.
3. "high"/"low" only means outside the printed reference range. Say it is something to discuss with a doctor;
   do not say it is dangerous or harmless.
4. Skip every test with "unclear": true.
5. For antibiotic statuses: Sensitive = the antibiotic works on the germ, Resistant = it does not,
   Intermediate = partly.
6. Write in {language}. Use short, easy sentences that a 12 year old can follow. Do not repeat numbers other than
   the ones in the JSON.
7. Answer with JSON only, in exactly this shape:
{{"summary": "2-3 sentence overview", "tests": [{{"id": 0, "explanation": "1-2 sentences"}}],
  "questions_for_doctor": ["question 1", "question 2"]}}"""


# ---------- calling the LLM (Anthropic, OpenAI-compatible, Gemini) ----------
class LLMError(RuntimeError):
    pass


def call_llm(system, user, settings, transport=None) -> str:
    provider, model, key = settings["provider"], settings["model"], settings["api_key"]
    if not model:
        raise LLMError("LLM_MODEL is not set")
    if not key and not settings["base_url"]:
        raise LLMError("LLM_API_KEY is not set")
    with httpx.Client(timeout=settings["timeout"], transport=transport) as client:
        if provider == "anthropic":
            r = client.post("https://api.anthropic.com/v1/messages",
                            headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                            json={"model": model, "max_tokens": 2000, "system": system,
                                  "messages": [{"role": "user", "content": user}]})
            r.raise_for_status()
            return "".join(b.get("text", "") for b in r.json()["content"] if b.get("type") == "text")
        if provider == "openai":
            base = (settings["base_url"] or "https://api.openai.com/v1").rstrip("/")
            headers = {"Authorization": f"Bearer {key}"} if key else {}
            r = client.post(f"{base}/chat/completions", headers=headers,
                            json={"model": model, "response_format": {"type": "json_object"},
                                  "messages": [{"role": "system", "content": system},
                                               {"role": "user", "content": user}]})
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        if provider == "gemini":
            r = client.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                            headers={"x-goog-api-key": key},
                            json={"systemInstruction": {"parts": [{"text": system}]},
                                  "contents": [{"role": "user", "parts": [{"text": user}]}],
                                  "generationConfig": {"responseMimeType": "application/json"}})
            r.raise_for_status()
            return "".join(p.get("text", "") for p in r.json()["candidates"][0]["content"]["parts"])
    raise LLMError(f"Unknown LLM_PROVIDER: {provider}")


# ---------- checking the LLM answer ----------
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def numbers_in(text):
    return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", str(text).translate(_DIGITS))}


def parse_llm_json(text):
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise LLMError("no JSON in LLM answer")
    return json.loads(match.group(0))


def validate_llm_output(parsed, llm_input):
    """Returns (clean answer, problems). Any number that is not in the data = reject that text."""
    allowed = numbers_in(json.dumps(llm_input, ensure_ascii=False))
    ids = {t["id"] for t in llm_input["tests"] if not t["unclear"]}
    problems, clean = [], {"summary": None, "tests": {}, "questions": []}
    summary = parsed.get("summary")
    if isinstance(summary, str) and numbers_in(summary) <= allowed:
        clean["summary"] = summary.strip()
    else:
        problems.append("summary rejected")
    for item in parsed.get("tests", []):
        text = item.get("explanation") if isinstance(item, dict) else None
        if item.get("id") in ids and isinstance(text, str) and numbers_in(text) <= allowed:
            clean["tests"][item["id"]] = text.strip()
        else:
            problems.append(f"test {item.get('id')} explanation rejected")
    for q in parsed.get("questions_for_doctor", [])[:4]:
        if isinstance(q, str) and numbers_in(q) <= allowed:
            clean["questions"].append(q.strip())
    return clean, problems


# ---------- rule-based explanation (always available) ----------
def template_test_text(test, state, lang):
    t = TEXT[lang]
    if state == "unclear":
        return t["unclear"]
    if state in ("Sensitive", "Resistant", "Intermediate"):
        return t[state]
    name, value = test["standard_name"] or test["test_name"], _result_text(test)
    if state == "no_compare":
        return f"{name}: {value}. {t['no_compare']}"
    ref = test["reference_range"]["raw"] if test["reference_range"] else ""
    return f"{name}: {value} ({ref}) - {t[state]}."


def template_summary(states, lang):
    t = TEXT[lang]
    if not states:
        return t["summary_none"]
    out = sum(s in ("high", "low") for s in states)
    resistant = sum(s == "Resistant" for s in states)
    unclear = sum(s == "unclear" for s in states)
    parts = []
    if out:
        parts.append(t["summary_out"].format(n=out))
    if resistant:
        parts.append(t["summary_resistant"].format(n=resistant))
    if unclear:
        parts.append(t["summary_unclear"].format(n=unclear))
    if not parts:
        parts.append(t["summary_ok"] if all(s == "normal" for s in states)
                     else t["summary_read"].format(n=len(states)))
    return " ".join(parts)


def explain_report(info, lang="roman_urdu", use_llm=True, transport=None) -> dict:
    lang = lang if lang in TEXT else "roman_urdu"
    t = TEXT[lang]
    states = [test_state(x) for x in info["lab_results"]]
    warnings, llm = [], None

    settings = config.llm_settings()
    if use_llm and states and settings["provider"] != "none" and any(s != "unclear" for s in states):
        try:
            llm_input = build_llm_input(info)
            system = SYSTEM_PROMPT.format(language=LANGUAGES[lang])
            raw = call_llm(system, json.dumps(llm_input, ensure_ascii=False), settings, transport)
            llm, problems = validate_llm_output(parse_llm_json(raw), llm_input)
            warnings += problems
        except Exception as error:                      # never show internals or any patient text
            warnings.append(f"LLM not used: {type(error).__name__}")
            llm = None

    tests = []
    for i, (x, state) in enumerate(zip(info["lab_results"], states)):
        generated = llm["tests"].get(i) if llm and state != "unclear" else None
        tests.append({"name": x["standard_name"] or x["test_name"], "result": _result_text(x),
                      "reference_range": x["reference_range"]["raw"] if x["reference_range"] else None,
                      "status": state, "needs_review": x["status"] != "passed",
                      "explanation": generated or template_test_text(x, state, lang),
                      "explanation_source": "llm" if generated else "template"})
    medicines = [{**{k: p.get(k) for k in ("medicine", "dosage", "frequency", "duration")},
                  "text": t["rx"].format(**{k: p.get(k) or t["not_found"]
                                            for k in ("medicine", "dosage", "frequency", "duration")}),
                  "needs_confirmation": True} for p in info["prescriptions"]]
    return {"language": lang,
            "summary": (llm and llm["summary"]) or template_summary(states, lang),
            "summary_source": "llm" if llm and llm["summary"] else "template",
            "tests": tests, "medicines": medicines,
            "questions_for_doctor": (llm and llm["questions"]) or t["questions"],
            "disclaimer": t["disclaimer"], "warnings": warnings}
