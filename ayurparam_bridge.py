import json
import re
import time
import requests

OLLAMA_BASE = "http://localhost:11434"
DEFAULT_MODEL = "hf.co/A-Aryam/AyurParam-GGUF:Q4_K_M"


def check_ollama_status():
    """Checks if Ollama is running locally and detects the installed AyurParam tag."""
    try:
        resp = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=3)
        if resp.status_code != 200:
            return False, DEFAULT_MODEL, "Ollama responded unexpectedly."
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        for m in models:
            if "ayurparam" in m.lower():
                return True, m, f"Connected to local AyurParam ({m})"
        if models:
            return (
                False,
                DEFAULT_MODEL,
                f"Ollama is running, but AyurParam was not found. Installed: {', '.join(models)}",
            )
        return False, DEFAULT_MODEL, "Ollama is running, but no models are installed."
    except Exception:
        return False, DEFAULT_MODEL, "Ollama is not running. Start Ollama from the Start Menu."


def warmup_ollama():
    """Pre-loads AyurParam into RAM for 30 minutes so stage demos start instantly."""
    is_online, model_name, status_msg = check_ollama_status()
    if not is_online:
        return False, status_msg
    try:
        payload = {
            "model": model_name,
            "prompt": "Namaste",
            "stream": False,
            "keep_alive": "30m",
            "options": {"num_ctx": 2048, "num_predict": 4},
        }
        resp = requests.post(f"{OLLAMA_BASE}/api/generate", json=payload, timeout=90)
        resp.raise_for_status()
        return True, f"AyurParam loaded & locked in RAM for 30 min ({model_name})"
    except Exception as exc:
        return False, f"Warm-up failed: {exc}"


def verify_citations(text: str, allowed_ids: list) -> dict:
    """
    Layer 4 Post-Generation Citation Lock:
    Extracts every classical shloka bracket reference and blocks any hallucinated IDs.
    """
    allowed_set = set(allowed_ids)
    pattern = re.compile(r"\[([A-Za-z\.]{2,12}\s?\d+[/\:\.]\d+(?:-\d+)?)\]")

    verified = []
    blocked = []

    def _replace(match):
        cid = match.group(1).strip()
        if cid in allowed_set:
            if cid not in verified:
                verified.append(cid)
            return f"[{cid}]"
        else:
            if cid not in blocked:
                blocked.append(cid)
            return "[Unverified Citation Blocked]"

    cleaned_text = pattern.sub(_replace, text)
    total_found = len(verified) + len(blocked)
    faithfulness = 100.0 if total_found == 0 else round((len(verified) / total_found) * 100.0, 1)

    return {
        "cleaned_text": cleaned_text,
        "verified_citations": verified,
        "blocked_citations": blocked,
        "faithfulness_pct": faithfulness,
    }


def _build_token_budgeted_prompt(patient_info: dict, eval_result: dict, shlokas: list, language: str) -> str:
    """
    Compact token-budgeted prompt (~550-750 tokens) optimized for fast CPU prefill
    and strict compliance with AyurParam's 2,048-token ceiling.
    """
    p = eval_result["prakriti"]
    vd = eval_result["vikriti_delta"]
    vayas = eval_result["vayas_prior"]
    confs = patient_info.get("confounders_text", "None")
    goal = patient_info.get("goal", "").strip() or "Preventive Dinacharya & wellness"

    shloka_lines = []
    allowed_ids = []
    for s in shlokas:
        allowed_ids.append(s["shloka_id"])
        summary = s["summary_hi"] if language == "hi" else s["summary_en"]
        shloka_lines.append(f"- [{s['shloka_id']}]: {summary}")
    shloka_block = "\n".join(shloka_lines)
    allowed_str = ", ".join(f"[{sid}]" for sid in allowed_ids)

    if language == "hi":
        return f"""आप AYUDOC-Param (जीवक आयुर्वेद सहायक) हैं। नीचे दिए गए सत्यापित डेटा के आधार पर संक्षिप्त, स्पष्ट और सुरक्षित हिंदी रिपोर्ट लिखें (प्रत्येक बिंदु 1-2 वाक्य)।

नियम: केवल इन्हीं संदर्भों का उपयोग करें: {allowed_str}। कोई नया श्लोक न बनाएं। आधुनिक दवा बंद न कराएं।

डेटा:
- आयु/लिंग: {patient_info['age']} वर्ष / {patient_info['sex']} | उद्देश्य: {goal}
- सक्रिय कन्फाउंडर: {confs}
- निर्धारित शास्त्रीय प्रकृति: {eval_result['classical_prakriti_hi']} (वात {p['V']}%, पित्त {p['P']}%, कफ {p['K']}% | श्रेणी: {eval_result['classification_hi']})
- विकृति अंतर: वात {vd['V']:+}%, पित्त {vd['P']:+}%, कफ {vd['K']:+}%
- आयु अवस्था: {vayas['stage_hi']}

सत्यापित संदर्भ:
{shloka_block}

केवल इन 5 संक्षिप्त खंडों में लिखें:
1. प्रकृति एवं विकृति सारांश (प्रकृति का नाम ठीक '{eval_result['classical_prakriti_hi']}' के रूप में लिखें, सत्यापित संदर्भ सहित)
2. आधुनिक शरीर-विज्ञान (Modern Physiology) संबंध
3. मुख्य पथ्य-अपथ्य एवं दिनचर्या
4. सुरक्षित योग एवं प्राणायाम (सावधानियों सहित)
5. वैद्य परामर्श एवं सुरक्षा नोट"""

    return f"""You are AYUDOC-Param (Jivaka Clinical Assistant). Write a concise, trustworthy clinical summary (1-2 sharp bullets per section) strictly grounded in the verified data below.

RULES: Cite ONLY from {allowed_str}. Never invent shloka IDs or advise stopping modern medications.

PATIENT STATE:
- Age/Sex: {patient_info['age']}y / {patient_info['sex']} | Goal: {goal}
- Active Confounders: {confs}
- Classical Natal Prakriti (40/40/20): {eval_result['classical_prakriti_en']} ({eval_result['classical_prakriti_hi']}) | Vata {p['V']}%, Pitta {p['P']}%, Kapha {p['K']}%
- Vikriti Shift: Vata {vd['V']:+}%, Pitta {vd['P']:+}%, Kapha {vd['K']:+}%
- Vayas Stage: {vayas['stage_en']}

VERIFIED SOURCES:
{shloka_block}

Write exactly 5 concise sections:
1. Prakriti & Vikriti Summary (state exact designation '{eval_result['classical_prakriti_en']}' and include verified bracketed citations)
2. Modern Physiological Correlate
3. Core Pathya-Apathya & Dinacharya
4. Safe Prakriti-Specific Yoga & Pranayama (note any confounder precautions)
5. Clinical Safety & Vaidya Follow-Up"""


def _deterministic_fallback_report(patient_info: dict, eval_result: dict, shlokas: list, language: str) -> str:
    p = eval_result["prakriti"]
    primary = eval_result["primary_dosha"]
    citations = " ".join(f"[{s['shloka_id']}]" for s in shlokas[:3])

    diet_map = {
        "V": "Warm, freshly cooked, unctuous (Snigdha) meals with ghee, sesame oil, cooked root vegetables, soups, and Madhura-Amla-Lavana tastes; avoid raw salads, iced drinks, and skipped meals.",
        "P": "Cooling, mildly spiced, sweet-bitter-astringent meals (Amla, coriander, cucumber, ghee, sweet fruits, coconut water); avoid excessive chili, sour fermented foods, alcohol, and delayed lunches.",
        "K": "Light, warm, dry, freshly spiced meals (ginger, black pepper, barley, moong dal, leafy greens, old honey in warm—not boiling—water); avoid heavy dairy, fried sweets, and daytime naps.",
    }
    yoga_map = {
        "V": "Slow, grounding Hatha poses (Balasana, Marjaryasana, Tadasana), gentle Nadi Shodhana Pranayama, and 10 min Shavasana. Avoid fast, erratic vinyasa or over-exertion.",
        "P": "Cooling restorative poses (Chandranamaskar, Ardha Matsyendrasana, Shitali/Sheetkari Pranayama). Avoid heated yoga rooms and midday sun exertion.",
        "K": "Energizing daily movement (Surya Namaskar, brisk walking, Bhastrika/Kapalabhati ONLY if no hypertension, pregnancy, or cardiac condition).",
    }

    if language == "hi":
        return (
            f"*(ऑफ़लाइन सुरक्षित मोड — Ollama चालू न होने पर सत्यापित शास्त्रीय सारांश)*\n\n"
            f"**1. प्रकृति निष्कर्ष:** {eval_result['classical_prakriti_hi']} ({eval_result['classification_hi']}) "
            f"(वात {p['V']}%, पित्त {p['P']}%, कफ {p['K']}%) {citations}\n\n"
            f"**2. आयु संदर्भ:** {eval_result['vayas_prior']['stage_hi']}\n\n"
            f"**3. पथ्य-अपथ्य एवं योग:** स्थानीय AyurParam (Ollama) चालू करके पूर्ण हिंदी व्याख्या प्राप्त करें। "
            f"सक्रिय कन्फाउंडर ({patient_info.get('confounders_text', 'कोई नहीं')}) में पंजीकृत वैद्य व चिकित्सक से परामर्श लें।"
        )

    return (
        f"*(Offline Deterministic Fallback — Start Ollama for live AyurParam 2.9B synthesis)*\n\n"
        f"**1. Constitutional Summary:** {eval_result['classical_prakriti_en']} ({eval_result['classical_prakriti_hi']}) "
        f"(Vata {p['V']}%, Pitta {p['P']}%, Kapha {p['K']}%) {citations}\n\n"
        f"**2. Chronobiological Context:** {eval_result['vayas_prior']['stage_en']}\n\n"
        f"**3. Core Pathya-Apathya:** {diet_map[primary]}\n\n"
        f"**4. Safe Yoga Protocol:** {yoga_map[primary]}\n\n"
        f"**5. Clinical Safety:** Active confounders ({patient_info.get('confounders_text', 'None')}) must be reviewed by a registered Vaidya alongside modern medical care."
    )


def generate_ayurparam_report(
    patient_info: dict,
    eval_result: dict,
    shlokas: list,
    language: str = "en",
    on_token=None,
) -> dict:
    """
    Runs AyurParam 2.9B with live streaming (when on_token callback is provided),
    30-minute RAM keep-alive, concise 320-token ceiling, and post-generation Citation Lock.
    """
    prompt = _build_token_budgeted_prompt(patient_info, eval_result, shlokas, language)
    est_tokens = max(1, int(len(prompt.split()) * 1.35))
    allowed_ids = [s["shloka_id"] for s in shlokas]

    is_online, model_name, status_msg = check_ollama_status()
    if not is_online:
        fallback = _deterministic_fallback_report(patient_info, eval_result, shlokas, language)
        ver = verify_citations(fallback, allowed_ids)
        return {
            "report_text": ver["cleaned_text"],
            "used_llm": False,
            "model_name": model_name,
            "latency_sec": 0.0,
            "ttft_sec": 0.0,
            "est_input_tokens": est_tokens,
            "verified_citations": ver["verified_citations"],
            "blocked_citations": ver["blocked_citations"],
            "faithfulness_pct": ver["faithfulness_pct"],
            "error_msg": status_msg,
        }

    use_stream = on_token is not None
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": use_stream,
        "keep_alive": "30m",
        "options": {
            "num_ctx": 2048,
            "num_predict": 320,
            "temperature": 0.2,
            "top_p": 0.9,
            "repeat_penalty": 1.15,
        },
    }

    t0 = time.time()
    ttft = None
    chunks = []

    try:
        if use_stream:
            with requests.post(
                f"{OLLAMA_BASE}/api/generate", json=payload, stream=True, timeout=180
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    data = json.loads(line)
                    piece = data.get("response", "")
                    if piece:
                        if ttft is None:
                            ttft = round(time.time() - t0, 2)
                        chunks.append(piece)
                        on_token("".join(chunks) + " ▌")
                    if data.get("done"):
                        break
            raw_output = "".join(chunks).strip()
        else:
            resp = requests.post(f"{OLLAMA_BASE}/api/generate", json=payload, timeout=180)
            resp.raise_for_status()
            raw_output = resp.json().get("response", "").strip()
            ttft = round(time.time() - t0, 2)

        latency = round(time.time() - t0, 2)
        if not raw_output:
            raise ValueError("Empty response returned by AyurParam.")

        ver = verify_citations(raw_output, allowed_ids)
        return {
            "report_text": ver["cleaned_text"],
            "used_llm": True,
            "model_name": model_name,
            "latency_sec": latency,
            "ttft_sec": ttft if ttft is not None else latency,
            "est_input_tokens": est_tokens,
            "verified_citations": ver["verified_citations"],
            "blocked_citations": ver["blocked_citations"],
            "faithfulness_pct": ver["faithfulness_pct"],
            "error_msg": "",
        }
    except Exception as exc:
        fallback = _deterministic_fallback_report(patient_info, eval_result, shlokas, language)
        ver = verify_citations(fallback, allowed_ids)
        return {
            "report_text": ver["cleaned_text"],
            "used_llm": False,
            "model_name": model_name,
            "latency_sec": round(time.time() - t0, 2),
            "ttft_sec": 0.0,
            "est_input_tokens": est_tokens,
            "verified_citations": ver["verified_citations"],
            "blocked_citations": ver["blocked_citations"],
            "faithfulness_pct": ver["faithfulness_pct"],
            "error_msg": f"AyurParam connection error: {exc}",
        }
