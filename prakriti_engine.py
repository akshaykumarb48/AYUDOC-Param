import json
import math
from pathlib import Path

BASE_DIR = Path(__file__).parent

CONFOUNDER_LABELS = {
    "acute_fever": {
        "en": "Active fever, acute infection, or acute flare-up",
        "hi": "वर्तमान में बुखार, तीव्र संक्रमण या अचानक रोग का उभार",
    },
    "endocrine_thyroid": {
        "en": "Thyroid disorder, PCOS, or uncontrolled diabetes",
        "hi": "थायराइड रोग, पीसीओएस (PCOS), या अनियंत्रित मधुमेह",
    },
    "medications": {
        "en": "Steroids, beta-blockers, antidepressants, or sedatives",
        "hi": "स्टेरॉयड, बीटा-ब्लॉकर, एंटीडिप्रेसेंट या नींद की दवाएं",
    },
    "pregnancy_postpartum": {
        "en": "Currently pregnant or within 6 months postpartum",
        "hi": "गर्भावस्था या प्रसव के 6 महीने के भीतर की अवस्था",
    },
    "crash_diet_sleep": {
        "en": "Severe crash dieting, night shifts, or extreme sleep loss",
        "hi": "अत्यधिक डाइटिंग, नाइट शिफ्ट या गंभीर नींद की कमी",
    },
}

CHRONICITY_MONTHS = {
    "lifelong": 120.0,  # ~99.3% natal persistence weight
    "years": 36.0,      # ~77.7% natal persistence weight
    "months": 3.0,      # ~11.8% natal persistence weight (mostly Vikriti)
    "weeks": 0.5,       # ~2.1% natal persistence weight (acute Vikriti)
}

LAYER_WEIGHTS = {"S": 0.40, "K": 0.40, "M": 0.20}
DOSHA_NAMES = {
    "V": {"en": "Vata", "hi": "वात"},
    "P": {"en": "Pitta", "hi": "पित्त"},
    "K": {"en": "Kapha", "hi": "कफ"},
}


def load_question_bank():
    path = BASE_DIR / "question_bank.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_samhita_corpus():
    path = BASE_DIR / "samhita_corpus.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_vayas_prior(age: int) -> dict:
    """Classical Ashtanga Hridaya (A.H.Su.1/8) chronobiological age prior."""
    if age < 16:
        return {
            "stage_en": "Bala (Childhood — Natural Kapha Dominance)",
            "stage_hi": "बाल्यावस्था (स्वाभाविक कफ प्रधानता)",
            "V": 15.0,
            "P": 25.0,
            "K": 60.0,
        }
    elif age <= 60:
        return {
            "stage_en": "Madhya (Adulthood — Natural Pitta Dominance)",
            "stage_hi": "मध्यमावस्था (स्वाभाविक पित्त प्रधानता)",
            "V": 20.0,
            "P": 55.0,
            "K": 25.0,
        }
    else:
        return {
            "stage_en": "Vriddha (Elder Age — Natural Vata Dominance)",
            "stage_hi": "वृद्धावस्था (स्वाभाविक वात प्रधानता)",
            "V": 60.0,
            "P": 20.0,
            "K": 20.0,
        }


def persistence_weight(months: float, tau0: float = 24.0) -> float:
    """AYUDOC Chronicity Persistence Filter: 1 - exp(-t / tau0)."""
    return 1.0 - math.exp(-max(months, 0.0) / tau0)


def _normalize_tridosha(raw_dict: dict) -> dict:
    total = sum(raw_dict.values())
    if total <= 1e-9:
        return {"V": 33.3, "P": 33.3, "K": 33.4}
    v = round((raw_dict["V"] / total) * 100.0, 1)
    p = round((raw_dict["P"] / total) * 100.0, 1)
    k = round(100.0 - v - p, 1)
    return {"V": v, "P": p, "K": k}


def evaluate_responses(responses: list, question_bank: list, active_confounders: list, age: int) -> dict:
    """
    Computes 40/40/20 weighted Natal Prakriti (filtered by confounders & chronicity),
    Current State (D_current), and Vikriti Displacement Vector (Delta_D).
    """
    q_map = {q["id"]: q for q in question_bank}
    conf_set = set(active_confounders)

    natal_layer_scores = {d: {"S": [], "K": [], "M": []} for d in ("V", "P", "K")}
    current_layer_scores = {d: {"S": [], "K": [], "M": []} for d in ("V", "P", "K")}
    layer_counts = {"S": 0, "K": 0, "M": 0}
    dosha_counts = {"V": 0, "P": 0, "K": 0}
    audit_rows = []

    for r in responses:
        q = q_map.get(r["id"])
        if not q:
            continue

        dosha = q["dosha"]
        layer = q["layer"]
        score = float(r["score"])
        x_norm = score / 4.0
        chronicity_key = r.get("chronicity", "lifelong")
        months = CHRONICITY_MONTHS.get(chronicity_key, 120.0)
        p_wt = persistence_weight(months)

        overlap = conf_set.intersection(set(q.get("confounders", [])))
        is_confounded = len(overlap) > 0

        current_layer_scores[dosha][layer].append(x_norm)
        dosha_counts[dosha] += 1

        if is_confounded:
            routing = "Vikriti Only (Confounder Shielded)"
        else:
            natal_val = x_norm * p_wt
            natal_layer_scores[dosha][layer].append(natal_val)
            layer_counts[layer] += 1
            if score >= 2 and months <= 6.0:
                routing = f"Mostly Vikriti (Recent: {round(p_wt*100)}% natal weight)"
            else:
                routing = f"Natal Prakriti ({round(p_wt*100)}% persistence)"

        if score >= 2:
            audit_rows.append(
                {
                    "id": q["id"],
                    "dosha": DOSHA_NAMES[dosha]["en"],
                    "trait": q["trait_en"],
                    "score": int(score),
                    "duration": chronicity_key,
                    "routing": routing,
                }
            )

    def aggregate_40_40_20(layer_scores):
        dosha_totals = {}
        for d in ("V", "P", "K"):
            weighted_sum = 0.0
            active_weight = 0.0
            for layer, wt in LAYER_WEIGHTS.items():
                vals = layer_scores[d][layer]
                if vals:
                    weighted_sum += wt * (sum(vals) / len(vals))
                    active_weight += wt
            dosha_totals[d] = (weighted_sum / active_weight) if active_weight > 0 else 0.0
        return _normalize_tridosha(dosha_totals)

    prakriti = aggregate_40_40_20(natal_layer_scores)
    current_state = aggregate_40_40_20(current_layer_scores)
    vikriti_delta = {
        d: round(current_state[d] - prakriti[d], 1) for d in ("V", "P", "K")
    }

    ranked = sorted(prakriti.items(), key=lambda x: x[1], reverse=True)
    primary_dosha, top_val = ranked[0]
    secondary_dosha, second_val = ranked[1]
    tertiary_dosha, third_val = ranked[2]
    top_gap = round(top_val - second_val, 1)

    # Canonical Ayurvedic Prakriti nomenclature:
    # "[Primary] प्रधान [Secondary] मध्यम [Tertiary] प्रकृति"
    classical_prakriti_hi = (
        f"{DOSHA_NAMES[primary_dosha]['hi']} प्रधान "
        f"{DOSHA_NAMES[secondary_dosha]['hi']} मध्यम "
        f"{DOSHA_NAMES[tertiary_dosha]['hi']} प्रकृति"
    )
    classical_prakriti_en = (
        f"{DOSHA_NAMES[primary_dosha]['en']} Pradhana "
        f"{DOSHA_NAMES[secondary_dosha]['en']} Madhyama "
        f"{DOSHA_NAMES[tertiary_dosha]['en']} Prakriti"
    )

    if (top_val - third_val) <= 10.0:
        classification_en = f"Samadoshaja ({classical_prakriti_en})"
        classification_hi = f"समदोषज ({classical_prakriti_hi})"
    elif top_gap >= 15.0 and top_val >= 45.0:
        classification_en = f"Ekadoshaja — {classical_prakriti_en}"
        classification_hi = f"एकदोषज — {classical_prakriti_hi}"
    else:
        classification_en = f"Dwandwaja — {classical_prakriti_en}"
        classification_hi = f"द्वन्द्वज — {classical_prakriti_hi}"

    max_drift_d, max_drift_val = max(vikriti_delta.items(), key=lambda x: x[1])
    vikriti_dominant = max_drift_d if max_drift_val >= 4.0 else "Balanced"

    return {
        "prakriti": prakriti,
        "current_state": current_state,
        "vikriti_delta": vikriti_delta,
        "vayas_prior": get_vayas_prior(age),
        "classification_en": classification_en,
        "classification_hi": classification_hi,
        "classical_prakriti_en": classical_prakriti_en,
        "classical_prakriti_hi": classical_prakriti_hi,
        "primary_dosha": primary_dosha,
        "secondary_dosha": secondary_dosha,
        "tertiary_dosha": tertiary_dosha,
        "top_gap": top_gap,
        "vikriti_dominant": vikriti_dominant,
        "audit_rows": audit_rows,
        "layer_counts": layer_counts,
        "dosha_counts": dosha_counts,
    }


def select_next_question(
    responses: list,
    question_bank: list,
    active_confounders: list,
    age: int,
    max_questions: int = 20,
):
    """
    Dynamic Adaptive Question Engine:
    1. Bypasses confounded questions automatically.
    2. Covers anchor traits across V/P/K and S/K/M layers first.
    3. Dynamically pulls high-contrast tie-breaker items when top 2 Doshas are close.
    4. Stops early once statistical separation is clear.
    """
    asked_ids = {r["id"] for r in responses}
    conf_set = set(active_confounders)

    remaining_all = [q for q in question_bank if q["id"] not in asked_ids]
    unconfounded = [
        q for q in remaining_all if not conf_set.intersection(set(q.get("confounders", [])))
    ]
    bypassed_count = len(remaining_all) - len(unconfounded)

    if len(responses) >= max_questions or not unconfounded:
        return None, "Assessment complete.", "परीक्षण पूर्ण हुआ।", bypassed_count

    eval_now = evaluate_responses(responses, question_bank, active_confounders, age)
    answered_domains = {q["domain"] for q in question_bank if q["id"] in asked_ids}

    if (
        len(responses) >= 14
        and eval_now["top_gap"] >= 14.0
        and all(eval_now["layer_counts"][ly] >= 2 for ly in ("S", "K", "M"))
        and all(eval_now["dosha_counts"][d] >= 3 for d in ("V", "P", "K"))
    ):
        return (
            None,
            f"Clear Dosha separation reached ({eval_now['top_gap']}% lead). Stopping early to prevent fatigue.",
            f"स्पष्ट दोष अंतर ({eval_now['top_gap']}%) प्राप्त हो गया। थकान से बचाने हेतु परीक्षण स्वतः पूर्ण।",
            bypassed_count,
        )

    if len(responses) < 9:
        least_dosha = min(("V", "P", "K"), key=lambda d: eval_now["dosha_counts"][d])
        anchor_candidates = [
            q for q in unconfounded if q["dosha"] == least_dosha and q.get("is_anchor")
        ]
        if anchor_candidates:
            picked = anchor_candidates[0]
            return (
                picked,
                f"Baseline Anchor ({picked['domain']}): Building balanced 40/40/20 foundation for {DOSHA_NAMES[least_dosha]['en']}.",
                f"आधारभूत प्रश्न ({picked['domain']}): {DOSHA_NAMES[least_dosha]['hi']} के संतुलित 40/40/20 मूल्यांकन हेतु।",
                bypassed_count,
            )

        sub_candidates = [q for q in unconfounded if q["dosha"] == least_dosha]
        if sub_candidates:
            sub_candidates.sort(key=lambda x: (x["domain"] in answered_domains, x["id"]))
            picked = sub_candidates[0]
            return (
                picked,
                f"Confounder Shield Active: Replaced confounded anchor with stable {DOSHA_NAMES[least_dosha]['en']} trait ({picked['domain']}).",
                f"कन्फाउंडर सुरक्षा सक्रिय: प्रभावित प्रश्न छोड़कर सुरक्षित {DOSHA_NAMES[least_dosha]['hi']} लक्षण ({picked['domain']}) चुना गया।",
                bypassed_count,
            )

    d1 = eval_now["primary_dosha"]
    d2 = eval_now["secondary_dosha"]
    if eval_now["top_gap"] < 15.0:
        tie_candidates = [
            q
            for q in unconfounded
            if (q["dosha"] == d1 and d2 in q.get("contrast_with", []))
            or (q["dosha"] == d2 and d1 in q.get("contrast_with", []))
        ]
        if tie_candidates:
            tie_candidates.sort(
                key=lambda x: (
                    eval_now["dosha_counts"][x["dosha"]],
                    x["domain"] in answered_domains,
                    eval_now["layer_counts"][x["layer"]],
                )
            )
            picked = tie_candidates[0]
            return (
                picked,
                (
                    f"Dynamic Tie-Breaker: {DOSHA_NAMES[d1]['en']} ({eval_now['prakriti'][d1]}%) and "
                    f"{DOSHA_NAMES[d2]['en']} ({eval_now['prakriti'][d2]}%) are close — asking a high-contrast discriminator."
                ),
                (
                    f"डायनामिक टाई-ब्रेकर: {DOSHA_NAMES[d1]['hi']} ({eval_now['prakriti'][d1]}%) और "
                    f"{DOSHA_NAMES[d2]['hi']} ({eval_now['prakriti'][d2]}%) बहुत करीब हैं — अंतर स्पष्ट करने हेतु विशेष प्रश्न।"
                ),
                bypassed_count,
            )

    least_layer = min(("S", "K", "M"), key=lambda ly: eval_now["layer_counts"][ly])
    layer_candidates = [q for q in unconfounded if q["layer"] == least_layer]
    pool = layer_candidates if layer_candidates else unconfounded
    pool.sort(
        key=lambda x: (
            eval_now["dosha_counts"][x["dosha"]],
            x["domain"] in answered_domains,
        )
    )
    picked = pool[0]
    layer_label = {"S": "Sharirika (Structural)", "K": "Karyatmika (Physiological)", "M": "Manasika (Mental)"}[
        picked["layer"]
    ]
    return (
        picked,
        f"Biological Parity Check: Strengthening {layer_label} accuracy in {picked['domain']}.",
        f"जैविक संतुलन जाँच: {picked['domain']} क्षेत्र में सटीकता बढ़ाने हेतु।",
        bypassed_count,
    )


def retrieve_verified_shlokas(eval_result: dict, corpus: list, active_confounders: list) -> list:
    """
    Deterministic classical text retriever ensuring 100% authentic Samhita citations
    within AyurParam's 2,048-token budget.
    """
    by_id = {c["shloka_id"]: c for c in corpus}
    primary = eval_result["primary_dosha"]
    secondary = eval_result["secondary_dosha"]

    primary_trait_map = {"V": "Ch.Vi.8/98", "P": "Ch.Vi.8/97", "K": "Ch.Vi.8/96"}
    primary_chikitsa_map = {"V": "Ch.Su.20/13", "P": "Ch.Su.20/16", "K": "Ch.Su.20/19"}
    secondary_map = {"V": "A.H.Sha.3/84", "P": "A.H.Sha.3/90", "K": "A.H.Sha.3/96"}

    selected_ids = [
        primary_trait_map[primary],
        primary_chikitsa_map[primary],
        "A.H.Su.1/8",
    ]

    if active_confounders or eval_result["vikriti_dominant"] != "Balanced":
        selected_ids.append("Ch.Vi.8/101")
    else:
        selected_ids.append(secondary_map[secondary])

    selected_ids.append("Su.Su.15/41")

    result = []
    seen = set()
    for sid in selected_ids:
        if sid in by_id and sid not in seen:
            result.append(by_id[sid])
            seen.add(sid)
    return result[:4]
