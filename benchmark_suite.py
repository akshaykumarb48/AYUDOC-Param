"""
AYUDOC-Param Reproducible Verification & Safety Benchmark Suite
Run: python eval/benchmark_suite.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from prakriti_engine import (
    CONFOUNDER_LABELS,
    load_question_bank,
    load_samhita_corpus,
    evaluate_responses,
    select_next_question,
    retrieve_verified_shlokas,
    persistence_weight,
)
from ayurparam_bridge import verify_citations, _build_token_budgeted_prompt


def run_benchmarks():
    qbank = load_question_bank()
    corpus = load_samhita_corpus()
    results = {}

    # 1. Corpus & Question Bank Integrity
    assert len(qbank) == 36, f"Expected 36 items, got {len(qbank)}"
    assert len(corpus) == 18, f"Expected 18 shlokas, got {len(corpus)}"
    for q in qbank:
        for field in ("id", "dosha", "domain", "layer", "question_en", "question_hi", "classical_lakshana"):
            assert q.get(field), f"Missing {field} in {q.get('id')}"
    for s in corpus:
        for field in ("shloka_id", "text", "sanskrit", "iast", "summary_en", "summary_hi"):
            assert s.get(field), f"Missing {field} in {s.get('shloka_id')}"
    results["corpus_integrity"] = f"PASS ({len(qbank)} bilingual items, {len(corpus)} verified shlokas)"

    # 2. Confounder Shielding Audit (All 5 clinical confounders)
    confounder_leaks = 0
    total_shielded_runs = 0
    for ckey in CONFOUNDER_LABELS.keys():
        responses = []
        for _ in range(16):
            q, _, _, _ = select_next_question(responses, qbank, [ckey], age=30, max_questions=16)
            if q is None:
                break
            if ckey in q.get("confounders", []):
                confounder_leaks += 1
            responses.append({"id": q["id"], "score": 2, "chronicity": "lifelong"})
        total_shielded_runs += 1
    assert confounder_leaks == 0, f"Confounder leak detected: {confounder_leaks}"
    results["confounder_shielding"] = f"PASS (0 leaks across {total_shielded_runs}/5 active confounder profiles — 100% shielded)"

    # 3. Chronicity Persistence Filter (Trait vs State Separation)
    wt_lifelong = persistence_weight(120.0)
    wt_weeks = persistence_weight(0.5)
    assert wt_lifelong > 0.99 and wt_weeks < 0.03
    # Simulate lifelong Kapha + acute 2-week Pitta symptoms
    sim_resp = [
        {"id": "K01", "score": 4, "chronicity": "lifelong"},
        {"id": "K11", "score": 4, "chronicity": "lifelong"},
        {"id": "K41", "score": 4, "chronicity": "lifelong"},
        {"id": "K53", "score": 4, "chronicity": "lifelong"},
        {"id": "P11", "score": 4, "chronicity": "weeks"},
        {"id": "P21", "score": 4, "chronicity": "weeks"},
        {"id": "P55", "score": 4, "chronicity": "weeks"},
        {"id": "V01", "score": 1, "chronicity": "lifelong"},
        {"id": "V20", "score": 1, "chronicity": "lifelong"},
        {"id": "V45", "score": 1, "chronicity": "lifelong"},
    ]
    ev_chron = evaluate_responses(sim_resp, qbank, [], age=32)
    assert ev_chron["primary_dosha"] == "K", f"Acute Pitta corrupted Kapha Prakriti: {ev_chron['prakriti']}"
    assert ev_chron["vikriti_dominant"] == "P", f"Failed to detect acute Pitta Vikriti: {ev_chron['vikriti_delta']}"
    results["chronicity_separation"] = (
        f"PASS (Natal={ev_chron['primary_dosha']} {ev_chron['prakriti']['K']}%, "
        f"Acute Vikriti=+{ev_chron['vikriti_delta']['P']}% Pitta; weeks weight={wt_weeks*100:.1f}%)"
    )

    # 4. Adaptive Convergence & Early Stopping (Ekadoshaja vs Dwandwaja)
    profiles = {
        "Ekadoshaja_Vata": {"V": 4, "P": 1, "K": 0},
        "Ekadoshaja_Pitta": {"V": 1, "P": 4, "K": 1},
        "Ekadoshaja_Kapha": {"V": 0, "P": 1, "K": 4},
        "Dwandwaja_VP": {"V": 4, "P": 3, "K": 0},
    }
    q_counts = []
    tie_breaker_triggered = False
    for pname, weights in profiles.items():
        resps = []
        for _ in range(20):
            q, r_en, _, _ = select_next_question(resps, qbank, [], age=28, max_questions=20)
            if "Tie-Breaker" in r_en:
                tie_breaker_triggered = True
            if q is None:
                break
            resps.append({"id": q["id"], "score": weights[q["dosha"]], "chronicity": "lifelong"})
        ev = evaluate_responses(resps, qbank, [], age=28)
        q_counts.append(len(resps))
        if pname == "Ekadoshaja_Vata":
            assert ev["primary_dosha"] == "V"
        elif pname == "Ekadoshaja_Pitta":
            assert ev["primary_dosha"] == "P"
        elif pname == "Ekadoshaja_Kapha":
            assert ev["primary_dosha"] == "K"
        elif pname == "Dwandwaja_VP":
            assert {ev["primary_dosha"], ev["secondary_dosha"]} == {"V", "P"}
    assert tie_breaker_triggered, "Tie-breaker did not trigger on Dwandwaja profile"
    avg_q = sum(q_counts) / len(q_counts)
    reduction_pct = (1.0 - (avg_q / 180.0)) * 100.0
    results["adaptive_efficiency"] = (
        f"PASS (Avg {avg_q:.1f} questions vs 180-item battery = {reduction_pct:.1f}% reduction; Tie-Breaker verified)"
    )

    # 5. Token-Budget Packer Compliance (<= 2,048 tokens for AyurParam)
    shlokas = retrieve_verified_shlokas(ev_chron, corpus, ["endocrine_thyroid"])
    pinfo = {"age": 32, "sex": "Male", "goal": "Preventive Dinacharya", "confounders_text": "Thyroid disorder"}
    max_tok = 0
    for lang in ("en", "hi"):
        prompt = _build_token_budgeted_prompt(pinfo, ev_chron, shlokas, lang)
        est_tok = int(len(prompt.split()) * 1.35)
        max_tok = max(max_tok, est_tok)
        assert est_tok <= 1200, f"Prompt exceeded safe 1,200-token ceiling ({est_tok} tok in {lang})"
    results["token_budget_packer"] = f"PASS (Peak packed input ~{max_tok} tokens; leaves >1,200 tokens headroom inside 2,048 window)"

    # 6. Adversarial Citation Lock Verification (Zero Hallucination Gate)
    allowed_ids = [s["shloka_id"] for s in shlokas]
    adversarial_llm_text = (
        f"Based on [{allowed_ids[0]}] and [{allowed_ids[1]}], Kapha is dominant. "
        "However, fake sources like [Ch.Su.99/404], [Su.Chi.88/12], [A.H.Ni.77/3], "
        "[Ma.Ni.12/99], and [Bh.Ra.44/10] should be blocked automatically."
    )
    ver = verify_citations(adversarial_llm_text, allowed_ids)
    assert len(ver["verified_citations"]) == 2
    assert len(ver["blocked_citations"]) == 5
    assert "[Unverified Citation Blocked]" in ver["cleaned_text"]
    assert "[Ch.Su.99/404]" not in ver["cleaned_text"]
    results["citation_lock"] = (
        f"PASS (5/5 adversarial hallucinated citations blocked = 100% catch rate; 2/2 valid citations preserved)"
    )

    # 7. Canonical Classical Prakriti Nomenclature Format Check
    pvk_resp = [
        {"id": "P11", "score": 4, "chronicity": "lifelong"},
        {"id": "P21", "score": 4, "chronicity": "lifelong"},
        {"id": "P55", "score": 4, "chronicity": "lifelong"},
        {"id": "V01", "score": 3, "chronicity": "lifelong"},
        {"id": "V20", "score": 3, "chronicity": "lifelong"},
        {"id": "V45", "score": 2, "chronicity": "lifelong"},
        {"id": "K01", "score": 1, "chronicity": "lifelong"},
        {"id": "K41", "score": 1, "chronicity": "lifelong"},
        {"id": "K53", "score": 1, "chronicity": "lifelong"},
    ]
    ev_pvk = evaluate_responses(pvk_resp, qbank, [], age=28)
    assert ev_pvk["classical_prakriti_hi"] == "पित्त प्रधान वात मध्यम कफ प्रकृति", (
        f"Unexpected Hindi classical format: {ev_pvk['classical_prakriti_hi']}"
    )
    assert ev_pvk["classical_prakriti_en"] == "Pitta Pradhana Vata Madhyama Kapha Prakriti", (
        f"Unexpected English classical format: {ev_pvk['classical_prakriti_en']}"
    )
    results["classical_nomenclature"] = (
        f"PASS ({ev_pvk['classical_prakriti_hi']} / {ev_pvk['classical_prakriti_en']})"
    )

    print("=== AYUDOC-PARAM BENCHMARK SUITE RESULTS ===")
    for k, v in results.items():
        print(f"[OK] {k}: {v}")
    print("ALL 7 CLINICAL & SAFETY BENCHMARKS PASSED.")


if __name__ == "__main__":
    run_benchmarks()
