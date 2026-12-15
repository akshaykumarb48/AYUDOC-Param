# AYUDOC-Param: Grounding & Safety Architecture Specification
**Deliverable 3 — AyushTech Innovate: National Open Ayurveda AI Challenge (Techfest, IIT Bombay × AIIA × Ministry of Ayush)**  
**Author:** Dr. Akshay Bhadani (BAMS, CRAV - Ksharsutra)

---

## 1. Core Design Philosophy: Never Trust an Ungrounded Small LLM with Clinical Math
**AyurParam (2.9B)** is an efficient, bilingual open-source Ayurveda foundation model well-suited for Indian clinical language synthesis, yet it operates under two hard technical constraints:
1. **Context Window Limit:** 2,048 tokens maximum (long-chunk RAG overflows context and degrades factual recall).
2. **Standalone Accuracy Ceiling:** ~39.97% on BhashaBench-Ayur (41.12% EN / 38.04% HI), making ungrounded medical prompting prone to fabricated *Shloka* citations and missed contraindications.

AYUDOC-Param resolves both limitations through a **4-Layer Neuro-Symbolic Safety Architecture** where deterministic Python engines own all clinical scoring, triage, confounder separation, and source retrieval, while AyurParam performs strictly bounded synthesis.

---

## 2. Four-Layer Grounding & Safety Stack

### Layer 1: Pre-AI Deterministic Medical Safety Firewall (`app.py` + `prakriti_engine.py`)
Executed **before** any question is scored or any prompt reaches AyurParam:
* **Hard Emergency Triage Gate:** Screens acute red flags (chest pain, severe dyspnea, acute hemorrhage, persistent high fever, severe acute abdomen). Triggering this gate immediately halts *Prakriti* profiling, blocks LLM generation, and displays an emergency hospital referral banner in English or Hindi.
* **5-Factor Confounder Shield:** Screens active clinical confounders known to mimic constitutional traits:
  1. Active fever / acute infection (`acute_fever`)
  2. Thyroid disorders, PCOS, or uncontrolled diabetes (`endocrine_thyroid`)
  3. Corticosteroids, beta-blockers, antidepressants, or sedatives (`medications`)
  4. Pregnancy or ≤6 months postpartum (`pregnancy_postpartum`)
  5. Severe crash dieting, night shifts, or extreme sleep deprivation (`crash_diet_sleep`)
  * Any item tagged with an active confounder is **dynamically bypassed** by the adaptive selector and **mathematically excluded** from Natal *Prakriti* calculation, preventing false clinical labeling (e.g., mistaking hypothyroidism for Kapha *Prakriti*).
* **Chronicity Persistence Filter (Trait vs. State Separation):**
  * Whenever a patient scores a trait ≥ 2 (out of 4), a dynamic duration check separates lifelong traits (*Janma-Pravritta*) from sub-acute or acute imbalances (*Vikriti*) using an exponential persistence curve:
    $$	ilde{x}_j = x_{j,	ext{norm}} \cdot \left(1 - e^{-t_j / 	au_0}ight), \quad 	au_0 = 24	ext{ months}$$
  * Lifelong traits ($t = 120	ext{ mo}$) retain **99.3%** natal weight, whereas acute traits lasting days/weeks ($t = 0.5	ext{ mo}$) retain only **2.1%** natal weight and instead surface in the **Vikriti Displacement Vector** ($\Delta\mathbf{D} = \mathbf{D}_{	ext{current}} - \mathbf{P}$).
* **40/40/20 Biological Parity & *Vayas* Chronobiology:**
  * Enforces balanced weighting across *Sharirika* (Structural, 40%), *Karyatmika* (Physiological, 40%), and *Manasika* (Mental, 20%) domains—preventing transient mood fluctuations from dominating anatomical traits.
  * Overlays the classical *Ashtanga Hridaya* (`A.H.Su.1/8`) *Vayas* prior (*Bala* Kapha, *Madhya* Pitta, *Vriddha* Vata) so physiological aging is not misread as pathology.
  * Applies a uniform Bayesian calibration floor (`33.3% / 33.3% / 33.4%`) during Questions 1–3 until all three Doshas are sampled, preventing misleading early `100%` spikes.

### Layer 2: Verified *Brihattrayi* Retrieval & 2,048-Token Context Packer (`prakriti_engine.py` + `ayurparam_bridge.py`)
* **Curated Authenticated Corpus (`samhita_corpus.json`):** Contains 18 verified classical entries from *Charaka Samhita* (Sutra & Vimana Sthana), *Sushruta Samhita* (Sutra & Sharira Sthana), and *Ashtanga Hridaya* (Sutra & Sharira Sthana). Each record stores immutable metadata: `shloka_id`, canonical `text` location, `sanskrit` (Devanagari), `iast` transliteration, and bilingual clinical summaries (`summary_en`, `summary_hi`).
* **Deterministic Shloka Selection:** Rather than noisy top-k similarity retrieval that can pull irrelevant chapters, `retrieve_verified_shlokas()` maps the computed primary/secondary Dosha, *Vayas* stage, and active *Vikriti*/confounder state directly to 4 exact canonical shlokas.
* **Strict Token-Budget Packer:** Serializes patient demographics, active confounders, deterministic *Prakriti/Vikriti* vectors, and the 4 retrieved shlokas into **~341 input tokens** (verified in `eval/benchmark_suite.py`), reserving >1,200 tokens of safe headroom inside AyurParam's 2,048-token window.

### Layer 3: Bounded AyurParam 2.9B Inference & Graceful Offline Failover (`ayurparam_bridge.py`)
* Runs `hf.co/A-Aryam/AyurParam-GGUF:Q4_K_M` locally via Ollama at **low sampling temperature (`0.2`)** with `repeat_penalty=1.15`, `num_ctx=2048`, and `num_predict=320` for concise, low-drift clinical output.
* **Prompt Safety Directives:** Explicitly restricts AyurParam to cite **only** the injected whitelist IDs (e.g., `[Ch.Vi.8/96]`, `[Ch.Su.20/19]`, `[A.H.Su.1/8]`, `[Ch.Vi.8/101]`), prohibits advising discontinuation of modern prescribed medicines, and requires confounder-aware *Yoga*/*Pathya* precautions.
* **Deterministic Offline Fallback:** If the local Ollama server is unavailable, the system degrades safely to a verified deterministic summary without crashing or generating ungrounded text.

### Layer 4: Post-Generation Hallucination & Citation Lock (`verify_citations`)
* Every completed AyurParam output passes through a regex-based **Citation Whitelist Validator** (`ayurparam_bridge.py`).
* Any bracketed classical reference extracted from the model output is checked against the turn's retrieved `allowed_ids`.
* **Verified IDs** are preserved verbatim and linked visually to the expandable Sanskrit Devanagari + IAST proof cards below the report.
* **Fabricated or Unretrieved IDs** (e.g., `[Ch.Su.99/404]`) are automatically stripped and replaced inline with `[Unverified Citation Blocked]`, and the live **Citation Lock Faithfulness %** metric is displayed to the clinician.

---

## 3. Automated Safety Verification (`eval/benchmark_suite.py`)
All six safety and grounding invariants are verified programmatically prior to deployment:
1. **Confounder Leak Rate:** `0 / 5` active confounder profiles leaked a confounded item (**100% shielded**).
2. **Acute-to-Natal Bleed Prevention:** Acute 2-week Pitta symptoms damped to **2.1%** natal weight; natal Kapha remained protected at **78.7%** while surfacing **+42.8% Pitta *Vikriti* drift**.
3. **Adversarial Citation Catch Rate:** **5 / 5** injected hallucinated shloka references blocked (**100% catch rate**); **2 / 2** retrieved authentic citations preserved.
4. **Context Window Safety:** Peak prompt size verified at **~341 tokens** across both English and Hindi (16.6% of AyurParam's 2,048-token ceiling).
