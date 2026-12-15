# AYUDOC-Param: Technical & Impact Report
**Deliverable 4 — AyushTech Innovate: National Open Ayurveda AI Challenge**  
**Organized by:** Techfest, IIT Bombay × Ministry of Ayush × All India Institute of Ayurveda (AIIA)  
**Author:** Dr. Akshay Bhadani (BAMS, CRAV - Ksharsutra)

---

## 1. Executive Summary
**AYUDOC-Param (Jivaka Engine)** is an open-source, edge-deployable **Neuro-Symbolic Clinical Decision-Support System (CDSS)** built around IIT Bombay's **AyurParam (2.9B)** open Ayurveda LLM. It solves a core bottleneck in everyday Ayurvedic practice and preventive health: how to perform scientifically rigorous, *Samhita*-grounded *Prakriti* (constitutional) and *Vikriti* (imbalance) assessment in under 3 minutes without patient fatigue, clinical confounding, or AI hallucinations.

By pairing AYUDOC's deterministic adaptive assessment engine with token-budgeted classical retrieval and live-streaming local AyurParam inference, AYUDOC-Param reduces a 180-item clinical battery to an average of **14–18 dynamic questions (92.2% reduction)** while achieving **100% citation traceability** and **offline clinic readiness** on standard consumer laptops (~1.8 GB model footprint).

---

## 2. Problem Statement & Real-World Clinical Gap
Across India's >400,000 registered Ayush practitioners, NCISM teaching colleges, and wellness centers, three persistent operational failures undermine authentic *Prakriti*-based care:
1. **Consultation Time Crunch:** Comprehensive validated *Prakriti* batteries take 30–40 minutes—unfeasible in high-volume OPDs where clinicians have 5–10 minutes per patient.
2. **Unscientific Consumer Dosha Quizzes:** Static 10-question web quizzes ignore biological layer weighting (over-indexing transient mood over stable skeletal/metabolic anatomy), lack age (*Vayas*) normalization, and cannot separate temporary disease (*Vikriti*) or endocrine/drug confounders from natal *Prakriti*.
3. **LLM Trust Deficit in Healthcare:** Deploying general-purpose or small domain LLMs directly in clinics risks hallucinated Sanskrit references, unsafe diet/Yoga advice during pregnancy or acute illness, and cloud privacy/connectivity barriers in Tier-2/Tier-3 India.

---

## 3. Novelty & Technical Innovation
Unlike standard RAG chatbot wrappers around AyurParam, AYUDOC-Param introduces five verifiable clinical-AI innovations:

1. **Dynamic Adaptive Question Selector (`select_next_question`):**
   * Runs a balanced baseline anchor round across Vata/Pitta/Kapha and Structural/Physiological/Mental layers.
   * Dynamically detects narrow top-2 Dosha margins (<15% gap) and injects **high-contrast tie-breaker questions** (e.g., acral temperature, *Agni* rhythm, stress reactivity) while displaying a transparent **"Dynamic Selector" explanation banner** to the clinician.
   * Triggers **automatic early stopping** once biological layer coverage and Dosha separation criteria are met.
2. **Mathematical Trait-vs-State Decoupling:**
   * Combines a **5-factor Pre-Interview Confounder Shield** with an exponential **Chronicity Persistence Filter** ($	ilde{x}_j = x_{j,	ext{norm}}(1 - e^{-t_j/24})$) to isolate natal *Prakriti* ($\mathbf{P}$) from acute *Vikriti* ($\Delta\mathbf{D}$).
   * Visualizes all three clinical anchors—**Natal *Prakriti***, **Current State (*Vikriti*)**, and ***Vayas* Age Prior**—simultaneously on an interactive **Tridosha Ternary Simplex Plot**.
3. **2,048-Token Context Packer Engineered Specifically for AyurParam:**
   * Packs the deterministic state vector and 4 verified *Brihattrayi* shlokas into **~341 input tokens**, preventing context overflow and accelerating local CPU prefill.
4. **Live Streaming + Pre-Demo RAM Keep-Alive + Layer 4 Citation Lock:**
   * Streams AyurParam output token-by-token in **English or Hindi**, locks the quantized GGUF model in RAM (`keep_alive=30m`) to eliminate cold-start delays, and post-validates every bracketed citation against the retrieved classical whitelist.
5. **Integrative Dual-Framework Mapping:**
   * Every assessment item explicitly links its classical *Samhita Lakshana* (e.g., *Vishamagni*, *Pratata Shitaka*, *Gambhira Svara*) to its modern biomedical correlate (e.g., ghrelin-leptin cycling, alpha-adrenergic vasoconstriction, vagal tone/HRV).

---

## 4. Dataset & Classical Text Lineage
* **Assessment Battery Lineage (`question_bank.json`):** 36 high-discrimination bilingual (English + Devanagari Hindi) items curated from the **AYUDOC Harmonized 180-Item Tridosha Battery (v2.0)** spanning 6 clinical domains (`CD1` Anthropometry/Frame, `CD2` Skin/Hair/Integument, `CD3` *Agni*/Thermoregulation, `CD4` Locomotion/Pulse/Endurance, `CD5` Sleep/Voice, `CD6` Cognition/Affect) with strict **40% *Sharirika* / 40% *Karyatmika* / 20% *Manasika*** parity.
* **Classical Reference Lineage (`samhita_corpus.json`):** 18 authenticated passages drawn exclusively from the *Brihattrayi* (*Charaka Samhita* Sutra 6, 20 & Vimana 8; *Sushruta Samhita* Sutra 15 & Sharira 4; *Ashtanga Hridaya* Sutra 1, 2 & Sharira 3), stored with verified Devanagari Sanskrit, IAST transliteration, and EN/HI clinical annotations.

---

## 5. Evaluation Metrics & Reproducible Results
Executed via `python eval/benchmark_suite.py` (100% reproducible, zero external API dependencies):

| Dimension | Metric / Test Protocol | Observed Result |
| :--- | :--- | :--- |
| **Adaptive Efficiency** | Simulated Ekadoshaja (V, P, K) & Dwandwaja (V-P) cohorts vs. 180-item battery | **14.0 avg. questions** (**92.2% reduction**); Tie-Breaker verified |
| **Confounder Safety** | 5 active confounder scenarios (Fever, Thyroid/PCOS, Meds, Pregnancy, Sleep/Diet) | **0 / 5 leaks (100% automatic bypass)** |
| **Trait-vs-State Accuracy** | Lifelong Kapha patient with acute 2-week Pitta flare | Natal Kapha preserved (**78.7%**); Pitta *Vikriti* flagged (**+42.8%**) |
| **Citation Hallucination Guard** | Adversarial injection of 5 fabricated shloka IDs + 2 valid IDs | **5 / 5 fake citations blocked (100% catch rate)**; 2 / 2 valid preserved |
| **Context Window Compliance** | EN & HI packed prompt length vs. AyurParam 2,048-token limit | **~341 tokens peak** (>1,200 tokens safe headroom) |
| **Edge Deployment Footprint** | Quantized `AyurParam-GGUF:Q4_K_M` via Ollama on consumer CPU laptop | **1.8 GB disk / ~3 GB RAM**; 100% offline capable |

---

## 6. Deployment Feasibility, Scalability & Disruptive Business Model
### Real-World Deployment Feasibility
* **Zero-Cloud Rural & Clinic Ready:** Runs completely offline on standard ₹35,000–₹45,000 clinic laptops without recurring GPU cloud bills or patient data leaving the clinic (inherently privacy-preserving and aligned with India's DPDP Act).
* **Bilingual Accessibility:** Native English and Hindi interface lowers adoption barriers for BAMS interns, rural Vaidyas, and Hindi-speaking patients, with extensible JSON architecture for Gujarati, Marathi, Tamil, and Telugu.

### Open-Core Business & Ecosystem Impact Model
1. **Open-Source Core (MIT License — Free Forever):** Free dynamic *Prakriti* engine, *Brihattrayi* grounding layer, and local AyurParam bridge for individual Vaidyas, BAMS/MD students, and NCISM teaching hospitals—driving rapid grassroots adoption.
2. **B2B Clinic & Hospital SaaS Layer (AYUDOC Pro — ABDM-Ready):** Paid clinical co-pilot modules for multi-specialty Ayurveda hospitals, *Panchakarma* centers, and *Ksharasutra* surgical daycare clinics:
   * Automated ABHA/ABDM-compliant OPD case sheets & longitudinal *Vikriti* tracking.
   * **Dravyaguna Constitutional Safety Gate ($C_{	ext{pen}}$):** Automated herb–constitution mismatch and CYP450/anticoagulant drug–herb interaction screening.
3. **Academic & Pharmaceutical Research Licensing:** De-identified, ethically consented constitutional datasets enabling large-scale Ayurgenomics, biomarker validation, and *Prakriti*-stratified clinical trials with AIIA, CCRAS, and IIT research centers.

---

## 7. Clinical Validation Roadmap (Post-Competition)
1. **Phase A — Adaptive Psychometric Equivalence ($n = 300$):** Cross-validate the ~14–20 item dynamic engine against the full 180-item AYUDOC battery and blinded dual-Vaidya *Prakriti* scoring across NCISM colleges (target Cohen's $\kappa \ge 0.85$).
2. **Phase B — Confounder Resilience Trial:** Measure misclassification reduction in hypothyroid, febrile, and medicated OPD patients compared to static questionnaires.
3. **Phase C — Multimodal & Biomarker Expansion:** Integrate objective *Prakriti* markers (HRV, resting energy expenditure, standardized tongue/skin imaging) and expand the *Samhita* knowledge graph to full *Dravyaguna* and *Shalya/Ksharasutra* clinical protocols.
