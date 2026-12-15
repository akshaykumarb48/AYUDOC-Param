# AYUDOC-Param (Jivaka Engine)
**Neuro-Symbolic Dynamic *Prakriti Pareekshana* & Integrative Clinical Decision-Support System powered by AyurParam (2.9B)**

Built for **AyushTech Innovate: National Open Ayurveda AI Challenge** (Techfest, IIT Bombay × Ministry of Ayush × All India Institute of Ayurveda).

**Author:** Dr. Akshay Bhadani (BAMS, CRAV - Ksharsutra)  
**License:** MIT (Open Source)  
**Core LLM:** `bharatgenai/AyurParam` (`hf.co/A-Aryam/AyurParam-GGUF:Q4_K_M`, 2.9B parameters, offline edge-capable)

---

## 1. The Clinical & Technical Problem
1. **Static Questionnaire Fatigue:** Authentic classical *Prakriti* batteries require 100–180 questions (~30–40 minutes), causing patient fatigue and erratic scoring in busy Ayurvedic OPDs.
2. **Trait-vs-State Confounding (*Prakriti* vs. *Vikriti*):** Ordinary digital Dosha quizzes treat acute fever, hypothyroidism, pregnancy, or steroid side effects as lifelong natal *Prakriti*, producing clinically unsafe recommendations.
3. **Small-LLM Hallucination Risk:** While IIT Bombay's open-source **AyurParam (2.9B)** excels at bilingual English/Hindi/Sanskrit Ayurvedic terminology, its 2,048-token context window and standalone benchmark accuracy (39.97% on BhashaBench-Ayur) make ungrounded, standalone clinical generation unsafe.

---

## 2. Solution: 4-Layer Neuro-Symbolic Architecture
AYUDOC-Param separates **deterministic clinical computation** from **bounded bilingual language synthesis**:

```text
[Step 1: Patient Intake]
   │
   ├──► Layer 1A: Hard Emergency Red-Flag Firewall (Blocks acute emergencies pre-AI)
   ├──► Layer 1B: 5-Factor Active Confounder Screen (Thyroid, Fever, Meds, Pregnancy, Sleep/Diet)
   │
[Step 2: Dynamic Adaptive Interview (12–20 items vs. 180 static)]
   │
   ├──► Layer 1C: Adaptive Question Selector (Confounder Bypass + Dynamic Tie-Breaker + Early Stop)
   ├──► Layer 1D: 40/40/20 Biological Weighting (Sharirika 40% / Karyatmika 40% / Manasika 20%)
   ├──► Layer 1E: Chronicity Persistence Filter: x_tilde = x_norm * (1 - exp(-t / 24))
   ├──► Layer 1F: Vayas Chronobiological Prior (A.H.Su.1/8 — Bala / Madhya / Vriddha)
   │
[Step 3: Grounded Clinical Synthesis]
   │
   ├──► Layer 2: Deterministic Brihattrayi Retriever + 2,048-Token Context Packer (~341 tok peak)
   ├──► Layer 3: Local AyurParam 2.9B (Ollama GGUF Q4_K_M, Live Streaming, EN & HI)
   └──► Layer 4: Post-Generation Citation Lock (Whitelist Validator blocks any unretrieved shloka ID)
```

---

## 3. Verified Benchmark Results (`eval/benchmark_suite.py`)

| Benchmark Module | Result | Verified Metric |
| :--- | :--- | :--- |
| **Corpus & Schema Integrity** | **PASS** | 36 bilingual (EN/HI) clinical items + 18 verified *Brihattrayi* shlokas (Devanagari + IAST) |
| **Confounder Shielding (5/5 profiles)** | **PASS** | **0% confounder leakage** (100% automatic bypass of affected traits) |
| **Chronicity Persistence Separation** | **PASS** | Acute 2-week Pitta symptoms damped to **2.1% natal weight**, preserving Kapha *Prakriti* (78.7%) while flagging **+42.8% Pitta *Vikriti* drift** |
| **Adaptive Efficiency & Tie-Breaking** | **PASS** | Mean **14.0 questions** vs. 180-item static battery (**92.2% reduction**); dynamic tie-breaker verified |
| **2,048-Token Context Budget Packer** | **PASS** | Peak packed prompt **~341 tokens** (>1,200 tokens safe headroom) |
| **Adversarial Citation Lock (Layer 4)** | **PASS** | **5/5 fabricated shloka citations blocked (100% catch rate)**; 2/2 authentic citations preserved |

---

## 4. Quick Installation & Edge Deployment (Windows / macOS / Linux)

### Prerequisites
* **Python 3.11+** (`python.org`)
* **Ollama** (`ollama.com`) — ~3 GB RAM required for offline CPU inference

### Step 1: Pull AyurParam (2.9B Quantized Edge Model)
```bash
ollama run hf.co/A-Aryam/AyurParam-GGUF:Q4_K_M
```
*(Type `/bye` once the ~1.8 GB download completes and responds.)*

### Step 2: Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### Step 3: Run Automated Safety & Math Verification
```bash
python eval/benchmark_suite.py
```

### Step 4: Launch AYUDOC-Param Web App
```bash
python -m streamlit run app.py
```
*(Windows users can simply double-click **`START_AYUDOC.bat`**.)*

> **Pre-Demo Tip:** Click **`🔥 Warm Up AyurParam (Pre-Demo)`** in the sidebar to lock the 1.8 GB model into RAM for 30 minutes for instant streaming inference.

---

## 5. Repository Structure
```text
AYUDOC-Param/
├── app.py                            # Bilingual (EN/HI) Streamlit clinical UI + Plotly Ternary Simplex
├── prakriti_engine.py                # Deterministic 40/40/20 math, Chronicity filter, Adaptive selector
├── ayurparam_bridge.py               # Streaming Ollama AyurParam 2.9B client, Token Packer, Citation Lock
├── question_bank.json                # 36 curated bilingual items mapped to AYUDOC 180-item battery
├── samhita_corpus.json               # 18 verified Charaka, Sushruta & Ashtanga Hridaya shlokas
├── requirements.txt                  # Python dependencies
├── START_AYUDOC.bat                  # 1-click Windows offline launcher
├── LICENSE                           # MIT Open-Source License
├── eval/
│   └── benchmark_suite.py            # Reproducible 6-module verification & adversarial safety suite
└── docs/
    ├── GROUNDING_AND_SAFETY.md       # Deliverable 3: Grounding & Safety Architecture Specification
    └── TECHNICAL_IMPACT_REPORT.md    # Deliverable 4: Technical, Clinical Validation & Impact Report
```

---

## 6. Medical Disclaimer
AYUDOC-Param is a **clinician-in-the-loop clinical decision-support and educational system**. It does not diagnose disease, prescribe controlled formulations, or replace direct *Rogi-Roga Pariksha* and physical examination by a registered Ayurvedic physician (*Vaidya*) or modern medical doctor.
