import streamlit as st
import plotly.graph_objects as go

from prakriti_engine import (
    CONFOUNDER_LABELS,
    DOSHA_NAMES,
    load_question_bank,
    load_samhita_corpus,
    evaluate_responses,
    select_next_question,
    retrieve_verified_shlokas,
)
from ayurparam_bridge import check_ollama_status, warmup_ollama, generate_ayurparam_report

st.set_page_config(
    page_title="AYUDOC-Param | Dynamic Prakriti Pareekshana",
    page_icon="🌿",
    layout="wide",
)


def init_state():
    defaults = {
        "stage": "intake",
        "lang": "en",
        "age": 28,
        "sex": "Male",
        "goal": "",
        "active_confounders": [],
        "red_flag": False,
        "max_questions": 16,
        "responses": [],
        "llm_result": None,
        "llm_lang": None,
        "warmup_msg": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_session():
    st.session_state["stage"] = "intake"
    st.session_state["responses"] = []
    st.session_state["llm_result"] = None
    st.session_state["llm_lang"] = None
    st.session_state["red_flag"] = False


init_state()

try:
    QUESTION_BANK = load_question_bank()
    SAMHITA_CORPUS = load_samhita_corpus()
except FileNotFoundError as e:
    st.error(
        f"Missing file: `{e.filename}`. Please verify `question_bank.json` and "
        f"`samhita_corpus.json` are in the same folder as `app.py`."
    )
    st.stop()

with st.sidebar:
    st.title("🌿 AYUDOC-Param")
    st.caption("Jivaka Neuro-Symbolic CDSS • AyurParam (2.9B)")

    lang_choice = st.radio(
        "Language / भाषा",
        options=["English", "हिंदी (Hindi)"],
        index=0 if st.session_state["lang"] == "en" else 1,
    )
    st.session_state["lang"] = "en" if lang_choice == "English" else "hi"
    lang = st.session_state["lang"]

    st.divider()
    is_online, active_model, status_msg = check_ollama_status()
    if is_online:
        st.success(f"🟢 AyurParam Ready\n`{active_model}`")
        if st.button("🔥 Warm Up AyurParam (Pre-Demo)", use_container_width=True):
            with st.spinner("Loading AyurParam into RAM..."):
                ok, msg = warmup_ollama()
                st.session_state["warmup_msg"] = ("ok", msg) if ok else ("err", msg)
        if st.session_state["warmup_msg"]:
            kind, msg = st.session_state["warmup_msg"]
            if kind == "ok":
                st.caption(f"✅ {msg}")
            else:
                st.caption(f"⚠️ {msg}")
    else:
        st.warning(f"🟠 Offline Fallback Mode\n{status_msg}")

    st.divider()
    st.markdown(
        "**Architecture Guardrails**\n"
        "- 40/40/20 Biological Weighting\n"
        "- Confounder & Chronicity Filter\n"
        "- 2,048-Token Context Packer\n"
        "- Live Streaming + Citation Lock"
    )

    st.divider()
    if st.button("🔄 Start New Assessment / नया परीक्षण", use_container_width=True):
        reset_session()
        st.rerun()

if lang == "hi":
    st.info(
        "**चिकित्सीय सुरक्षा सूचना:** AYUDOC-Param एक क्लिनिकल डिसीजन-सपोर्ट व शैक्षणिक प्रोटोटाइप है। "
        "यह पंजीकृत आयुर्वेदिक वैद्य या आधुनिक चिकित्सक के प्रत्यक्ष परीक्षण का विकल्प नहीं है।"
    )
else:
    st.info(
        "**Clinical Safety Disclaimer:** AYUDOC-Param is a clinician-in-the-loop decision-support "
        "and educational prototype. It does not replace physical examination or diagnosis by a registered Vaidya or physician."
    )

if st.session_state["stage"] == "intake":
    st.header(
        "Step 1: Patient Profile & Clinical Safety Gate"
        if lang == "en"
        else "चरण 1: रोगी विवरण एवं क्लिनिकल सुरक्षा जाँच"
    )
    st.write(
        "Instead of a fatiguing 180-item static form, AYUDOC dynamically adapts each question "
        "to your responses, shields natal *Prakriti* from temporary illness (*Vikriti*), and grounds "
        "interpretation in verified *Brihattrayi* shlokas via AyurParam (2.9B)."
        if lang == "en"
        else "180 प्रश्नों के लंबे फॉर्म के बजाय, AYUDOC आपके उत्तरों के अनुसार स्मार्ट प्रश्न चुनता है, "
        "जन्मजात प्रकृति को अस्थायी विकृति से अलग रखता है और AyurParam (2.9B) द्वारा शास्त्रीय प्रमाण सहित रिपोर्ट देता है।"
    )

    sex_options = (
        {"Male": "Male", "Female": "Female", "Other": "Other"}
        if lang == "en"
        else {"Male": "पुरुष (Male)", "Female": "महिला (Female)", "Other": "अन्य (Other)"}
    )

    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        age = st.number_input("Age (Years) / आयु", min_value=5, max_value=100, value=st.session_state["age"])
    with col2:
        sex = st.selectbox(
            "Sex / लिंग",
            options=["Male", "Female", "Other"],
            format_func=lambda x: sex_options[x],
        )
    with col3:
        goal = st.text_input(
            "Chief Wellness Goal (Optional) / मुख्य स्वास्थ्य उद्देश्य",
            value=st.session_state["goal"],
            placeholder="e.g., Preventive Dinacharya, digestion support, stress balance...",
        )

    st.subheader(
        "🚨 Urgent Red-Flag Triage Gate (Pre-AI Firewall)"
        if lang == "en"
        else "🚨 आपातकालीन रेड-फ्लैग सुरक्षा जाँच"
    )
    red_flag = st.checkbox(
        "Patient currently has emergency symptoms (chest pain, severe breathlessness, acute bleeding, high persistent fever, or severe abdominal pain)"
        if lang == "en"
        else "क्या रोगी को वर्तमान में आपातकालीन लक्षण हैं (सीने में दर्द, गंभीर सांस फूलना, तीव्र रक्तस्राव, तेज बुखार या असहनीय पेट दर्द)?",
        value=False,
    )

    if red_flag:
        st.error(
            "**EMERGENCY FIREWALL TRIGGERED:** Routine *Prakriti* profiling and AI lifestyle advice are blocked. "
            "Please seek immediate emergency medical/hospital evaluation before any Ayurvedic wellness assessment."
            if lang == "en"
            else "**आपातकालीन सुरक्षा अवरोध सक्रिय:** वर्तमान लक्षणों के लिए तुरंत नजदीकी अस्पताल या चिकित्सक से आपातकालीन परामर्श लें। "
            "इस स्थिति में सामान्य प्रकृति परीक्षण अवरुद्ध किया गया है।"
        )
        st.stop()

    st.subheader(
        "🛡️ Active Confounder Screen (Protects Natal Prakriti from Vikriti)"
        if lang == "en"
        else "🛡️ सक्रिय कन्फाउंडर जाँच (जन्मजात प्रकृति को विकृति से बचाने हेतु)"
    )
    st.caption(
        "Tick any condition currently active. The dynamic engine will automatically bypass affected traits."
        if lang == "en"
        else "यदि नीचे दी गई कोई स्थिति वर्तमान में है, तो चुनें। सिस्टम स्वतः उससे प्रभावित प्रश्नों को हटा देगा।"
    )

    selected_confs = []
    conf_cols = st.columns(2)
    for idx, (ckey, clabels) in enumerate(CONFOUNDER_LABELS.items()):
        with conf_cols[idx % 2]:
            if st.checkbox(clabels[lang], key=f"conf_{ckey}"):
                selected_confs.append(ckey)

    max_q = st.slider(
        "Maximum Dynamic Questions (Early stop activates automatically once clear) / अधिकतम प्रश्न",
        min_value=12,
        max_value=24,
        value=st.session_state["max_questions"],
    )

    if st.button(
        "▶️ Start Dynamic Prakriti Pareekshana / डायनामिक परीक्षण शुरू करें",
        type="primary",
        use_container_width=True,
    ):
        st.session_state["age"] = int(age)
        st.session_state["sex"] = sex
        st.session_state["goal"] = goal
        st.session_state["active_confounders"] = selected_confs
        st.session_state["max_questions"] = int(max_q)
        st.session_state["responses"] = []
        st.session_state["llm_result"] = None
        st.session_state["llm_lang"] = None
        st.session_state["stage"] = "interview"
        st.rerun()

elif st.session_state["stage"] == "interview":
    responses = st.session_state["responses"]
    confs = st.session_state["active_confounders"]
    age = st.session_state["age"]
    max_q = st.session_state["max_questions"]

    eval_live = evaluate_responses(responses, QUESTION_BANK, confs, age)
    next_q, reason_en, reason_hi, bypassed_count = select_next_question(
        responses, QUESTION_BANK, confs, age, max_questions=max_q
    )

    if next_q is None:
        st.session_state["stage"] = "results"
        st.rerun()

    q_num = len(responses) + 1
    st.header(
        f"Step 2: Dynamic Clinical Interview (Question {q_num} of ≤{max_q})"
        if lang == "en"
        else f"चरण 2: डायनामिक क्लिनिकल परीक्षण (प्रश्न {q_num} / ≤{max_q})"
    )
    st.progress(min(q_num / max_q, 1.0))

    left_col, right_col = st.columns([2.2, 1])

    with left_col:
        st.success(f"**🧠 Dynamic Selector:** {reason_en if lang == 'en' else reason_hi}")

        layer_names = (
            {
                "S": "Sharirika (Structural — 40%)",
                "K": "Karyatmika (Physiological — 40%)",
                "M": "Manasika (Mental — 20%)",
            }
            if lang == "en"
            else {
                "S": "शारीरिक स्तर (40%)",
                "K": "कार्यात्मक स्तर (40%)",
                "M": "मानसिक स्तर (20%)",
            }
        )
        st.caption(
            f"ID: `{next_q['id']}` • Domain: `{next_q['domain']}` • {layer_names[next_q['layer']]}"
        )

        st.markdown(f"### {next_q['question_en'] if lang == 'en' else next_q['question_hi']}")

        likert_options = (
            {
                0: "0 — Not at all / Rarely true",
                1: "1 — Mild / Occasional",
                2: "2 — Moderate / Noticeable",
                3: "3 — Strong / Frequently true",
                4: "4 — Very Strong / Defining lifelong trait",
            }
            if lang == "en"
            else {
                0: "0 — बिल्कुल नहीं",
                1: "1 — हल्का / कभी-कभी",
                2: "2 — मध्यम / स्पष्ट",
                3: "3 — अधिक / अक्सर",
                4: "4 — अत्यधिक / प्रमुख स्वाभाविक लक्षण",
            }
        )

        score = st.radio(
            "Select intensity:" if lang == "en" else "तीव्रता चुनें:",
            options=[0, 1, 2, 3, 4],
            format_func=lambda x: likert_options[x],
            index=2,
            key=f"score_{next_q['id']}",
        )

        chronicity = "lifelong"
        if score >= 2:
            st.markdown("---")
            chron_options = (
                {
                    "lifelong": "Lifelong / Since teenage years (Natal Prakriti)",
                    "years": "1 to 5 years (Persistent tendency)",
                    "months": "1 to 6 months (Sub-acute shift / Vikriti)",
                    "weeks": "Days to weeks only (Acute Vikriti)",
                }
                if lang == "en"
                else {
                    "lifelong": "जन्मजात / किशोरावस्था से (मूल प्रकृति)",
                    "years": "1 से 5 वर्ष से (दीर्घकालिक प्रवृत्ति)",
                    "months": "1 से 6 महीने से (अस्थायी बदलाव / विकृति)",
                    "weeks": "कुछ दिन या सप्ताह से (तीव्र विकृति)",
                }
            )
            chronicity = st.selectbox(
                "⏱️ Chronicity Filter — How long have you noticed this trait?"
                if lang == "en"
                else "⏱️ कालानुक्रम फ़िल्टर — यह लक्षण कितने समय से है?",
                options=["lifelong", "years", "months", "weeks"],
                format_func=lambda x: chron_options[x],
                key=f"chron_{next_q['id']}",
            )

        with st.expander(
            "📖 Classical Samhita & Biomedical Mapping (Clinician View)"
            if lang == "en"
            else "📖 शास्त्रीय संहिता एवं आधुनिक विज्ञान संबंध (चिकित्सक दृश्य)"
        ):
            st.write(f"**Classical Lakshana:** {next_q['classical_lakshana']}")
            st.write(f"**Biomedical Correlate:** {next_q['biomedical_correlate']}")

        btn_c1, btn_c2 = st.columns([2, 1])
        with btn_c1:
            if st.button(
                "Next Question ➡️" if lang == "en" else "अगला प्रश्न ➡️",
                type="primary",
                use_container_width=True,
            ):
                st.session_state["responses"].append(
                    {"id": next_q["id"], "score": int(score), "chronicity": chronicity}
                )
                st.rerun()
        with btn_c2:
            if len(responses) >= 9:
                if st.button(
                    "Finish Early ✅" if lang == "en" else "परिणाम देखें ✅",
                    use_container_width=True,
                ):
                    st.session_state["stage"] = "results"
                    st.rerun()

    with right_col:
        st.subheader("Live Dosha Convergence" if lang == "en" else "लाइव दोष अनुमान")

        all_sampled = all(eval_live["dosha_counts"][d] >= 1 for d in ("V", "P", "K"))
        if not all_sampled:
            st.caption(
                "⏳ Calibrating V-P-K baseline (uniform Bayesian prior active)..."
                if lang == "en"
                else "⏳ त्रिदोष आधारभूत संतुलन जाँच (प्रारंभिक कैलिब्रेशन सक्रिय)..."
            )
            p_disp = {"V": 33.3, "P": 33.3, "K": 33.4}
            lead_disp = "Calibrating..." if lang == "en" else "कैलिब्रेट हो रहा..."
        else:
            p_disp = eval_live["prakriti"]
            lead_disp = f"{eval_live['top_gap']}%"

        st.write(f"**Vata (वात):** {p_disp['V']}%")
        st.progress(min(max(p_disp["V"] / 100.0, 0.0), 1.0))
        st.write(f"**Pitta (पित्त):** {p_disp['P']}%")
        st.progress(min(max(p_disp["P"] / 100.0, 0.0), 1.0))
        st.write(f"**Kapha (कफ):** {p_disp['K']}%")
        st.progress(min(max(p_disp["K"] / 100.0, 0.0), 1.0))

        st.divider()
        st.metric(
            "Lead Gap (Top 2)" if lang == "en" else "शीर्ष दोष अंतर",
            lead_disp,
        )
        st.metric(
            "Confounders Shielded" if lang == "en" else "सुरक्षित हटाए गए प्रश्न",
            f"{bypassed_count}",
        )
        st.caption(
            f"Items: {len(responses)} (S:{eval_live['layer_counts']['S']} | "
            f"K:{eval_live['layer_counts']['K']} | M:{eval_live['layer_counts']['M']})"
        )

elif st.session_state["stage"] == "results":
    responses = st.session_state["responses"]
    confs = st.session_state["active_confounders"]
    age = st.session_state["age"]

    eval_res = evaluate_responses(responses, QUESTION_BANK, confs, age)
    shlokas = retrieve_verified_shlokas(eval_res, SAMHITA_CORPUS, confs)

    p = eval_res["prakriti"]
    cur = eval_res["current_state"]
    vd = eval_res["vikriti_delta"]
    vayas = eval_res["vayas_prior"]

    st.header(
        "Step 3: AYUDOC-Param Grounded Prakriti & Vikriti Report"
        if lang == "en"
        else "चरण 3: AYUDOC-Param सत्यापित प्रकृति एवं विकृति रिपोर्ट"
    )

    # Prominent Classical Ayurvedic Prakriti Designation Banner (never truncated)
    if lang == "hi":
        st.success(
            f"### 🌿 निर्धारित प्रकृति: {eval_res['classical_prakriti_hi']}\n"
            f"**शास्त्रीय वर्ग:** {eval_res['classification_hi']}  •  "
            f"**अंग्रेज़ी:** *{eval_res['classical_prakriti_en']}*"
        )
    else:
        st.success(
            f"### 🌿 Classical Prakriti: {eval_res['classical_prakriti_en']}\n"
            f"**शास्त्रीय रूप (Sanskrit/Hindi):** {eval_res['classical_prakriti_hi']}  •  "
            f"**Subtype:** {eval_res['classification_en']}"
        )

    p1 = DOSHA_NAMES[eval_res["primary_dosha"]][lang]
    p2 = DOSHA_NAMES[eval_res["secondary_dosha"]][lang]
    if "Samadoshaja" in eval_res["classification_en"]:
        short_class = "Samadoshaja" if lang == "en" else "समदोषज"
        class_sub = "Balanced Tridosha" if lang == "en" else "त्रिदोष संतुलित"
    elif "Ekadoshaja" in eval_res["classification_en"]:
        short_class = f"{p1}"
        class_sub = "Ekadoshaja" if lang == "en" else "एकदोषज प्रधान"
    else:
        short_class = f"{p1}-{p2}"
        class_sub = "Dwandwaja" if lang == "en" else "द्वन्द्वज प्रकृति"

    vpk_compact = (
        f"V{round(p['V'])} · P{round(p['P'])} · K{round(p['K'])}%"
        if lang == "en"
        else f"वा {round(p['V'])} · पि {round(p['P'])} · क {round(p['K'])}%"
    )

    if eval_res["vikriti_dominant"] == "Balanced":
        drift_short = "Aligned" if lang == "en" else "संतुलित"
        drift_sub = "Low Vikriti Drift" if lang == "en" else "न्यूनतम विकृति"
    else:
        dom = eval_res["vikriti_dominant"]
        drift_short = f"{DOSHA_NAMES[dom][lang]} {vd[dom]:+}%"
        drift_sub = "Vikriti Shift" if lang == "en" else "वर्तमान विकृति"

    saved_pct = round((1.0 - (len(responses) / 180.0)) * 100.0)
    eff_short = f"{len(responses)} Qs" if lang == "en" else f"{len(responses)} प्रश्न"
    eff_sub = f"-{saved_pct}% vs 180-item" if lang == "en" else f"180 से {saved_pct}% तेज"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Natal Prakriti" if lang == "en" else "मूल प्रकृति", short_class, class_sub)
    k2.metric("Tridosha Split" if lang == "en" else "त्रिदोष अनुपात", vpk_compact)
    k3.metric("Vikriti Shift" if lang == "en" else "विकृति अंतर", drift_short, drift_sub)
    k4.metric("Adaptive Speed" if lang == "en" else "डायनामिक गति", eff_short, eff_sub)

    st.divider()

    c_left, c_right = st.columns(2)
    t_natal = "Natal Prakriti (P)" if lang == "en" else "मूल प्रकृति (P)"
    t_curr = "Current State (D)" if lang == "en" else "वर्तमान अवस्था (D)"
    t_vayas = "Vayas Age Prior" if lang == "en" else "वयः आयु आधार"
    x_doshas = ["Vata", "Pitta", "Kapha"] if lang == "en" else ["वात", "पित्त", "कफ"]

    with c_left:
        st.subheader(
            "Tridosha Ternary Simplex (Prakriti vs. Vikriti)"
            if lang == "en"
            else "त्रिदोष त्रिकोणीय ग्राफ (प्रकृति बनाम विकृति)"
        )
        fig_tern = go.Figure()
        fig_tern.add_trace(
            go.Scatterternary(
                mode="markers+text",
                a=[p["V"]],
                b=[p["P"]],
                c=[p["K"]],
                text=[t_natal],
                textposition="top center",
                marker=dict(symbol="circle", size=14, color="#1f77b4"),
                name=t_natal,
            )
        )
        fig_tern.add_trace(
            go.Scatterternary(
                mode="markers+text",
                a=[cur["V"]],
                b=[cur["P"]],
                c=[cur["K"]],
                text=[t_curr],
                textposition="bottom center",
                marker=dict(symbol="diamond", size=13, color="#d62728"),
                name=t_curr,
            )
        )
        fig_tern.add_trace(
            go.Scatterternary(
                mode="markers",
                a=[vayas["V"]],
                b=[vayas["P"]],
                c=[vayas["K"]],
                marker=dict(symbol="star", size=12, color="#2ca02c"),
                name=t_vayas,
            )
        )
        fig_tern.update_layout(
            ternary=dict(
                sum=100,
                aaxis=dict(title=x_doshas[0] + " (%)"),
                baxis=dict(title=x_doshas[1] + " (%)"),
                caxis=dict(title=x_doshas[2] + " (%)"),
            ),
            height=380,
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(orientation="h", y=-0.15),
        )
        st.plotly_chart(fig_tern, use_container_width=True)

    with c_right:
        st.subheader(
            "Prakriti vs. Current State vs. Vayas Prior"
            if lang == "en"
            else "प्रकृति बनाम वर्तमान अवस्था बनाम वयः"
        )
        fig_bar = go.Figure(
            data=[
                go.Bar(name=t_natal, x=x_doshas, y=[p["V"], p["P"], p["K"]], marker_color="#1f77b4"),
                go.Bar(name=t_curr, x=x_doshas, y=[cur["V"], cur["P"], cur["K"]], marker_color="#d62728"),
                go.Bar(name=t_vayas, x=x_doshas, y=[vayas["V"], vayas["P"], vayas["K"]], marker_color="#2ca02c"),
            ]
        )
        fig_bar.update_layout(
            barmode="group",
            yaxis_title="%" if lang == "hi" else "Percentage (%)",
            yaxis_range=[0, 100],
            height=380,
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(orientation="h", y=-0.15),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()
    st.subheader(
        "🤖 AyurParam (2.9B) Grounded Integrative Clinical Report"
        if lang == "en"
        else "🤖 AyurParam (2.9B) द्वारा सत्यापित समग्र क्लिनिकल रिपोर्ट"
    )

    confs_text = (
        ", ".join(CONFOUNDER_LABELS[c][lang] for c in confs)
        if confs
        else ("None" if lang == "en" else "कोई नहीं")
    )
    patient_info = {
        "age": age,
        "sex": st.session_state["sex"],
        "goal": st.session_state["goal"],
        "confounders_text": confs_text,
    }

    regen_clicked = st.button(
        "✨ Regenerate with AyurParam (2.9B)"
        if lang == "en"
        else "✨ AyurParam (2.9B) से पुनः रिपोर्ट बनाएं"
    )

    need_run = (
        st.session_state["llm_result"] is None
        or st.session_state["llm_lang"] != lang
        or regen_clicked
    )

    telemetry_box = st.empty()
    stream_box = st.empty()

    if need_run:
        stream_box.info(
            "⚡ Streaming live from local AyurParam (2.9B)..."
            if lang == "en"
            else "⚡ स्थानीय AyurParam (2.9B) से लाइव रिपोर्ट तैयार हो रही है..."
        )
        result = generate_ayurparam_report(
            patient_info,
            eval_res,
            shlokas,
            language=lang,
            on_token=lambda txt: stream_box.markdown(txt),
        )
        st.session_state["llm_result"] = result
        st.session_state["llm_lang"] = lang

    llm_res = st.session_state["llm_result"]

    with telemetry_box.container():
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Engine", "AyurParam 2.9B" if llm_res["used_llm"] else "Offline Safe")
        m2.metric("First Word / Total", f"{llm_res.get('ttft_sec', 0)}s / {llm_res['latency_sec']}s")
        m3.metric("Context Packed", f"~{llm_res['est_input_tokens']} / 2048 tok")
        m4.metric(
            "Citation Lock",
            f"{llm_res['faithfulness_pct']}% ({len(llm_res['blocked_citations'])} blocked)",
        )

    if llm_res["error_msg"]:
        st.warning(llm_res["error_msg"])

    stream_box.markdown(llm_res["report_text"])

    st.divider()
    st.subheader(
        "📜 Verified Classical Samhita References (Source Traceability)"
        if lang == "en"
        else "📜 सत्यापित शास्त्रीय संहिता संदर्भ (स्रोत प्रमाण)"
    )
    for s in shlokas:
        with st.expander(f"[{s['shloka_id']}] — {s['text']}", expanded=True):
            st.markdown(f"**संस्कृत (Devanagari):** {s['sanskrit']}")
            st.caption(f"*IAST:* {s['iast']}")
            st.write(s["summary_hi"] if lang == "hi" else s["summary_en"])

    with st.expander(
        "🔍 Trait-vs-State Audit Log (Prakriti vs. Vikriti Separation)"
        if lang == "en"
        else "🔍 प्रकृति बनाम विकृति ऑडिट लॉग"
    ):
        if eval_res["audit_rows"]:
            st.table(eval_res["audit_rows"])
        else:
            st.write("No strong traits (score ≥ 2) recorded.")

    download_content = (
        f"AYUDOC-PARAM DYNAMIC PRAKRITI REPORT\n"
        f"====================================\n"
        f"Age/Sex: {age} / {st.session_state['sex']}\n"
        f"Classical Prakriti (Hindi/Sanskrit): {eval_res['classical_prakriti_hi']}\n"
        f"Classical Prakriti (English): {eval_res['classical_prakriti_en']}\n"
        f"Dosha Distribution: V:{p['V']}% P:{p['P']}% K:{p['K']}% ({eval_res['classification_en']})\n"
        f"Current State: V:{cur['V']}% P:{cur['P']}% K:{cur['K']}%\n"
        f"Vayas Stage: {vayas['stage_en']}\n"
        f"Active Confounders: {confs_text}\n\n"
        f"AYURPARAM SYNTHESIS:\n{llm_res['report_text']}\n\n"
        f"VERIFIED CLASSICAL CITATIONS:\n"
        + "\n".join(f"- [{s['shloka_id']}] {s['text']}: {s['sanskrit']}" for s in shlokas)
    )
    st.download_button(
        label="⬇️ Download Clinical Summary (.txt)" if lang == "en" else "⬇️ क्लिनिकल सारांश डाउनलोड करें (.txt)",
        data=download_content,
        file_name="AYUDOC_Prakriti_Report.txt",
        mime="text/plain",
    )
