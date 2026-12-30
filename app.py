import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="SalivaSense | Clinical & Biosensor Analytics",
    page_icon="🧬",
    layout="wide"
)

# --- HEADER ---
st.title("🧬 SalivaSense: Clinical Saliva Screening & Nanozyme Biosensor Analytics")
st.markdown(
    "**Developed by Touba Shahzad Memon (BDS)** | *Integrating Clinical Oral Pre-Screening with Electrochemical Redox Biosensor Evaluation*"
)
st.divider()

# --- KNOWLEDGE BASE GROUNDED IN MACIEJCZYK ET AL. (2020) & NIJAKOWSKI ET AL. (2024) ---
FAQ_DATA = [
    {
        "question": "Why does periodontitis or oral mucosal inflammation invalidate salivary H2O2 and oxidative stress results?",
        "answer": "Periodontal disease and oral mucosal lesions are primary local sources of reactive oxygen species (ROS) and oxidative stress in the oral cavity. Consequently, salivary redox biomarkers cannot reliably reflect systemic or neurodegenerative status when active oral inflammation is present, requiring clinical dental screening prior to collection.",
        "citation": "Maciejczyk et al. (2020), J. Clin. Med., 9(2), 497 — Section 8 (Limitations of Salivary Redox Biomarkers)"
    },
    {
        "question": "How does salivary Heme Oxygenase-1 (HO-1) relate to Parkinson's disease?",
        "answer": "Salivary HO-1 is significantly elevated in patients with idiopathic Parkinson's disease compared to healthy controls as an adaptive cellular defense against oxidative stress and neuroinflammation. Pooled meta-analysis shows strong diagnostic accuracy (pooled AUC = 0.848, p < 0.001), independent of age, sex, comorbidities, and L-dopa medication.",
        "citation": "Nijakowski et al. (2024), Cells, 13(4), 340 — Sections 3 & 4.2; Maciejczyk et al. (2020) — Section 5.6"
    },
    {
        "question": "What happens to total and oligomeric alpha-synuclein in the saliva of Parkinson's patients?",
        "answer": "Meta-analysis across 12 studies demonstrates that salivary total alpha-synuclein (t-α-syn) is significantly decreased in PD patients (SMD = -0.458, p = 0.017), whereas oligomeric alpha-synuclein (o-α-syn) is significantly elevated (SMD = 1.165, p = 0.001). Thus, the o-α-syn/t-α-syn ratio serves as a key diagnostic indicator.",
        "citation": "Nijakowski et al. (2024), Cells, 13(4), 340 — Section 3 (Table 4) & Section 4.1"
    },
    {
        "question": "Why must saliva be collected in a standardized morning window (8:00 AM - 10:00 AM)?",
        "answer": "Salivary biomarkers such as protein carbonyls and cortisol undergo significant diurnal fluctuations throughout the day (with protein carbonyls peaking around 2:00 PM). Standardized unstimulated morning collection (8:00–10:00 AM) minimizes circadian bias and improves inter-subject reproducibility.",
        "citation": "Maciejczyk et al. (2020), J. Clin. Med., 9(2), 497 — Section 8 & Table 1"
    },
    {
        "question": "How does hyposalivation or dry mouth (<0.2 mL/min) in elderly patients affect salivary biomarker readings?",
        "answer": "In older adults, unstimulated salivary flow rate frequently falls below 0.2 mL/min (hyposalivation), primarily affecting submandibular gland output and artificially concentrating or altering biomarker levels. To correct for flow rate variance, salivary redox parameters should be normalized to total protein content or salivary flow rate.",
        "citation": "Maciejczyk et al. (2020), J. Clin. Med., 9(2), 497 — Section 8"
    },
    {
        "question": "How do smoking, alcohol, and medications interfere with salivary redox diagnostics?",
        "answer": "Tobacco smoke and ethanol directly generate exogenous free radicals in the oral cavity, while antihypertensives, antihistamines, and tricyclic antidepressants induce hyposalivation or alter salivary antioxidant properties (e.g., captopril, metformin). Active smokers and polypharmacy confounders must be documented or excluded.",
        "citation": "Maciejczyk et al. (2020), J. Clin. Med., 9(2), 497 — Section 8"
    },
    {
        "question": "Which salivary antioxidants and oxidation products correlate with blood levels in dementia?",
        "answer": "Salivary reduced glutathione (GSH), Amadori products, and advanced glycation end products (AGE) correlate positively with blood plasma concentrations and cognitive decline on the MMSE scale. Notably, salivary GSH distinguishes severe dementia from mild-to-moderate stages with high sensitivity and specificity.",
        "citation": "Maciejczyk et al. (2020), J. Clin. Med., 9(2), 497 — Sections 6 & 7"
    },
    {
        "question": "What are the advantages of saliva over blood or CSF for neurodegenerative screening?",
        "answer": "Saliva collection is non-invasive, painless, stress-free, and eliminates needle-stick infection risks (HBV, HCV, HIV). Unlike cerebrospinal fluid (CSF) lumbar puncture, saliva can be collected repeatedly at low cost without specialized clinical personnel.",
        "citation": "Maciejczyk et al. (2020) — Section 2; Nijakowski et al. (2024) — Section 1"
    },
    {
        "question": "Why is hydrogen peroxide (H2O2) a useful target for electrochemical redox biosensing?",
        "answer": "Hydrogen peroxide (H2O2) is a primary reactive oxygen species (ROS) produced during mitochondrial dysfunction and amyloid-β/α-synuclein-driven oxidative stress in neurodegenerative diseases. Because it is a small neutral molecule (34 Da), it can diffuse through size-exclusion anti-fouling coatings for rapid enzyme-free electrocatalytic detection.",
        "citation": "Maciejczyk et al. (2020), J. Clin. Med., 9(2), 497 — Section 4"
    },
    {
        "question": "What is the main antioxidant in human saliva and how does it interfere with electrochemical sensors?",
        "answer": "Uric acid accounts for 70–80% of total salivary antioxidant capacity, alongside ascorbic acid. Because both are electroactive species that oxidize at low potentials, selective nanozyme catalysts and anti-fouling membranes are required to prevent signal interference during H2O2 detection.",
        "citation": "Maciejczyk et al. (2020), J. Clin. Med., 9(2), 497 — Section 2"
    }
]

tab1, tab2 = st.tabs([
    "🦷 Tab 1: Clinical Saliva Screening & Biomarker Q&A",
    "⚡ Tab 2: Biosensor Calibration & Biofouling Drift Analyzer"
])

# ==============================================================================
# TAB 1: CLINICAL PRE-SCREENING & LITERATURE-GROUNDED Q&A
# ==============================================================================
with tab1:
    col_screen, col_qa = st.columns([1, 1.35], gap="large")

    with col_screen:
        st.subheader("1. Patient Eligibility Checker (BDS Protocol)")
        st.caption("Clinical oral screening checklist based on Maciejczyk et al. (2020) exclusion criteria.")

        perio = st.checkbox("Active periodontitis, gingivitis, or oral mucosal lesions")
        smoker = st.checkbox("Current tobacco smoker / xenobiotic exposure")
        dry_mouth = st.checkbox("Clinical xerostomia (dry mouth) or flow rate < 0.20 mL/min")
        flow_rate = st.number_input(
            "Measured Unstimulated Salivary Flow Rate (mL/min)",
            min_value=0.00, max_value=2.00, value=0.45, step=0.05,
            help="Normal unstimulated flow is ≥0.20 mL/min."
        )
        collection_time = st.selectbox(
            "Collection Time Window",
            ["8:00 AM – 10:00 AM (Standardized Morning)", "12:00 PM – 4:00 PM (Afternoon)", "Evening / Night"]
        )

        st.markdown("#### Screening Result")
        exclusions = []
        warnings = []

        if perio:
            exclusions.append("**EXCLUDED (Oral Inflammation):** Active periodontitis/mucosal lesions generate local ROS and skew systemic oxidative stress readings.")
        if smoker:
            exclusions.append("**EXCLUDED (Smoker):** Tobacco smoke induces direct exogenous free radicals in saliva.")
        if dry_mouth or flow_rate < 0.20:
            warnings.append("**CAUTION / NORMALIZE (Hyposalivation < 0.20 mL/min):** Low salivary flow concentrates analytes; normalize sensor output to total protein content.")
        if collection_time != "8:00 AM – 10:00 AM (Standardized Morning)":
            warnings.append("**CAUTION (Diurnal Bias):** Collection outside 8:00–10:00 AM introduces circadian fluctuation bias.")

        if exclusions:
            for item in exclusions:
                st.error(item)
        elif warnings:
            st.warning("**ELIGIBLE WITH NORMALIZATION CONTROLS:**")
            for item in warnings:
                st.info(item)
        else:
            st.success("**ELIGIBLE:** Volunteer meets all standardized pre-analytical criteria for salivary redox sampling.")

    with col_qa:
        st.subheader("2. Evidence-Based Biomarker Q&A Assistant")
        st.caption("Type a question below or pick a sample prompt to retrieve peer-reviewed findings:")

        sample_prompts = [
            "Why does periodontitis invalidate salivary H2O2 results?",
            "How does salivary HO-1 relate to Parkinson's disease?",
            "What happens to total and oligomeric alpha-synuclein in the saliva of Parkinson's patients?",
            "Why must saliva be collected in a standardized morning window (8:00 AM - 10:00 AM)?"
        ]
        selected_sample = st.selectbox("Sample Questions (Quick Test):", ["— Type your own question below —"] + sample_prompts)

        user_query = st.text_input(
            "Your Question:",
            value="" if selected_sample == "— Type your own question below —" else selected_sample
        )

        questions_corpus = [item["question"] for item in FAQ_DATA]
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        tfidf_matrix = vectorizer.fit_transform(questions_corpus)

        if user_query.strip():
            query_vec = vectorizer.transform([user_query])
            scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
            best_idx = int(np.argmax(scores))
            best_score = float(scores[best_idx])

            if best_score >= 0.10:
                matched = FAQ_DATA[best_idx]
                st.markdown(f"**Matched Topic:** *{matched['question']}*  \n`TF-IDF Similarity: {best_score:.2f}`")
                st.info(matched["answer"])
                st.caption(f"📚 **Citation:** {matched['citation']}")
            else:
                st.warning("No close match found. Try asking about periodontitis, HO-1, alpha-synuclein, dry mouth, uric acid, or morning collection.")

# ==============================================================================
# TAB 2: BIOSENSOR CALIBRATION & BIOFOULING DRIFT ANALYZER
# ==============================================================================
with tab2:
    st.subheader("Electrochemical H₂O₂ Calibration & Mucin Biofouling Drift Analyzer")
    st.markdown(
        "Evaluates Differential Pulse Voltammetry (DPV) peak current responses comparing an **uncoated electrode** vs. a **zwitterionic-coated PolyCuHis/SPGE** in mucin-spiked artificial saliva."
    )

    default_df = pd.DataFrame({
        "H2O2_uM": [0.5, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0],
        "Clean_Buffer_uA": [1.12, 1.45, 3.80, 6.75, 15.60, 30.20, 59.80],
        "Uncoated_Mucin_Saliva_uA": [0.85, 1.05, 2.60, 4.40, 9.80, 18.10, 34.50],
        "Zwitterionic_Coated_Saliva_uA": [1.09, 1.41, 3.71, 6.58, 15.15, 29.40, 58.10],
        "Replicate_SD_uA": [0.021, 0.028, 0.065, 0.110, 0.240, 0.450, 0.880]
    })

    if "use_sample" not in st.session_state:
        st.session_state["use_sample"] = True

    col_data, col_controls = st.columns([2, 1])
    with col_controls:
        st.markdown("#### Dataset & Analytical Controls")
        if st.button("🔄 Load Sample DPV Dataset", use_container_width=True):
            st.session_state["use_sample"] = True

        uploaded_file = st.file_uploader("Or Upload Custom DPV CSV", type=["csv"])
        blank_sd = st.number_input("Blank Noise σ (µA)", min_value=0.001, max_value=1.000, value=0.015, step=0.005, format="%.3f")
        drift_threshold = st.slider("Biofouling Drift Alert Threshold (%)", min_value=5, max_value=30, value=10)

        st.download_button(
            label="⬇️ Download Sample CSV Template",
            data=default_df.to_csv(index=False).encode("utf-8"),
            file_name="sample_dpv_data.csv",
            mime="text/csv",
            use_container_width=True
        )

    df = pd.read_csv(uploaded_file) if uploaded_file is not None else default_df

    with col_data:
        st.markdown("#### Active Sensor Calibration Table (µM vs. µA)")
        st.dataframe(df, use_container_width=True, height=270)

    # --- ANALYTICAL CALCULATIONS ---
    x = df["H2O2_uM"].values
    y_clean = df["Clean_Buffer_uA"].values
    y_uncoated = df["Uncoated_Mucin_Saliva_uA"].values
    y_coated = df["Zwitterionic_Coated_Saliva_uA"].values

    slope, intercept = np.polyfit(x, y_coated, 1)
    y_pred = slope * x + intercept
    r_squared = 1.0 - (np.sum((y_coated - y_pred) ** 2) / np.sum((y_coated - np.mean(y_coated)) ** 2))

    lod_uM = (3.0 * blank_sd) / slope
    mean_cv = float(np.mean((df["Replicate_SD_uA"].values / y_coated) * 100.0)) if "Replicate_SD_uA" in df.columns else 1.80

    uncoated_drift = float(np.mean(((y_clean - y_uncoated) / y_clean) * 100.0))
    coated_drift = float(np.mean(((y_clean - y_coated) / y_clean) * 100.0))

    st.divider()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Sensitivity (Slope)", f"{slope:.3f} µA/µM")
    m2.metric("Linearity (R²)", f"{r_squared:.4f}")
    m3.metric("Limit of Detection (3σ/S)", f"{lod_uM * 1000:.1f} nM")
    m4.metric("Reproducibility (Mean %CV)", f"{mean_cv:.2f}%")
    m5.metric("Coated Mucin Drift", f"{coated_drift:.1f}%", delta=f"-{uncoated_drift - coated_drift:.1f}% vs. Bare")

    if coated_drift > drift_threshold:
        st.error(f"**BIOFOULING DRIFT ALERT:** Coated sensor signal loss ({coated_drift:.1f}%) exceeds the {drift_threshold}% threshold.")
    else:
        st.success(
            f"**ANTI-FOULING PASS:** Coated sensor limits mucin drift to **{coated_drift:.1f}%** (below the {drift_threshold}% threshold), compared to **{uncoated_drift:.1f}%** severe signal loss on the uncoated electrode."
        )

    # --- CALIBRATION & BIOFOULING DRIFT PLOTS ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))

    ax1.plot(x, y_clean, "o--", color="#4A5568", label="Clean Buffer (Baseline)")
    ax1.plot(x, y_uncoated, "s-", color="#E53E3E", label="Uncoated SPGE (Mucin Saliva)")
    ax1.plot(x, y_coated, "^-", color="#0D9488", linewidth=2, label="Zwitterionic PolyCuHis/SPGE (Mucin Saliva)")
    ax1.set_title("Linear Calibration Curve: H₂O₂ vs. DPV Peak Current")
    ax1.set_xlabel("H₂O₂ Concentration (µM)")
    ax1.set_ylabel("Peak Current (µA)")
    ax1.legend(fontsize=8.5)
    ax1.grid(True, alpha=0.3)

    uncoated_loss_pts = ((y_clean - y_uncoated) / y_clean) * 100.0
    coated_loss_pts = ((y_clean - y_coated) / y_clean) * 100.0
    x_idx = np.arange(len(x))
    width = 0.36

    ax2.bar(x_idx - width / 2, uncoated_loss_pts, width, color="#E53E3E", label="Uncoated Electrode")
    ax2.bar(x_idx + width / 2, coated_loss_pts, width, color="#0D9488", label="Zwitterionic-Coated Electrode")
    ax2.axhline(drift_threshold, color="black", linestyle=":", linewidth=1.2, label=f"Alert Threshold ({drift_threshold}%)")
    ax2.set_title("Mucin Biofouling Signal Loss Across Concentrations")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([f"{val} µM" for val in x], rotation=25)
    ax2.set_ylabel("Signal Loss vs. Buffer (%)")
    ax2.legend(fontsize=8.5)
    ax2.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)

# --- FOOTER DISCLAIMER ---
st.divider()
st.caption(
    "Academic research prototype developed for educational and pre-analytical demonstration purposes only; "
    "not intended for clinical diagnosis."
)
