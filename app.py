 import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="SalivaSense | Pre-Analytical & Biosensor Benchmark Analytics",
    page_icon="🧬",
    layout="wide"
)

# --- HEADER ---
st.title("🧬 SalivaSense: Pre-Analytical Saliva Screening & Biosensor Benchmark Analytics")
st.markdown(
    "**Developed by Touba Shahzad Memon (BDS)** | *Research Workflow Prototype for Pre-Analytical Sample Screening & Electrochemical Calibration Modeling*"
)
st.info(
    "**Methodological Note:** Built-in electrochemical datasets represent **synthetic benchmark data** for software verification prior to wet-lab experimentation. "
    "Screening rules reflect **study-specific pre-analytical protocol flags** rather than universal clinical guidelines."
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
        "answer": (
            "Three case-control studies measured salivary HO-1 by ELISA. Two (Song 2018; Galindez 2021) "
            "found higher levels in people with Parkinson's disease (PD) than in healthy controls; a third "
            "(Cressatti 2020) found no significant difference. The two studies that reported ROC analysis gave "
            "AUCs of 0.76 (early-stage PD vs controls) and 0.86, and the review pooled them to AUC 0.848 "
            "(SE 0.024, p < 0.001). Reports on whether HO-1 separates PD from other neurodegenerative "
            "conditions are mixed."
        ),
        "limitations": (
            "The pooled estimate combines only two studies. All included studies were case-control designs. "
            "The authors note that HO-1's role in PD is not fully explained and that discrepancies between "
            "studies need further investigation. This is a research finding, not a diagnostic test."
        ),
        "citation": "Nijakowski et al. (2024), Cells, 13(4), 340 — Sections 3, 4.2 and 4.11"
    },
    {
        "question": "What happens to total and oligomeric alpha-synuclein in the saliva of Parkinson's patients?",
        "answer": (
            "Across 12 studies, total salivary alpha-synuclein (t-α-syn) was lower on average in PD "
            "(pooled SMD -0.458, 95% CI -0.835 to -0.081, p = 0.017), although 7 of the 12 studies found no "
            "significant difference on their own. Oligomeric alpha-synuclein (o-α-syn), studied in 5 "
            "meta-analysed studies, was higher in PD (pooled SMD 1.165, 95% CI 0.488 to 1.841, p = 0.001). "
            "Several studies also report a higher o-α-syn/t-α-syn ratio in PD. The ratio was not "
            "meta-analysed; in two studies that ran ROC analysis its sensitivity was about 67-70% and "
            "specificity about 70-95%."
        ),
        "limitations": (
            "Studies differed in patient populations, collection and laboratory methods, and the authors "
            "list heterogeneity and risk of bias as limitations. They conclude that further studies are "
            "needed before these markers can be relied on for early diagnosis."
        ),
        "citation": "Nijakowski et al. (2024), Cells, 13(4), 340 — Sections 3 (Table 4), 4.1 and 4.11"
    },
    {
        "question": "How strong is the evidence for salivary biomarkers in Parkinson's disease?",
        "answer": (
            "Nijakowski and colleagues reviewed 30 studies (2,032 participants with PD, 14 countries). All "
            "were case-control studies (Oxford levels 3-4 for diagnosis); 16 were rated good quality and 14 "
            "intermediate. The authors conclude that some markers, especially alpha-synuclein, are altered "
            "in the saliva of people with PD, but that more studies are needed to confirm reliable use for "
            "early diagnosis."
        ),
        "limitations": (
            "PD diagnosis is still based mainly on clinical criteria; no salivary test is established "
            "for diagnosis."
        ),
        "citation": "Nijakowski et al. (2024), Cells, 13(4), 340 — Sections 1, 2.2, 3 and 5"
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
    "🦷 Tab 1: Pre-Analytical Protocol Screening & Literature Q&A",
    "⚡ Tab 2: Biosensor Calibration & Biofouling Benchmark"
])

# ==============================================================================
# TAB 1: PRE-ANALYTICAL PROTOCOL SCREENING & LITERATURE-GROUNDED Q&A
# ==============================================================================
with tab1:
    col_screen, col_qa = st.columns([1, 1.35], gap="large")

    with col_screen:
        st.subheader("1. Study-Protocol Pre-Analytical Flag Checker")
        st.caption("Pre-analytical screening flags modeled on Maciejczyk et al. (2020) salivary redox study protocols.")

        perio = st.checkbox("Active periodontitis, gingivitis, or oral mucosal lesions")
        smoker = st.checkbox("Current tobacco smoker / acute xenobiotic exposure")
        dry_mouth = st.checkbox("Clinical xerostomia or flow rate < 0.20 mL/min")
        flow_rate = st.number_input(
            "Measured Unstimulated Salivary Flow Rate (mL/min)",
            min_value=0.00, max_value=2.00, value=0.45, step=0.05,
            help="Protocol reference cutoff for hyposalivation: <0.20 mL/min."
        )
        collection_time = st.selectbox(
            "Collection Time Window",
            ["8:00 AM – 10:00 AM (Standardized Morning)", "12:00 PM – 4:00 PM (Afternoon)", "Evening / Night"]
        )

        st.markdown("#### Protocol Screening Output")
        review_flags = []
        warnings = []

        if perio:
            review_flags.append("**Local Oral Inflammation:** Active periodontal/mucosal lesions generate local ROS that confound systemic redox interpretation.")
        if smoker:
            review_flags.append("**Tobacco Exposure:** Cigarette smoke introduces exogenous free radicals and depletes local salivary antioxidants.")
        if dry_mouth or flow_rate < 0.20:
            warnings.append("**Flow Rate < 0.20 mL/min:** Reduced unstimulated flow alters analyte concentration; normalize readout to total salivary protein.")
        if collection_time != "8:00 AM – 10:00 AM (Standardized Morning)":
            warnings.append("**Diurnal Variance:** Sampling outside 8:00–10:00 AM introduces circadian fluctuation bias.")

        if review_flags:
            st.warning("**Protocol Review Flags Identified:**")
            for item in review_flags:
                st.warning(item)

        if warnings:
            st.info("**Protocol Adjustment Flags Identified:**")
            for item in warnings:
                st.info(item)

        if not review_flags and not warnings:
            st.success(
                "**No Protocol Flags Identified:** No selected pre-analytical concerns were identified. "
                "This does not establish clinical eligibility or diagnostic suitability."
            )

    with col_qa:
        st.subheader("2. Literature-Grounded Biomarker Q&A Assistant")
        st.caption(
            "Preliminary TF-IDF similarity threshold (≥ 0.22). "
            "This heuristic threshold has not been independently validated."
        )

        sample_prompts = [
            "Why does periodontitis invalidate salivary H2O2 results?",
            "How does salivary HO-1 relate to Parkinson's disease?",
            "What happens to total and oligomeric alpha-synuclein in the saliva of Parkinson's patients?",
            "How strong is the evidence for salivary biomarkers in Parkinson's disease?",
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

            if best_score >= 0.22:
                matched = FAQ_DATA[best_idx]
                st.markdown(f"**Matched Topic:** *{matched['question']}*  \n`TF-IDF Cosine Similarity: {best_score:.2f} (Preliminary Threshold ≥ 0.22)`")
                st.info(matched["answer"])
                if matched.get("limitations"):
                    st.caption("**Limitations:** " + matched["limitations"])
                st.caption(f"📚 **Reference:** {matched['citation']}")
            else:
                st.warning(
                    f"Low-confidence or out-of-scope query (`Similarity: {best_score:.2f} < 0.22`). "
                    "Retrieval is restricted to curated topics: periodontitis, HO-1, alpha-synuclein, hyposalivation, uric acid, and morning collection."
                )

# ==============================================================================
# TAB 2: BIOSENSOR CALIBRATION & BIOFOULING BENCHMARK
# ==============================================================================
with tab2:
    st.subheader("Electrochemical H₂O₂ Calibration & Mucin Biofouling Benchmark")
    st.markdown(
        "Analytical evaluation pipeline comparing simulated DPV peak currents in **clean PBS buffer (pH 7.4)** vs. **mucin-spiked artificial saliva**."
    )

    default_df = pd.DataFrame({
        "H2O2_uM": [0.5, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0],
        "Clean_Buffer_uA": [1.12, 1.45, 3.80, 6.75, 15.60, 30.20, 59.80],
        "Uncoated_Mucin_Saliva_uA": [0.85, 1.05, 2.60, 4.40, 9.80, 18.10, 34.50],
        "Zwitterionic_Coated_Saliva_uA": [1.09, 1.41, 3.71, 6.58, 15.15, 29.40, 58.10],
        "Input_Replicate_SD_uA": [0.021, 0.028, 0.065, 0.110, 0.240, 0.450, 0.880]
    })

    col_data, col_controls = st.columns([2, 1])
    with col_controls:
        st.markdown("#### Dataset & Analytical Controls")
        uploaded_file = st.file_uploader("Upload Experimental DPV CSV", type=["csv"])
        blank_sd = st.number_input("Assumed Blank Noise σ (µA)", min_value=0.001, max_value=1.000, value=0.015, step=0.005, format="%.3f")
        drift_threshold = st.slider("Illustrative Drift Comparison Threshold (%)", min_value=5, max_value=30, value=10)

        st.download_button(
            label="⬇️ Download Benchmark CSV Template",
            data=default_df.to_csv(index=False).encode("utf-8"),
            file_name="synthetic_dpv_benchmark.csv",
            mime="text/csv",
            use_container_width=True
        )

    # --- SAFE CSV READING & VALIDATION ---
    if uploaded_file is not None:
        try:
            raw_df = pd.read_csv(uploaded_file)
            is_synthetic = False
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError):
            st.error("**CSV Read Error:** Unable to parse the uploaded CSV file. Reverting to synthetic benchmark dataset.")
            raw_df = default_df.copy()
            is_synthetic = True
    else:
        raw_df = default_df.copy()
        is_synthetic = True

    required_cols = ["H2O2_uM", "Clean_Buffer_uA", "Uncoated_Mucin_Saliva_uA", "Zwitterionic_Coated_Saliva_uA"]
    missing_cols = [c for c in required_cols if c not in raw_df.columns]

    if missing_cols:
        st.error(f"**CSV Validation Error:** Missing required columns: `{', '.join(missing_cols)}`. Reverting to synthetic benchmark dataset.")
        df = default_df.copy()
        is_synthetic = True
    else:
        df = raw_df.copy()
        for c in required_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna(subset=required_cols)
        df = df[(df[required_cols] > 0).all(axis=1)]

        sd_col = next((c for c in ["Input_Replicate_SD_uA", "Replicate_SD_uA"] if c in df.columns), None)
        if sd_col:
            df[sd_col] = pd.to_numeric(df[sd_col], errors="coerce")
            df = df.replace([np.inf, -np.inf], np.nan)
            df = df[df[sd_col].isna() | (df[sd_col] >= 0)]

        if len(df) < 3 or df["H2O2_uM"].nunique() < 2 or df["Zwitterionic_Coated_Saliva_uA"].nunique() < 2:
            st.error("**CSV Validation Error:** Dataset requires at least 3 valid positive rows with non-zero calibration variation. Reverting to synthetic benchmark dataset.")
            df = default_df.copy()
            is_synthetic = True

    with col_data:
        if is_synthetic:
            st.warning(
                "**SYNTHETIC DEMONSTRATION DATA:** These values are illustrative and have not been experimentally measured. "
                "They demonstrate software functionality only."
            )
        else:
            st.success(
                f"**USER-UPLOADED DATA ({uploaded_file.name}):** Results are calculated from the uploaded dataset and have not been independently verified."
            )
        st.dataframe(df, use_container_width=True, height=240)

    # --- SAFE ANALYTICAL CALCULATIONS ---
    x = df["H2O2_uM"].values.astype(float)
    y_clean = df["Clean_Buffer_uA"].values.astype(float)
    y_uncoated = df["Uncoated_Mucin_Saliva_uA"].values.astype(float)
    y_coated = df["Zwitterionic_Coated_Saliva_uA"].values.astype(float)

    slope, intercept = np.polyfit(x, y_coated, 1)
    y_pred = slope * x + intercept
    ss_tot = np.sum((y_coated - np.mean(y_coated)) ** 2)
    r_squared = 1.0 - (np.sum((y_coated - y_pred) ** 2) / ss_tot) if ss_tot > 0 else np.nan

    lod_uM = (3.0 * blank_sd) / slope if np.isfinite(slope) and slope > 0 else np.nan

    sd_col = next((c for c in ["Input_Replicate_SD_uA", "Replicate_SD_uA"] if c in df.columns), None)
    if sd_col:
        cv_values = (df[sd_col] / y_coated) * 100.0
        cv_values = cv_values.replace([np.inf, -np.inf], np.nan).dropna()
        mean_cv = float(cv_values.mean()) if not cv_values.empty else None
    else:
        mean_cv = None

    uncoated_drift = float(np.mean(((y_clean - y_uncoated) / y_clean) * 100.0))
    coated_drift = float(np.mean(((y_clean - y_coated) / y_clean) * 100.0))

    st.divider()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Linear Slope (S)", f"{slope:.3f} µA/µM" if np.isfinite(slope) else "N/A")
    m2.metric("Linear Fit (R²)*", f"{r_squared:.4f}" if np.isfinite(r_squared) else "N/A")
    m3.metric("Estimated LOD (3σ/S)*", f"{lod_uM * 1000:.1f} nM" if np.isfinite(lod_uM) else "N/A")
    m4.metric("Derived %CV (from SD)*", f"{mean_cv:.2f}%" if mean_cv is not None else "N/A")
    m5.metric("Mean Matrix Drift", f"{coated_drift:.1f}%", delta=f"-{uncoated_drift - coated_drift:.1f}% vs. Bare", delta_color="inverse")

    st.caption(
        "*Analytical Assumptions: R² reflects ordinary least-squares linear fit only and does not independently establish clinical accuracy. "
        "LOD (3σ/S) is a theoretical linear estimate assuming constant blank noise σ across concentrations. "
        "Derived %CV (from SD) is computed directly from supplied SD values rather than raw multi-electrode replicate measurements."
    )

    if coated_drift > drift_threshold:
        st.warning(
            f"**ILLUSTRATIVE THRESHOLD ALERT:** Coated electrode signal attenuation ({coated_drift:.1f}%) exceeds the "
            f"{drift_threshold}% comparison threshold on this dataset."
        )
    else:
        st.info(
            f"**ILLUSTRATIVE BENCHMARK:** Coated electrode signal attenuation is **{coated_drift:.1f}%**, compared with "
            f"**{uncoated_drift:.1f}%** for the uncoated electrode. These synthetic benchmark results demonstrate the "
            "application's comparative analysis functionality, not experimentally validated antifouling performance."
        )

    # --- CALIBRATION & BIOFOULING DRIFT PLOTS ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))

    ax1.plot(x, y_clean, "o--", color="#4A5568", label="Clean Buffer (PBS pH 7.4)")
    ax1.plot(x, y_uncoated, "s-", color="#E53E3E", label="Uncoated SPGE (Mucin Matrix)")
    ax1.plot(x, y_coated, "^-", color="#0D9488", linewidth=2, label="Zwitterionic PolyCuHis/SPGE (Mucin Matrix)")
    ax1.set_title("Calibration Curve: H₂O₂ vs. DPV Peak Current")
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
    ax2.axhline(drift_threshold, color="black", linestyle=":", linewidth=1.2, label=f"Comparison Threshold ({drift_threshold}%)")
    ax2.set_title("Matrix Signal Attenuation Across Concentrations")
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
    "not intended for clinical diagnosis. Built-in calibration data are synthetic benchmark values."
)
