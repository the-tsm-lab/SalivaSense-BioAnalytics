import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import linregress
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="SalivaSense: Clinical Saliva Screening & Nanozyme Biosensor Analytics",
    page_icon="🧬",
    layout="wide"
)

# --- HEADER ---
st.title("🧬 SalivaSense: Clinical Saliva Screening & Nanozyme Biosensor Analytics")
st.markdown(
    "*Developed by Touba Shahzad Memon (BDS) | Integrating Clinical Oral Pre-Screening with Electrochemical Redox Biosensor Evaluation*"
)

tab1, tab2 = st.tabs([
    "🦷 Tab 1: Clinical Saliva Screening & Biomarker Q&A",
    "⚡ Tab 2: Biosensor Calibration & Biofouling Drift Analyzer"
])

# ==============================================================================
# TAB 1: CLINICAL SALIVA SCREENING & BIOMARKER Q&A ASSISTANT
# ==============================================================================
with tab1:
    col1, col2 = st.columns([1, 1.15], gap="large")

    # --- LEFT COLUMN: PATIENT ELIGIBILITY CHECKER ---
    with col1:
        st.subheader("1. Patient Eligibility Checker (BDS Protocol)")
        st.caption("Clinical oral screening checklist based on Maciejczyk et al. (2020) exclusion criteria.")

        periodontitis = st.checkbox("Active periodontitis, gingivitis, or oral mucosal lesions")
        smoker = st.checkbox("Current tobacco smoker / xenobiotic exposure")
        xerostomia = st.checkbox("Clinical xerostomia (dry mouth) or flow rate < 0.20 mL/min")

        flow_rate = st.number_input(
            "Measured Unstimulated Salivary Flow Rate (mL/min)",
            min_value=0.00,
            max_value=3.00,
            value=0.45,
            step=0.05
        )

        collection_window = st.selectbox(
            "Collection Time Window",
            [
                "8:00 AM – 10:00 AM (Standardized Morning)",
                "10:00 AM – 2:00 PM (Midday)",
                "2:00 PM – 6:00 PM (Afternoon Peak)",
                "After 6:00 PM (Evening)"
            ]
        )

        st.subheader("Screening Result")
        exclusion_reasons = []

        if periodontitis:
            exclusion_reasons.append(
                "**Active Oral Inflammation:** Periodontal disease and mucosal lesions release local leukocyte-derived ROS and H₂O₂, causing false-positive oxidative stress spikes."
            )
        if smoker:
            exclusion_reasons.append(
                "**Tobacco / Xenobiotic Exposure:** Cigarette smoke introduces exogenous free radicals and rapidly depletes salivary enzymatic and non-enzymatic antioxidants."
            )
        if xerostomia or flow_rate < 0.20:
            exclusion_reasons.append(
                "**Hyposalivation (< 0.20 mL/min):** Reduced salivary flow artificially concentrates redox biomarkers and alters protein secretion rates."
            )
        if collection_window != "8:00 AM – 10:00 AM (Standardized Morning)":
            exclusion_reasons.append(
                "**Circadian / Diurnal Bias:** Salivary oxidative stress markers fluctuate across the day; collection outside 8:00–10:00 AM compromises inter-subject reproducibility."
            )

        if not exclusion_reasons:
            st.success("✅ **ELIGIBLE:** Volunteer meets all standardized pre-analytical criteria for salivary redox sampling.")
        else:
            st.error("⛔ **EXCLUDED — PRE-ANALYTICAL BIAS DETECTED**")
            for reason in exclusion_reasons:
                st.markdown(f"- {reason}")

    # --- RIGHT COLUMN: EVIDENCE-BASED BIOMARKER Q&A ASSISTANT ---
    with col2:
        st.subheader("2. Evidence-Based Biomarker Q&A Assistant")
        st.caption("Type a question below or pick a sample prompt to retrieve peer-reviewed findings:")

        faq_data = [
            {
                "question": "Why does periodontitis or oral mucosal inflammation invalidate salivary H2O2 and oxidative stress results?",
                "keywords": "periodontitis gingivitis bleeding oral inflammation H2O2 hydrogen peroxide ROS invalidate",
                "answer": (
                    "Periodontal disease and oral mucosal lesions are primary local sources of reactive oxygen species (ROS) "
                    "and oxidative stress in the oral cavity. Consequently, salivary redox biomarkers cannot reliably reflect "
                    "systemic or neurodegenerative status when active oral inflammation is present, requiring clinical dental "
                    "screening prior to collection."
                ),
                "citation": "Maciejczyk et al. (2020), J. Clin. Med., 9(2), 497 — Section 8 (Limitations of Salivary Redox Biomarkers)"
            },
            {
                "question": "How does salivary Heme Oxygenase-1 (HO-1) relate to Parkinson's disease?",
                "keywords": "HO-1 heme oxygenase Parkinson neurodegenerative diagnostic accuracy AUC L-dopa",
                "answer": (
                    "Salivary HO-1 is significantly elevated in patients with idiopathic Parkinson's disease compared to healthy "
                    "controls as an adaptive cellular defense against oxidative stress and neuroinflammation. Pooled meta-analysis "
                    "shows strong diagnostic accuracy (pooled AUC = 0.848, p < 0.001), independent of age, sex, comorbidities, "
                    "and L-dopa medication."
                ),
                "citation": "Nijakowski et al. (2024), Cells, 13(4), 340 — Sections 3 & 4.2; Maciejczyk et al. (2020) — Section 5.6"
            },
            {
                "question": "What happens to total and oligomeric alpha-synuclein in the saliva of Parkinson's patients?",
                "keywords": "alpha-synuclein total oligomeric t-a-syn o-a-syn ratio Parkinson saliva",
                "answer": (
                    "Meta-analysis across 12 studies demonstrates that salivary total alpha-synuclein (t-α-syn) is significantly "
                    "decreased in PD patients (SMD = -0.458, p = 0.017), whereas oligomeric alpha-synuclein (o-α-syn) is "
                    "significantly elevated (SMD = 1.165, p = 0.001). Thus, the o-α-syn/t-α-syn ratio serves as a key diagnostic indicator."
                ),
                "citation": "Nijakowski et al. (2024), Cells, 13(4), 340 — Section 3 (Table 4) & Section 4.1"
            },
            {
                "question": "Why must saliva be collected in a standardized morning window (8:00 AM - 10:00 AM)?",
                "keywords": "morning collection window 8:00 10:00 AM diurnal circadian rhythm cortisol carbonyls",
                "answer": (
                    "Salivary biomarkers such as protein carbonyls and cortisol undergo significant diurnal fluctuations throughout "
                    "the day (with protein carbonyls peaking around 2:00 PM). Standardized unstimulated morning collection "
                    "(8:00–10:00 AM) minimizes circadian bias and improves inter-subject reproducibility."
                ),
                "citation": "Maciejczyk et al. (2020), J. Clin. Med., 9(2), 497 — Section 8 & Table 1"
            },
            {
                "question": "How does unstimulated vs. stimulated saliva affect oxidative stress measurements?",
                "keywords": "unstimulated stimulated whole saliva parotid submandibular flow rate antioxidants",
                "answer": (
                    "Unstimulated whole saliva is preferred because mechanical or acid stimulation alters salivary flow rate, "
                    "glandular contribution (shifting from submandibular to parotid secretion), and total protein concentration, "
                    "which distorts antioxidant enzyme activity and oxidative damage ratios."
                ),
                "citation": "Maciejczyk et al. (2020), J. Clin. Med., 9(2), 497 — Section 8 & Table 1"
            }
        ]

        sample_prompts = [
            "Why does periodontitis invalidate salivary H2O2 results?",
            "How does salivary HO-1 relate to Parkinson's disease?",
            "What happens to total and oligomeric alpha-synuclein in the saliva of Parkinson's patients?",
            "Why must saliva be collected in a standardized morning window (8:00 AM - 10:00 AM)?",
            "How does unstimulated vs. stimulated saliva affect oxidative stress measurements?"
        ]

        selected_sample = st.selectbox("Sample Questions (Quick Test):", sample_prompts)
        user_query = st.text_input("Your Question:", value=selected_sample)

        if user_query.strip():
            corpus = [f"{item['question']} {item['keywords']}" for item in faq_data]
            vectorizer = TfidfVectorizer(stop_words="english")
            tfidf_matrix = vectorizer.fit_transform(corpus + [user_query])
            similarities = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()

            best_idx = int(np.argmax(similarities))
            best_score = float(similarities[best_idx])

            if best_score >= 0.12:
                matched = faq_data[best_idx]
                st.markdown(f"**Matched Topic:** *{matched['question']}*")
                st.caption(f"TF-IDF Similarity: `{best_score:.2f}`")
                st.info(matched["answer"])
                st.caption(f"📚 **Citation:** {matched['citation']}")
            else:
                st.warning(
                    "No high-confidence match found. Try asking about periodontitis, H₂O₂, HO-1, alpha-synuclein, "
                    "morning collection windows, or unstimulated saliva."
                )

# ==============================================================================
# TAB 2: BIOSENSOR CALIBRATION & BIOFOULING DRIFT ANALYZER
# ==============================================================================
with tab2:
    st.subheader("Electrochemical H₂O₂ Biosensor Calibration & Mucin Biofouling Evaluation")
    st.caption(
        "Compare Differential Pulse Voltammetry (DPV) response in clean PBS buffer vs. mucin-rich artificial saliva "
        "to quantify anti-fouling surface protection."
    )

    data_source = st.radio(
        "Select Sensor Dataset:",
        ["Use Built-in Sample DPV Dataset", "Upload Custom Sensor CSV"],
        horizontal=True
    )

    default_df = pd.DataFrame({
        "Concentration_uM": [0.0, 10.0, 25.0, 50.0, 100.0, 200.0],
        "Clean_Buffer_uA": [0.15, 1.48, 3.45, 6.80, 13.50, 26.90],
        "Uncoated_SPGE_Mucin_uA": [0.14, 1.15, 2.55, 4.85, 9.20, 17.80],
        "Zwitterionic_Coated_Mucin_uA": [0.15, 1.41, 3.28, 6.45, 12.80, 25.45]
    })

    if data_source == "Upload Custom Sensor CSV":
        uploaded_file = st.file_uploader(
            "Upload CSV (Required columns: Concentration_uM, Clean_Buffer_uA, Uncoated_SPGE_Mucin_uA, Zwitterionic_Coated_Mucin_uA)",
            type=["csv"]
        )
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
        else:
            st.info("Showing built-in dataset until a custom CSV file is uploaded.")
            df = default_df
    else:
        df = default_df

    col_dl, col_thresh = st.columns([1, 2])
    with col_dl:
        st.download_button(
            label="📥 Download Sample DPV CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="sample_dpv_data.csv",
            mime="text/csv"
        )
    with col_thresh:
        drift_threshold = st.slider(
            "Acceptable Biofouling Signal Loss Threshold (%)",
            min_value=5,
            max_value=25,
            value=10,
            step=1
        )

    # --- ANALYTICAL CALCULATIONS ---
    x = df["Concentration_uM"].values
    y_clean = df["Clean_Buffer_uA"].values
    y_uncoated = df["Uncoated_SPGE_Mucin_uA"].values
    y_coated = df["Zwitterionic_Coated_Mucin_uA"].values

    slope, intercept, r_value, p_value, std_err = linregress(x, y_clean)
    r_squared = r_value ** 2

    # Estimate blank noise from residuals (3 * sigma / slope)
    residuals = y_clean - (slope * x + intercept)
    sigma_blank = np.std(residuals, ddof=1)
    lod_uM = (3.0 * sigma_blank) / slope if slope > 0 else 0.0

    # Mean biofouling signal drift across non-zero concentrations
    non_zero_mask = x > 0
    uncoated_drift = float(np.mean(((y_clean[non_zero_mask] - y_uncoated[non_zero_mask]) / y_clean[non_zero_mask]) * 100.0))
    coated_drift = float(np.mean(((y_clean[non_zero_mask] - y_coated[non_zero_mask]) / y_clean[non_zero_mask]) * 100.0))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sensitivity (Clean Slope)", f"{slope:.4f} µA/µM")
    m2.metric("Linearity (R²)", f"{r_squared:.4f}")
    m3.metric("Estimated LOD (3σ/S)", f"{lod_uM:.2f} µM")
    m4.metric("Uncoated Mucin Drift", f"{uncoated_drift:.1f}%", delta=f"-{uncoated_drift - coated_drift:.1f}% with coating", delta_color="inverse")

    if uncoated_drift > drift_threshold:
        st.warning(
            f"⚠️ **BIOFOULING DRIFT ALERT:** Uncoated sensor signal loss (**{uncoated_drift:.1f}%**) exceeds the "
            f"**{drift_threshold}%** threshold in mucin-spiked saliva. Zwitterionic anti-fouling modification reduces "
            f"mean drift to **{coated_drift:.1f}%**."
        )
    else:
        st.success(
            f"✅ **ANTI-FOULING PASS:** Coated sensor limits mucin drift to **{coated_drift:.1f}%** (within the {drift_threshold}% threshold)."
        )

    # --- CALIBRATION & BIOFOULING DRIFT PLOTS ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))

    ax1.plot(x, y_clean, "o-", color="#4A5568", label="Clean Buffer (Baseline)")
    ax1.plot(x, y_uncoated, "s--", color="#E53E3E", label="Uncoated SPGE (Mucin Saliva)")
    ax1.plot(x, y_coated, "^-", color="#0D9488", linewidth=2, label="Zwitterionic-Coated SPGE (Mucin Saliva)")
    ax1.set_title("Linear Calibration Curve: H₂O₂ vs. DPV Peak Current")
    ax1.set_xlabel("H₂O₂ Concentration (µM)")
    ax1.set_ylabel("Peak Current (µA)")
    ax1.legend(fontsize=8.5)
    ax1.grid(True, alpha=0.3)

    uncoated_loss_pts = ((y_clean[non_zero_mask] - y_uncoated[non_zero_mask]) / y_clean[non_zero_mask]) * 100.0
    coated_loss_pts = ((y_clean[non_zero_mask] - y_coated[non_zero_mask]) / y_clean[non_zero_mask]) * 100.0
    x_nonzero = x[non_zero_mask]
    x_idx = np.arange(len(x_nonzero))
    width = 0.36

    ax2.bar(x_idx - width / 2, uncoated_loss_pts, width, color="#E53E3E", label="Uncoated SPGE")
    ax2.bar(x_idx + width / 2, coated_loss_pts, width, color="#0D9488", label="Zwitterionic-Coated SPGE")
    ax2.axhline(drift_threshold, color="black", linestyle=":", linewidth=1.2, label=f"{drift_threshold}% Drift Threshold")
    ax2.set_title("Mucin Biofouling Signal Loss Across Concentrations")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([f"{int(val)} µM" for val in x_nonzero], rotation=25)
    ax2.set_ylabel("Signal Loss vs. Buffer (%)")
    ax2.legend(fontsize=8.5)
    ax2.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)

st.divider()
st.caption(
    "Academic research prototype developed for educational and pre-analytical demonstration purposes only; "
    "not intended for clinical diagnosis."
)
