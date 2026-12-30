# 🧬 SalivaSense: Clinical Saliva Screening & Nanozyme Biosensor Analytics

**Author:** Touba Shahzad Memon, Bachelor of Dental Surgery (BDS)  
**Focus:** Non-Invasive Salivary Redox Diagnostics, Pre-Analytical Clinical Screening & Electrochemical Biosensor Validation

## Overview
**SalivaSense** is an interactive Python/Streamlit web tool bridging clinical dental pre-screening with electrochemical biosensor evaluation for early neurodegenerative oxidative stress monitoring.

### Key Capabilities
* **Tab 1 — Clinical Saliva Screening & Literature Q&A Assistant:**
  * Screens donor eligibility for oral inflammation (*periodontitis*), tobacco exposure, hyposalivation (`<0.20 mL/min`), and standardized morning collection (`8:00–10:00 AM`).
  * Uses TF-IDF vectorization and cosine similarity (`scikit-learn`) to retrieve cited answers grounded in [Maciejczyk et al. (2020)](https://mdpi.com) and [Nijakowski et al. (2024)](https://mdpi.com).
* **Tab 2 — Biosensor Calibration & Biofouling Drift Analyzer:**
  * Calculates linear sensitivity (slope), $R^2$, Limit of Detection ($\text{LOD} = 3\sigma / \text{slope}$), and replicate reproducibility ($\%\text{CV}$) from Differential Pulse Voltammetry (DPV) datasets.
  * Benchmarks mucin-induced signal loss comparing bare vs. zwitterionic-coated electrodes against configurable drift thresholds.
