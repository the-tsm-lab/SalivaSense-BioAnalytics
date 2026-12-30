🧬 SalivaSense: Pre-Analytical Saliva Screening & Biosensor Benchmark Analytics

Author: Touba Shahzad Memon, Bachelor of Dental Surgery (BDS)
Live Interactive App: SalivaSense on Streamlit
GitHub Repository: SalivaSense-BioAnalytics
Domain: Salivary Redox Biomarkers, Pre-Analytical Protocol Screening & Electrochemical Biosensor Data Analysis

⸻

1. Overview

SalivaSense is a Python-based research and educational prototype developed using Streamlit. It integrates two complementary analytical modules: pre-analytical saliva sample screening and electrochemical biosensor benchmark analysis.

The project explores how standardized saliva collection protocols and computational analysis can support research into salivary oxidative-stress biomarkers and non-invasive biomarker detection.

Module 1: Pre-Analytical Protocol Screening & Literature Q&A

* Study-Protocol Screening Flags: Evaluates selected sample-collection conditions against potential pre-analytical confounders, including:
    * Active periodontitis, gingivitis, or oral mucosal lesions.
    * Current tobacco exposure.
    * Unstimulated salivary flow rate below 0.20 mL/min.
    * Sample collection outside the standardized 8:00–10:00 AM morning window.
* Literature-Grounded Q&A Retrieval: Implements a lightweight information-retrieval pipeline using:
    * Term Frequency–Inverse Document Frequency (TF-IDF) vectorization.
    * Unigram and bigram feature extraction.
    * Cosine similarity for matching user queries against a curated FAQ database.
    * A preliminary similarity threshold of ≥ 0.22 to identify potentially relevant matches.
* Curated Literature: The knowledge base draws on findings discussed in the following publications:
    * Maciejczyk, M., Zalewska, A., & Gerreth, K. (2020). Salivary redox biomarkers in selected neurodegenerative diseases. Journal of Clinical Medicine, 9(2), 497.
    * Nijakowski, K., Owecki, W., Jankowski, J., & Surdacka, A. (2024). Salivary biomarkers for Parkinson’s disease: A systematic review with meta-analysis. Cells, 13(4), 340.

Module 2: Electrochemical Calibration & Biofouling Benchmark Analyzer

Provides a computational workflow for comparing Differential Pulse Voltammetry (DPV) peak-current responses across clean buffer and mucin-containing artificial saliva benchmark datasets.

Automated Analytical Metrics

* Sensitivity (S): Calibration slope calculated using ordinary least-squares linear regression, expressed in µA/µM.
* Linearity (R²): Coefficient of determination for the fitted calibration curve.
* Estimated Limit of Detection (LOD): Theoretical estimate calculated using:
    [
    LOD = \frac{3\sigma}{S}
    ]
    where σ represents the assumed blank-signal standard deviation and S represents calibration sensitivity.
* SD-Derived Coefficient of Variation (%CV): Calculated from user-supplied replicate standard deviation values relative to the corresponding mean signal.

Matrix-Associated Signal Attenuation

* Compares clean-buffer responses with responses obtained in mucin-spiked artificial saliva.
* Evaluates signal attenuation for uncoated and zwitterionic-coated electrode configurations.
* Visualizes concentration-dependent differences in signal loss.
* Provides an illustrative threshold for comparing matrix-associated signal attenuation.

Data Upload and Export

* Upload custom experimental DPV datasets in CSV format.
* Download a synthetic benchmark CSV template.
* Automatically validate required columns and numerical inputs.
* Generate calibration metrics and comparative visualizations from valid datasets.

⸻

2. Data Provenance & Scope

Synthetic Benchmark Dataset

The built-in electrochemical calibration dataset is composed of synthetic illustrative values embedded in the application code. These values are intended for software testing, demonstration, and verification of analytical calculations.

They do not represent experimentally measured electrode responses or validated biosensor performance.

Users can upload their own CSV datasets for independent analysis. Results generated from uploaded data depend on the quality, provenance, and validity of the supplied measurements.

Non-Clinical Research Prototype

SalivaSense is an academic research and educational prototype. It is not intended for clinical diagnosis, patient screening, treatment decisions, or patient management.

The pre-analytical flags represent study-specific protocol considerations rather than universal clinical exclusion criteria. Similarly, the literature Q&A uses preliminary similarity-based retrieval and does not replace systematic literature review or expert interpretation.

⸻

3. Technologies & Libraries

Technology	Application
Python	Core programming language
Streamlit	Interactive web application
Pandas	Data handling and CSV processing
NumPy	Numerical computations and linear regression
Matplotlib	Calibration and signal attenuation plots
Scikit-learn	TF-IDF vectorization and cosine similarity

⸻

4. Run Locally

Prerequisites

* Python 3.9 or later
* Git
* pip

Installation

Clone the repository:

git clone https://github.com/the-tsm-lab/SalivaSense-BioAnalytics.git

Navigate to the project directory:

cd SalivaSense-BioAnalytics

Install the required dependencies:

pip install -r requirements.txt

Launch the Streamlit application:

streamlit run app.py

The application will open locally in your browser.

⸻

5. Limitations & Future Experimental Validation

The current implementation focuses on computational workflows and illustrative benchmark analysis. Several stages of experimental validation remain necessary before the methods can be evaluated for practical biosensor research applications.

Potential future development includes:

* Experimental acquisition of DPV calibration data using fabricated and characterized electrodes.
* Evaluation of sensor responses in standardized artificial saliva and appropriately collected biological samples.
* Assessment of electrode-to-electrode variability using independent replicate measurements.
* Experimental characterization of matrix interference and antifouling performance.
* Validation of calibration linearity, sensitivity, detection limits, and reproducibility under defined laboratory conditions.
* Expansion and independent verification of the literature knowledge base.
* Further development of computational approaches for biomarker data analysis.

⸻

6. Project Information

Project: SalivaSense
Developer: Touba Shahzad Memon
Academic Background: Bachelor of Dental Surgery (BDS)
Implementation: Python | Streamlit | Scientific Computing | Information Retrieval

Live Application: https://salivasense.streamlit.app/

Source Code: https://github.com/the-tsm-lab/SalivaSense-BioAnalytics

⸻

SalivaSense is an independent academic research and educational project. All built-in electrochemical benchmark values are synthetic and are not evidence of experimentally validated biosensor performance.
