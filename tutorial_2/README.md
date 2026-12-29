<div align="right"><sub>Version: <b>v2.0.0</b> · Last Updated: <b>2026-12-29</b></sub></div>

<div align="center">

# Tutorial 2: Multimodal LLMs for Psychological Small-Sample Learning (Psych-SSL V4) in PsychAI Research Assistant

**100% English, Live-Executed Data Analysis & Multi-CSV Composite Figure Reproduction Package**

</div>

---

## Overview

This directory is a standalone, privacy-safe, **English-only** **PsychAI Research Assistant (PsychAI RA)** tutorial reproducing the statistical, psychometric, machine-learning, and multimodal LLM analyses of our three-study Psych-SSL V4 paper (*Addressing the Psychological Small-Sample Learning Problem with Multimodal Large Language Models: Measurement Safeguards, Cross-Model Replication, and Generalization Across Subtle States*).

- **Genuinely Executed by PsychAI RA**: Every Psychometrics (`irr_alpha`, `efa_cfa`, `psych_network`), Traditional Statistics (`anova_lmm`, `corr_partial`, `hierarchical_reg`, `nonparam_group`), and Machine Learning (`rf_model`, `logreg_l2`, `svm_model`, `ridge_lasso`) card—plus all **5 Multi-CSV Composite Publication Figures**—was **actually executed** through PsychAI RA's own backend (`psychai.workbench`) using the sanitized CSV tables in `data/`.
- **New PsychAI RA Capability — Multi-CSV Composite Plotting (`DATA_PATHS`)**: Real journal figures combine outputs from multiple separate experiments (e.g., Study 1 Gemini + Study 2 Qwen2.5 + CARE-MAS + MODA v2 + LoRA SFT). In PsychAI RA **Step 2.2 Visualization Lab**, you can now toggle-select **multiple CSV files** simultaneously, which are injected into the Python sandbox as `DATA_PATHS` (`dict[filename -> filepath]`) to render 300-DPI multi-panel composite figures (`PNG + SVG + .py`).
- **100% Privacy-Safe**: Zero raw participant videos and zero PII; only anonymized participant-level and experiment-level CSV tables are included.

---

## Step 1: Download & Install PsychAI Research Assistant

1. Download **PsychAI Research Assistant (PsychAI RA)** from its official GitHub repository:
   - **[https://github.com/8n98324n/PsychAI_RA](https://github.com/8n98324n/PsychAI_RA)**
2. Install the shared `psychai` core library and launch PsychAI Research Assistant:
   - **Windows**: Double-click `PsychAI_RA.exe` or `Start_PsychAI_RA.bat`.
   - **macOS / Linux / Python**: Run `python run_psychai_ra.py` (opens `http://127.0.0.1:8769/?profile=psychai_ra`).

---

## Step 2: One-Click Import Tutorial 2 as an Independent Project

### Method A: One-Click Local Importer Script (Recommended)

Run the lightweight importer script inside this folder:
- **Windows**: Double-click `import_into_psychai.bat` (or run `python import_into_psychai.py --psychai-dir <your_PsychAI_RA_folder>`).
- **macOS / Linux**: Run `bash import_into_psychai.sh` (or `python3 import_into_psychai.py --psychai-dir <your_PsychAI_RA_folder>`).

Then open PsychAI Research Assistant (`http://127.0.0.1:8769/?profile=psychai_ra`) and select **`Tutorial 2: Multimodal LLMs for Psychological Small-Sample Learning (Psych-SSL V4)`** in the top project switcher!

### Method B: Direct JSON Import inside PsychAI RA UI

1. Launch PsychAI Research Assistant (`http://127.0.0.1:8769/?profile=psychai_ra`).
2. Click **`📂 Import JSON`** in the top bar and select [`project_state_tutorial2_complete.json`](./project_state_tutorial2_complete.json).
3. PsychAI RA registers it as an independent project (`tutorial_2_psych_ssl`) without overwriting your existing work.

---

## Included Live-Executed Analyses & Multi-CSV Composite Figures

| PsychAI RA Toolbox | Live-Executed Cards / Figures | Data Source (`data/`) |
| :--- | :--- | :--- |
| **🧠 Psychometrics** | `irr_alpha` (3 blinded human raters ICC / Cronbach $\alpha$), `efa_cfa` (ET1–ET4 construct structure), `psych_network` (8-node affective partial correlation network) | `study1_observer_composite_scores_clean.csv`, `study1_selfreport_clean.csv`, `study1_study2_merged_participant_level.csv` |
| **📊 Traditional Statistics** | 2×2 Condition ANOVA on Qwen2.5 Inspiration & Self-Sympathy, Three-Criterion Partial Correlations, Hierarchical Regression, Kruskal-Wallis Non-Parametric Test (with Bootstrap / Permutation / FDR) | `study1_study2_merged_participant_level.csv` |
| **🤖 Machine Learning** | 4-Class Random Forest, L2 Logistic Regression, RBF-SVM (5-Fold CV + 2D PCA Decision Boundaries + Calibration) & Ridge Regression | `study1_study2_merged_participant_level.csv` |
| **✨ Multimodal LLM Analysis** | Study 1 & 2 Modality Progression (Gemini 2.5 Flash & Local Qwen2.5-Omni-7B), Multi-Agent Evidence Integration (Agentic / CARE-MAS / MODA v2), Out-of-Fold LoRA SFT (78.0%), Study 3 & 4 Cross-Dataset Transfer & Frozen Head-FT | Frozen V4 prediction tables + verbatim prompts |
| **🎨 Step 2.2 Multi-CSV Visualization Lab** | **5 Multi-CSV Composite 300-DPI Publication Figures** (`PNG + SVG + reproducible .py`) combining up to 5 CSVs per figure via `DATA_PATHS` | All sanitized CSVs in `data/` |

For the step-by-step walkthrough and Multi-CSV plotting recipes, see [`docs/Tutorial2_Figure_and_Analysis_Guide_en.md`](./docs/Tutorial2_Figure_and_Analysis_Guide_en.md).
