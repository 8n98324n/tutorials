<div align="right"><sub>Version: <b>v1.0.0</b> · Last Updated: <b>2026-12-28</b></sub></div>

<div align="center">

# Tutorial 2: Solving the Psychological Small-Sample Learning Problem (Psych-SSL) in PsychAI RA

**Data Analysis Reproduction Package (Traditional Statistics + Machine Learning + Multimodal LLMs)**

**English** | [繁體中文](./README.zh-TW.md) | [简体中文](./README.zh-CN.md)

</div>

---

## Overview

This directory is the standalone, privacy-safe **PsychAI Research Assistant (PsychAI RA)** reproduction package for the data analyses of our three-study Psych-SSL paper (*Addressing the Psychological Small-Sample Learning Problem with Multimodal Large Language Models: Measurement Safeguards, Cross-Model Replication, and Generalization Across Subtle States*).

- **Zero Re-Running Required**: All 18 completed data analyses—spanning **Traditional Statistics (5)**, **Machine Learning (5)**, and **Multimodal LLM Analysis (8)**—are pre-mounted inside [`project_state_tutorial2_complete.json`](./project_state_tutorial2_complete.json) with exact tool settings, model selections, verbatim prompts, sanitized data tables (`data/`), and publication figures (`psychai_outputs/figures/`).
- **100% Privacy-Safe**: Zero raw participant videos and zero PII; only anonymized summary tables and frozen predictions are included.

---

## Step 1: Download & Install PsychAI Research Assistant (PsychAI RA)

1. Go to the official repository and download **PsychAI Research Assistant (PsychAI RA)**:
   - GitHub: **[https://github.com/8n98324n/PsychAI_RA](https://github.com/8n98324n/PsychAI_RA)**
2. Install the shared `psychai` core library and launch PsychAI Research Assistant:
   - **Windows**: Double-click `PsychAI_RA.exe` or `Start_PsychAI_RA.bat`.
   - **macOS / Linux / Python**: Run `python run_psychai_ra.py` (opens `http://127.0.0.1:8769/?profile=psychai_ra`).
   - *(Note: Ensure `"data_analysis"` is enabled in your PsychAI RA `profile.json` to view Stage 4 data analysis cards.)*

---

## Step 2: One-Click Import Tutorial 2 into PsychAI Research Assistant

### Method A: One-Click Local Importer Script (Recommended — Imports Project + All Figures + Data Paths)

Run the lightweight importer script in this tutorial folder:
- **Windows**: Double-click `import_into_psychai.bat` (or run `python import_into_psychai.py --psychai-dir <your_PsychAI_RA_folder>`).
- **macOS / Linux**: Run `bash import_into_psychai.sh` (or `python3 import_into_psychai.py --psychai-dir <your_PsychAI_RA_folder>`).

Then open PsychAI Research Assistant (`http://127.0.0.1:8769/?profile=psychai_ra`) and select **`教学范例2：多模态大模型解决心理学小样本学习 (Psych-SSL V4)`** in the top project switcher!

### Method B: Direct JSON Import inside PsychAI Research Assistant UI

1. Launch PsychAI Research Assistant (`http://127.0.0.1:8769/?profile=psychai_ra`).
2. Click **`📂 Import JSON`** (`📂 匯入 JSON`) in the top bar and select [`project_state_tutorial2_complete.json`](./project_state_tutorial2_complete.json).
3. PsychAI RA automatically registers it as an independent project (`tutorial_2_psych_ssl`) without overwriting your existing work. *(Tip: To also display all local PNG figures, copy `psychai_outputs/figures/*.png` into `<PsychAI_RA>/projects/tutorial_2_psych_ssl/psychai_outputs/figures/` or use Method A.)*

---

## Included Analyses (18 Pre-Mounted Cards in Stage 4.1)

| Toolbox | # Cards | Included Paper Analyses (Studies 1–3) |
| :--- | :---: | :--- |
| **📊 Traditional Statistics** | **5** | Construct Validity 2×2 ANOVA (`study2_construct_anova.csv`), Three-Criterion Disentanglement Partial Correlations (`study2_validity_partial.csv`), McNemar Holm-FDR & 10k Shuffled-Identity Permutation, ASR Regularized $R^2$ Incremental Audit, Speaker-Clustered 10k Bootstrap & Brier/ECE Calibration across RLTD / MU3D / CH-SIMS-v2 |
| **🤖 Machine Learning** | **5** | Study 1 Multimodal Random Forest Baselines (Exp 10–13), Study 1 ASR TF-IDF + L2 LogReg Shortcut Audit, Study 3A/3B RLTD & MU3D Supervised ML Baselines, Study 3C CH-SIMS-v2 BERT-base-Chinese Small-Sample Learning Curve ($n = 50 \to 2404$), Frozen MLLM Representation Linear Probe (`H_eos` / `H_mean` + L2 / PCA32) |
| **✨ Multimodal LLM Analysis** | **8** | Study 1 Gemini 2.5 Flash Modality Progression (Exp 1–4), Study 2 Qwen2.5-Omni-7B Local RTX 5090 Replication + Verbalized Physio, CoT (Exp 5), Knowledge Injection (Exp 6), Few-Shot (Exp 7), Multi-Agent Evidence Integration (Agentic Exp 9 / CARE-MAS / MODA v2), Small-Sample LoRA SFT (Exp 8a: 78.0%), Study 3 Cross-Dataset Zero-Shot & Frozen Head-FT (RLTD / MU3D / CH-SIMS-v2) |
