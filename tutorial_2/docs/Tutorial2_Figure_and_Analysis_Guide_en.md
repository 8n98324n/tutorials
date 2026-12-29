# Tutorial 2: Live Data Analysis & Multi-CSV Composite Figure Guide (PsychAI Research Assistant)

This **100% English** guide walks through reproducing the statistical, psychometric, machine-learning, and multi-experiment composite figure workflows of our three-study **Psych-SSL V4** paper (*Addressing the Psychological Small-Sample Learning Problem with Multimodal Large Language Models*) directly inside **[PsychAI Research Assistant (PsychAI RA)](https://github.com/8n98324n/PsychAI_RA)**.

---

## 1. Install PsychAI Research Assistant & Import Tutorial 2

1. Download **PsychAI Research Assistant**: [https://github.com/8n98324n/PsychAI_RA](https://github.com/8n98324n/PsychAI_RA) (`PsychAI_RA.exe` / `Start_PsychAI_RA.bat` on Windows, or `python run_psychai_ra.py` on macOS/Linux → `http://127.0.0.1:8769/?profile=psychai_ra`).
2. Run `import_into_psychai.bat` (Windows) or `bash import_into_psychai.sh` (macOS/Linux) inside `tutorial_2/` — or click **`📂 Import JSON`** inside PsychAI RA and select `project_state_tutorial2_complete.json`.
3. Select **`Tutorial 2: Multimodal LLMs for Psychological Small-Sample Learning (Psych-SSL V4)`** in the top project switcher.

---

## 2. Step 2.1 · Live-Executed Analyses (Psychometrics, Statistics, ML & MLLM)

All single-analysis cards below were **genuinely executed** by PsychAI RA's backend engines (`psychai.workbench`) on the sanitized CSV tables in `tutorial_2/data/` (producing 22+ real 300-DPI PNG plots and APA 7 summaries):

- **🧠 Psychometrics (3 Live Cards)**:
  - `irr_alpha` on `study1_observer_composite_scores_clean.csv` (3 blinded human raters: Rater A, B, C → real ICC(A,k) & Cronbach $\alpha$ + rater correlation heatmap).
  - `efa_cfa` on `study1_selfreport_clean.csv` (`ET1_sympathy`, `ET2_inspired`, `ET3_admiration`, `ET4_awe` → KMO, scree plot & factor loadings).
  - `psych_network` on `study1_study2_merged_participant_level.csv` (8-node regularized partial correlation network across self-report, blinded observers, Gemini 2.5 Flash, and Qwen2.5-Omni-7B).
- **📊 Traditional Statistics (5 Live Cards + Bootstrap / Permutation / FDR)**:
  - 2×2 Condition ANOVA (`exp_condition` → `qwen_vatp_insp` and `exp_condition` → `self_sympathy`) with Q-Q / Levene diagnostics & 95% CI plots.
  - Three-Criterion Partial Correlations (`obs_av_ins`, `gem_vatp_insp`, `qwen_vatp_insp`, `self_inspired`).
  - Hierarchical Regression predicting `self_inspired` from Observer & MLLM cues.
  - Non-Parametric Kruskal-Wallis group test (`exp_condition` → `obs_av_ins`).
- **🤖 Machine Learning (4 Live Cards)**:
  - 4-Class `Random Forest`, `L2 Logistic Regression`, and `RBF-SVM` on `study1_study2_merged_participant_level.csv` (5-fold CV, 2D PCA decision boundaries, confusion matrices, calibration & SHAP).
  - `Ridge L2` regularized regression predicting continuous `self_inspired`.
- **✨ Multimodal LLM Analysis (4 Cards)**:
  - Study 1 & 2 Modality Progression (`Gemini 2.5 Flash` & local `Qwen2.5-Omni-7B`), Multi-Agent Evidence Integration (`Agentic` / `CARE-MAS` / `MODA v2`), Out-of-Fold `LoRA SFT` (`78.0%`), and Study 3–4 Cross-Dataset Transfer & Frozen `Head-FT` (`RLTD` / `MU3D` / `CH-SIMS-v2`) with verbatim English prompts.

---

## 3. Step 2.2 · Multi-CSV Composite Publication Figures (`DATA_PATHS`)

Real empirical papers rarely publish raw single-analysis plots—they synthesize outputs from **multiple separate CSV tables** into multi-panel composite figures. PsychAI RA's **Step 2.2 Visualization Lab** now supports **Multi-CSV Composite Plotting**:

1. Switch to **Step 2.2 Visualization (Interactive Plots)** in PsychAI RA.
2. Under **📂 Data Sources**, click **multiple CSV chips** to bind them simultaneously into the Python sandbox dictionary `DATA_PATHS` (`{ "filename.csv": "/path/to/filename.csv", ... }`).
3. Choose the **`Nature / NPG`** preset (pure white background, despine axes, 300-DPI PNG + vector SVG).
4. Inspect or re-run any of the **5 live-generated composite publication figures** stored directly inside this project (each includes its full reproducible Python code):

| Composite Figure | Combined CSV Tables (`DATA_PATHS`) | Key Result Visualized |
| :--- | :--- | :--- |
| **Composite Figure 1** | `study1_significance_frozen.csv`, `study2_classification_sig.csv`, `care_mas_summary.csv`, `moda_agent_v2_summary.csv`, `exp8a_lora_sft_summary.csv` | Study 1 (Gemini 2.5 Flash) vs. Study 2 (Qwen2.5-Omni-7B) modality progression & adaptation strategy hierarchy with 95% CIs |
| **Composite Figure 2** | `study2_validity_partial.csv`, `study2_shuffled_identity.csv`, `study1_asr_redaction_audit.csv` | Three-criterion partial correlations, 10k shuffled-identity Excess $\rho$, and Whisper ASR plot-keyword redaction audit |
| **Composite Figure 3** | `study1_labels_all_frozen.csv`, `study2_exp4_vat_physio_predictions.csv` | Side-by-side 4×4 confusion matrices computed directly from participant-level predictions (Gemini Agentic vs. Qwen2.5 V+A+T+Physio) |
| **Composite Figure 4** | `study3_classification_sig.csv`, `study3c_chsimsv2_bert_baseline.csv`, `study3a_rltd_ml_baselines.csv` | Cross-dataset zero-shot transfer across RLTD, MU3D, and CH-SIMS-v2 vs. supervised BERT small-sample learning curve ($n = 50 \to 2404$) |
| **Composite Figure 5** | `study4_brier_ece_10k_bootstrap.csv`, `study4_chsimsv2_continuous_10k_bootstrap.csv`, `study4_unified_3corpus_summary.csv` | Frozen MLLM representation probing (`H_eos` / `H_mean`) AUROC gains and Brier calibration error reduction across all 3 corpora |
