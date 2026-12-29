# PsychAI Research Assistant Hands-On Tutorial (English): Reproducing the Multimodal LLM Psychological Small-Sample Learning Paper (Psych-SSL V4)

> **Tutorial Goal**: A step-by-step operational guide demonstrating how to use **PsychAI Research Assistant (PsychAI RA)** to reproduce 100% of the data analyses, statistical tests, validity safeguards, interpretability coding, and empirical publication figures from *Multimodal Large Language Models for Psychological Small-Sample Learning (Psych-SSL V4)*.  
> **Design Principles**:
> 1. Every step explicitly specifies **where to click in PsychAI RA**, **what to input (exact CSV tables, variables, parameters)**, and **what outputs to verify (exact statistics and tables)**;
> 2. **Clear separation between calculation workflows and paper figures**: Chapters 3–6 document the full psychometric, inferential statistical (ANOVA, GEE+Holm, partial correlations, hierarchical regression, nonparametric tests, validity safeguards), conventional ML baseline, and MLLM (Exp 1–15, Exp 8a LoRA vs. Exp 8b Head-FT, Study 3) calculations using exact numerical tables—without cluttering the guide with unrelated intermediate diagnostic plots;
> 3. **Chapter 7** presents all **6 empirical paper figures** (**Paper Figures 6, 7, 8, 9** and **Supplementary S1 / S3**), rendered in publication-ready **300-DPI English PNG + vector SVG** directly via PsychAI RA's **2.2 Visualization Lab** using Multi-CSV composite plotting (`DATA_PATHS`). *(Note: Paper Figures 1–5 are conceptual/architecture schematics rather than data plots.)*

---

## Chapter 0: Overview & 1-to-1 Paper Reproduction Map

| Paper Module | Paper Section & Figure | PsychAI RA Module | Core Input CSVs (`data/`) |
| :--- | :--- | :--- | :--- |
| **Human Rater Reliability & Construct Structure** | Method / Appendix E | 2.1 Psychometrics (ICC/α · EFA · Partial Network) | `study1_observer_composite_scores_clean.csv`, `study1_selfreport_clean.csv`, `study1_study2_merged_participant_level.csv` |
| **Study 1 All 15 Configs & GEE+Holm Paired Contrasts** | Section 3.1.1 · **Figure 6** | 2.1 Statistics + ML + LLM → 2.2 Viz Lab | `study1_significance_frozen.csv`, `study1_labels_all_frozen.csv` |
| **Study 1 Three-Criterion Validity Safeguards & ASR Audit** | Section 3.1.2 · **Supplementary S1** | 2.1 Statistics (Bootstrap + Permutation + FDR) → 2.2 Viz Lab | `study2_construct_anova.csv`, `study2_validity_partial.csv`, `study2_shuffled_identity.csv`, `study1_asr_redaction_audit.csv`, `study1_asr_regularized_r2_audit.csv` |
| **Study 1 Interpretability (26 Cues × Class $\chi^2$ Residuals)** | Section 3.1.3 · **Figure 7** | 2.1 Contingency Analysis → 2.2 Viz Lab | `exp4_feature_coding.csv`, `exp4_physio_direction_coding.csv`, `exp4_feature_importance_predicted.csv`, `exp4_feature_lift_predicted.csv` |
| **Study 2 Local Qwen2.5 Replication, Redacted Control & Dual FT (Exp 8a vs. 8b)** | Section 3.2 · **Figure 6 & Figure 8** | 2.1 LLM Analysis → 2.2 Viz Lab | `study2_classification_sig.csv`, `study2_gee_vs_exp3.csv`, `study2_holm_contrasts.csv`, `study2_redacted_audit.csv`, `exp8a_lora_sft_summary.csv`, `care_mas_summary.csv`, `moda_agent_v2_summary.csv` |
| **Study 3 Cross-Corpus Zero-Shot Generalization (RLTD / MU3D / CH-SIMS-v2)** | Section 3.3 · **Figure 9** | 2.1 LLM Analysis → 2.2 Viz Lab | `study3_classification_sig.csv`, `study3a_rltd_ml_baselines.csv`, `study3b_mu3d_speaker_clustered_ci.csv`, `study3c_chsimsv2_bert_baseline.csv`, `study3_mcnemar_contrasts.csv` |
| **Supplementary S3: Cross-Corpus Exp 8b Head-FT & Calibration** | Supplementary S3 · **Supp. Fig S2** | 2.1 LLM Analysis → 2.2 Viz Lab | `study4_brier_ece_10k_bootstrap.csv`, `study4_chsimsv2_continuous_10k_bootstrap.csv`, `study4_unified_3corpus_summary.csv` |

---

## Chapter 1: Installing, Launching & Importing into PsychAI Research Assistant

### 1.1 Download & Launch PsychAI RA
This tutorial directory (`tutorial_2/`) contains only **sanitized datasets, documentation, and 1-click import scripts**—not the software binary itself. First install **PsychAI Research Assistant** (Python 3.10+ with `numpy pandas scipy scikit-learn statsmodels matplotlib seaborn`).

Launching PsychAI RA opens the two-step workbench at `http://127.0.0.1:8769/?profile=psychai_ra`:
- Switch interface language anytime via the top-left **`繁中` / `简中` / `EN`** toggle.
- **1-Click Import of the Complete Project (Recommended)**:
  - Windows: double-click `import_into_psychai.bat`
  - macOS / Linux / WSL: run `python import_into_psychai.py`
  - Click **`Reload`** in the top toolbar and select `Tutorial 2: Multimodal LLMs for Psychological Small-Sample Learning (Psych-SSL V4)` in the project switcher.

---

## Chapter 2: Step 1 — Data Collection & Mounting (`Data Collection`)

**UI Path**: Click **`1. Data Collection`** → under **`Category 1: Self-Collected Data`**, enter the path to `tutorial_2/data/` and click **`Register Path`** → click **`Auto-Scan Data Manifest`** on the left.

All 32 sanitized CSV files in `data/` are linked automatically into Step 2 under four dataset bundles:
- **Participant-Level Merged Table (`T2_MERGED`)**: `study1_study2_merged_participant_level.csv` (N = 102; experimental conditions, self-reports, observer composites, Gemini & Qwen continuous ratings)
- **Study 1–2 Metrics & Audits (`T2_S1_S2`)**: `study1_significance_frozen.csv`, `study1_labels_all_frozen.csv`, `study2_classification_sig.csv`, `study2_construct_anova.csv`, `study2_gee_vs_exp3.csv`, `study2_holm_contrasts.csv`, `study2_validity_partial.csv`, `study2_shuffled_identity.csv`, `study1_asr_redaction_audit.csv`, `study2_redacted_audit.csv`, `exp8a_lora_sft_summary.csv`, `care_mas_summary.csv`, `moda_agent_v2_summary.csv`
- **Exp 4 Interpretability 26-Cue Coding (`T2_EXP4_CUES`)**: `exp4_feature_coding.csv`, `exp4_physio_direction_coding.csv`, `exp4_feature_importance_predicted.csv`, `exp4_feature_lift_predicted.csv`
- **Study 3 & Supp S3 Cross-Corpus Benchmarks (`T2_S3_S4`)**: `study3_classification_sig.csv`, `study3a_rltd_ml_baselines.csv`, `study3c_chsimsv2_bert_baseline.csv`, `study4_brier_ece_10k_bootstrap.csv`, `study4_unified_3corpus_summary.csv`

---

## Chapter 3: Step 2.1 (Part 1) — Psychometrics Validation (`Psychometrics`)

> **UI Path**: **`2. Analysis & Visualization` → `2.1 Data Analysis` → `Manual Analysis` → `Psychometrics`**.

### 3.1 Inter-Rater Reliability (`ICC(A,k)` & Cronbach's α)
- **Input**: Table `study1_observer_composite_scores_clean.csv`; module `Inter-Rater Reliability (ICC / Cronbach α)`; 4 blinded human raters across audiovisual/silent × INS/SYM.
- **Output (Summary Table)**:

| Construct / Condition | N × Raters | ICC(A,k) | Cronbach's α |
| :--- | :---: | :---: | :---: |
| `audiovisual · INS` | 101 × 4 | **0.8847** | **0.9074** |
| `audiovisual · SYM` | 100 × 4 | **0.9000** | **0.9204** |
| `silent · INS` | 100 × 4 | **0.8258** | **0.8398** |
| `silent · SYM` | 101 × 4 | **0.6485** | **0.7928** |

### 3.2 Exploratory / Confirmatory Factor Analysis (`EFA / CFA`)
- **Input**: Table `study1_selfreport_clean.csv`; items `ET1_sympathy`, `ET2_inspired`, `ET3_admiration`, `ET4_awe`, `ET5_moved` (2 factors).
- **Output (Summary Table)**: Clean two-factor separation into Inspiration (Factor 1) and Sympathy (Factor 2):
  - `ET1_sympathy`: F1 = -0.058 / **F2 = +0.976** ($h^2 = 0.955$) → Factor 2
  - `ET2_inspired`: **F1 = +0.909** / F2 = -0.102 ($h^2 = 0.836$) → Factor 1
  - `ET3_admiration`: **F1 = +0.904** / F2 = -0.118 ($h^2 = 0.830$) → Factor 1
  - `ET4_awe`: **F1 = +0.810** / F2 = +0.315 ($h^2 = 0.755$) → Factor 1

### 3.3 Psychometric Partial Correlation Network
- **Input**: Table `study1_study2_merged_participant_level.csv`; nodes `self_sympathy`, `self_inspired`, `gem_vatp_symp`, `gem_vatp_insp`, `qwen_vatp_symp`, `qwen_vatp_insp`.
- **Output (Node Centrality)**: `qwen_vatp_insp` (Strength = 1.333, EI = +1.064), `qwen_vatp_symp` (1.127, +1.026), `gem_vatp_symp` (1.100, +0.803), `self_sympathy` (1.003, +0.538).

---

## Chapter 4: Step 2.1 (Part 2) — Inferential Statistics & Validity Safeguards (`Statistics`)

> **UI Path**: Right panel → **`Statistics`**; enable robustness options **`Bootstrap` (5,000–10,000 resamples)**, **`Permutation Test`**, and **`FDR / Holm Correction`**.

### 4.1 Construct ANOVA, Criterion Correlation, Hierarchical Regression & Nonparametric Tests

| Analysis | Input CSV | Variables (Group / IV → DV) | Key Output (Part 2 Table) |
| :--- | :--- | :--- | :--- |
| **Construct ANOVA #1** | `study1_study2_merged_participant_level.csv` | Group = `exp_condition` → DV = `qwen_vatp_insp` | $F(3, 96) = 31.986, p < .0001, \eta^2 = 0.500$ (Levene $p = 0.091$) |
| **Manipulation Check ANOVA #2** | `study1_study2_merged_participant_level.csv` | Group = `exp_condition` → DV = `self_sympathy` | $F(3, 95) = 96.941, p < .0001, \eta^2 = 0.754$ |
| **Criterion Correlation + Bootstrap** | `study1_study2_merged_participant_level.csv` | IVs = `gem_vatp_insp`, `qwen_vatp_insp`, `gem_agentic_insp` → DV = `self_inspired` | `gem_vatp_insp`: $r = +.595, \rho = +.623$; `qwen_vatp_insp`: $r = +.586, \rho = +.574$; `gem_agentic_insp`: $r = +.558, \rho = +.541$ (all $p < .0001$) |
| **Incremental Validity (Hierarchical Reg.)** | `study1_study2_merged_participant_level.csv` | Block 1 = `qwen_vatp_insp`; Block 2 = `+ gem_vatp_insp` → DV = `self_inspired` | Step 1 $R^2 = 0.342$ → Step 2 $R^2 = 0.404$, **$\Delta R^2 = +0.063$** ($\Delta F(1,96) = 10.10, p = 0.0020$) |
| **Nonparametric Kruskal-Wallis** | `study1_labels_all_frozen.csv` | Group = `true` → DV = `symp` | $H(3) = 356.255, p < .0001, \varepsilon^2 = 0.358$ |

### 4.2 Within-Participant Paired Contrasts (Binomial GEE + Holm Step-Down · Section 3.1.1)
- **Input**: `study1_labels_all_frozen.csv`, `study2_gee_vs_exp3.csv`, `study2_holm_contrasts.csv`.
- **Output**:
  - **Exp 2 (V+A) → Exp 3 (V+A+T)**: $\Delta = +.14$ (95% CI $[+.05, +.24]$, 20 improved / 6 declined), $\text{OR} = 1.78, p = .005, \mathbf{p_{\text{Holm}} = .040}$ (the only modality increment surviving family-wise correction).
  - **Exp 3 → Exp 5 (CoT) / Exp 6 (KnowInj) / Exp 7 (FewShot) / Exp 8 (FT)**: $\text{OR} = 1.14–1.37$, $p_{\text{Holm}} = .35–1.00$ (non-significant).
  - **Exp 3 → Exp 9 (Agentic)**: 13 improved / 1 declined, $\text{OR} = 1.81$ (95% CI $[1.28, 2.55]$), $p < .001, \mathbf{p_{\text{Holm}} = .007}$ (the only adaptation strategy significantly outperforming Exp 3).
  - **Exp 1 (Vision) → Exp 9 (Agentic)**: $\Delta = +.41$ (43 improved / 4 declined), $\text{OR} = 6.06, p_{\text{Holm}} < .001$.

### 4.3 Three-Criterion Validity Safeguards & Shortcut Audits (Section 3.1.2 & Supplementary S1)
- **Input**: `study2_validity_partial.csv`, `study2_shuffled_identity.csv`, `study1_asr_redaction_audit.csv`, `study2_redacted_audit.csv`.
- **Output**:
  - **Four-condition-controlled partial Spearman $\rho$**: Gemini Exp 9 Agentic tracks blinded audiovisual human observers within the same video at $\rho = .640$ (Sympathy) and $\rho = .477$ (Inspiration).
  - **5,000–10,000-iteration Shuffled-Identity Permutation**: Excess $\Delta\rho = +.240$ (Sympathy) and $+.194$ (Inspiration), both $p < .001$.
  - **Whisper ASR Keyword-Redacted Control**: Study 2 local Qwen on silent video + plot-keyword-redacted transcripts (N = 102) remains significantly above chance (**41.0%**, $p = .00025$) while preserving within-video Inspiration tracking.

### 4.4 Interpretability: 26 Multimodal Cues × Class Associations (Section 3.1.3)
- **Input**: `exp4_feature_coding.csv` (5 textual + 8 nonverbal cues), `exp4_physio_direction_coding.csv` (13 directional physiological cues), `exp4_feature_importance_predicted.csv`, `exp4_feature_lift_predicted.csv`.
- **Output (corresponding to Paper Figure 7)**:
  - **Textual cues** cleanly separate classes: sadness/anger → Sympathy; pride/admiration → Inspiration; "moved/touched" → strongest marker of Elevation.
  - **Directional physiological cues** align systematically along the two appraisal axes: cheek warming & HRV increase concentrate in high-Sympathy classes (ELVT/SYMP), while forehead warming & HR increase concentrate in high-Inspiration classes (ELVT/INSP).

---

## Chapter 5: Step 2.1 (Part 3) — Conventional Machine Learning Baselines (`Machine Learning`)

> **UI Path**: Right panel → **`Machine Learning` → `Supervised Learning`** with **Stratified 5-Fold CV** (supports built-in **2×2 Dual-Continuous Median-Split to 4-Class** conversion).

- **Input**: Table `study1_study2_merged_participant_level.csv` (N = 103); features X = `obs_silent_sym`, `obs_silent_ins`, `qwen_vatp_symp`, `qwen_vatp_insp`; classification Y = `exp_condition`, regression Y = `self_inspired`.
- **Output (Out-of-Fold 5-Fold CV Table)**:

| Model | Task | Primary Out-of-Fold Metrics | Additional Metrics |
| :--- | :---: | :--- | :--- |
| **Random Forest** | 4-Class | Acc = **61.17%**, Macro-F1 = **0.6093** | $\kappa = 0.4793$, ECE = 0.0857, AUROC = 0.7737 |
| **SVM** | 4-Class | Acc = **61.17%**, Macro-F1 = 0.6050 | $\kappa = 0.4789$, ECE = 0.1059, AUROC = 0.7690 |
| **L2 Logistic Regression** | 4-Class | Acc = 52.43%, Macro-F1 = 0.5147 | $\kappa = 0.3644$, ECE = 0.1165, AUROC = **0.7915** |
| **Ridge L2 Regression** | Continuous | $R^2 = \mathbf{0.2989}$ ($r = 0.551$) | RMSE = 1.2325, MAE = 1.0057 |

*(Study 1 low-level multimodal Random Forest late-fusion baselines Exp 10–13 are reported in Section 6.1: 29.7%–39.8%.)*

---

## Chapter 6: Step 2.1 (Part 4) — MLLM Benchmark & Dual Fine-Tuning (`LLM Analysis`)

> **UI Path**: Right panel → **`LLM Analysis`** (configure models by Access Source: API / CLI / Local and License: Proprietary / Open-Weight; unsupported modalities such as physiology are automatically verbalized into structured text summaries).

### 6.1 Study 1 Complete 15-Configuration Results (`study1_significance_frozen.csv`)

| Exp | Configuration | Family | N | 4-Class Acc (95% CI) | Dim Acc | Macro-F1 | Cohen's κ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Exp 1** | Vision (Silent) | Modality Progression | 96 | 33.3% $[24.0\%, 42.7\%]$ | 57.8% | 0.242 | 0.091 |
| **Exp 2** | V+A (Vision + Audio Prosody) | Modality Progression | 100 | 49.0% $[39.0\%, 59.0\%]$ | 68.0% | 0.444 | 0.311 |
| **Exp 3** | V+A+T (Vision + Audio + Text) | Modality Progression | 100 | 63.0% $[54.0\%, 72.0\%]$ | 78.5% | 0.606 | 0.501 |
| **Exp 4** | V+A+T+P (+Verbalized Physio) | Modality Progression | 100 | 69.0% $[60.0\%, 78.0\%]$ | 83.5% | 0.689 | 0.587 |
| **Exp 5** | CoT (Chain-of-Thought) | Inference Prompting | 100 | 66.0% | 81.0% | 0.654 | 0.544 |
| **Exp 6** | KnowInj (Knowledge Injection) | Inference Prompting | 100 | 70.0% | 83.0% | 0.692 | 0.598 |
| **Exp 7** | FewShot (TF-IDF Retrieval) | Inference Prompting | 100 | 66.0% | 78.0% | 0.652 | 0.544 |
| **Exp 8** | FT (Gemini Fine-Tuning) | Parameter Adaptation | 100 | 66.0% | 80.0% | 0.654 | 0.544 |
| **Exp 9** | **Agentic (Multi-Agent Peak)** | **Multi-Agent** | **99** | **75.8%** | **87.4%** | **0.752** | **0.675** |
| **Exp 10–13** | RF-V / RF-VA / RF-VAT / RF-All | Conventional ML | 101–103 | 29.7% / 35.9% / 35.0% / 39.8% | 55.5%–59.7% | 0.27–0.38 | 0.06–0.20 |
| **Exp 14** | Human-V (Silent Observers) | Human Baseline | 100 | 31.0% ($p = .12$) | 54.0% | 0.300 | 0.080 |
| **Exp 15** | **Human-AVT (3-Rater Consensus)** | **Human Benchmark** | **100** | **73.0%** | **81.5%** | **0.700** | **0.640** |

### 6.2 Study 2 Local Open-Weight Qwen2.5-Omni-7B & Dual Fine-Tuning (Exp 8a vs. Exp 8b)
- **Zero-Shot Progression & 7B Prompting Ceiling**: Exp 1 Vision **29.4%** → Exp 2 V+A **56.0%** → Exp 4 V+A+T+P **57.0%**; complex prompting/agentic scaffolding stalls at **43.0%–48.0%** (CARE-MAS = 61.0%, MODA v2 = 67.0%).
- **Exp 8a (LoRA SFT, Architecture-Unchanged)**: 5-fold LoRA ($r=16, \alpha=32$, 37.9 min) reaches **78.0%** ($\Delta = +.300$ vs. Exp 3, $p = .0002$; Macro-F1 = **0.774**, $\kappa = 0.706$).
- **Exp 8b (Head-FT, Frozen-Backbone Linear Head)**: Detaches the 152k LM head and trains an L2 linear classifier on frozen final-layer hidden states ($d = 3,584$) in **~1 minute (~30× faster)**:
  - $H_{\text{eos}}$: **75.0%** ($\Delta = +.270, p = .0004$, Macro-AUC = **0.914**, ECE = **0.047**)
  - $H_{\text{mean}}$: **80.0%** ($\Delta = +.320, p = .0002$, Macro-AUC = **0.943**, ECE = **0.066**)—surpassing both Gemini Agentic (75.8%) and human consensus (73.0%).

### 6.3 Study 3 Cross-Corpus Zero-Shot Generalization & Supplementary S3 Head-FT
- **RLTD (N = 108 Courtroom Deception)**: Vision **46.6%** → V+A+T **66.0%** (matches 5-fold supervised text ML); CoT/KnowInj/Agentic drop to 59.8%–65.4%.
- **MU3D (N = 320, 80 Speakers)**: Veracity Vision **49.1%** → V+A+T **53.1%** (matches official human benchmark 51.8%); complex prompting drops to 50.3%–51.3%.
- **CH-SIMS-v2 (N = 228 Modality-Incongruent Chinese Subset)**: Vision **73.7%** → V+A+T **78.5%** (outperforms small-sample fine-tuned Chinese BERT); complex prompting drops to 66.4%–68.4%.
- **Supplementary S3 (5-Fold Cluster-Disjoint Exp 8b Head-FT)**: Consistently reduces Brier/ECE calibration error, rescues alignment-induced truth bias, and eliminates output refusals across all three corpora.

---

## Chapter 7: Step 2.2 — Reproducing All Paper Empirical Figures (`Visualization Lab`)

> **UI Path**: Click **`2.2 Visualization (Interactive Plots)`** → select the listed CSV chips under **`Data Sources`** (automatically bound into `DATA_PATHS` in the Python sandbox) → click **`Plot Now`** to export **300-DPI PNG + vector SVG + reproducible `.py` code**.

### 7.1 Paper Figure 6: Study 1 15-Config Progression (+ Study 2 Qwen Exp 8a/8b Overlay) & Exp 9 Confusion Matrix
- **Input CSVs (4)**: `study1_significance_frozen.csv`, `study2_classification_sig.csv`, `exp8a_lora_sft_summary.csv`, `study1_labels_all_frozen.csv`
- **Output**: `fig_20261229_111616_1.png` (+ `.svg`)

![Paper Figure 6 Study 1 15-Config Progression and Exp 9 Confusion Matrix](psychai_outputs/figures/fig_20261229_111616_1.png)

### 7.2 Paper Figure 7: Exp 4 Multimodal Cue–Class Associations & Chi-Square Residual Heatmap
- **Input CSVs (4)**: `exp4_feature_coding.csv`, `exp4_physio_direction_coding.csv`, `exp4_feature_importance_predicted.csv`, `exp4_feature_lift_predicted.csv`
- **Output**: `fig_20261229_111621_1.png` (+ `.svg`)

![Paper Figure 7 Exp 4 Cue-Class Associations and Chi-Square Residuals](psychai_outputs/figures/fig_20261229_111621_1.png)

### 7.3 Paper Figure 8: Study 1 (Gemini) vs. Study 2 (Qwen) Across 8 Matched Configurations
- **Input CSVs (2)**: `study1_significance_frozen.csv`, `study2_classification_sig.csv`
- **Output**: `fig_20261229_111625_1.png` (+ `.svg`)

![Paper Figure 8 Study 1 vs Study 2 Matched 8 Configurations](psychai_outputs/figures/fig_20261229_111625_1.png)

### 7.4 Paper Figure 9: Cross-Corpus Zero-Shot Accuracy (Study 1–2 Lines vs. Study 3 External Corpora Bars)
- **Input CSVs (3)**: `study1_significance_frozen.csv`, `study2_classification_sig.csv`, `study3_classification_sig.csv`
- **Output**: `fig_20261229_111629_1.png` (+ `.svg`)

![Paper Figure 9 Cross-Corpus Zero-Shot Accuracy Lines vs Bars](psychai_outputs/figures/fig_20261229_111629_1.png)

### 7.5 Supplementary S1: Three-Criterion Disentanglement, 10k Shuffled-Identity Permutation & ASR Redaction Audit
- **Input CSVs (3)**: `study2_validity_partial.csv`, `study2_shuffled_identity.csv`, `study1_asr_redaction_audit.csv`
- **Output**: `fig_20261229_094931_1.png` (+ `.svg`)

![Supplementary S1 Validity Safeguards and ASR Redaction Audit](psychai_outputs/figures/fig_20261229_094931_1.png)

### 7.6 Supplementary S3 (Exp 8b Head-FT): Frozen Representation Probing & Calibration Gains Across 3 Corpora
- **Input CSVs (3)**: `study4_brier_ece_10k_bootstrap.csv`, `study4_chsimsv2_continuous_10k_bootstrap.csv`, `study4_unified_3corpus_summary.csv`
- **Output**: `fig_20261229_094939_1.png` (+ `.svg`)

![Supplementary S3 Exp 8b Head-FT Cross-Corpus Calibration Gains](psychai_outputs/figures/fig_20261229_094939_1.png)

---

## Chapter 8: Reproduction Checklist

- [ ] **Step 1**: Mount `tutorial_2/data/` and confirm all 4 dataset bundles (32 CSVs) are linked to Step 2.
- [ ] **Step 2.1 (Calculations)**: Verify human rater ICC ≥ 0.88, EFA 2-factor loadings, 2×2 ANOVA, GEE+Holm contrasts (Exp 2→3 $p_{\text{Holm}} = .040$; Exp 3→9 $p_{\text{Holm}} = .007$), validity safeguards, Exp 1–15 metrics, Exp 8a LoRA (78.0%) vs. Exp 8b Head-FT (80.0%), and Study 3 cross-corpus benchmarks.
- [ ] **Step 2.2 (Paper Figures)**: Verify all **6 English 300-DPI publication figures** (**Paper Figures 6–9 + Supp S1 / S2**) in the Visualization Lab gallery (PNG + SVG).
