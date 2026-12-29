# PsychAI Research Assistant 實戰教程（繁體中文版）：完整復現多模態大模型心理小樣本學習論文（Psych-SSL V4）

> **教程目標**：手把手演示如何使用 **PsychAI Research Assistant（PsychAI RA）**，100% 完整復現論文 *Multimodal Large Language Models for Psychological Small-Sample Learning (Psych-SSL V4)* 中的**全部資料分析、統計檢定、效度防線、可解釋性編碼與實證結果圖**。  
> **編排原則**：
> 1. 每一步均明確寫清**「工具操作路徑」**、**「輸入什麼（資料表、欄位、引數）」**與**「輸出什麼（精確統計量與結果表）」**；
> 2. **嚴格區分「計算與檢定過程」與「論文正式配圖」**：第 3–6 章涵蓋論文全部心理測量、傳統統計（ANOVA / GEE+Holm / 偏相關 / 階層迴歸 / 非引數 / 效度防線）、機器學習基線、大模型 15 配置與雙微調（Exp 8a LoRA vs. Exp 8b Head-FT）的計算過程，僅列出清晰表格與數值，**不嵌入與論文無關的中間診斷圖**；
> 3. **第 7 章集中呈現論文全部實證結果圖**（Paper **Figure 6、Figure 7、Figure 8、Figure 9** + **Supplementary S1 / S3**，全英文 300-DPI PNG + 向量 SVG，均由 PsychAI RA 的 **2.2 視覺化實驗室** 透過多 CSV 彙總真實生成；注：論文 Figure 1–5 為實驗設計與架構示意圖，不屬於資料繪圖）。

---

## 第 0 章：教程總覽與論文 1-to-1 復現對照表

| 論文模組 | 論文對應章節與圖表 | PsychAI RA 工具模組 | 核心輸入資料表（`data/`） |
| :--- | :--- | :--- | :--- |
| **人類評分者信度與構念結構** | Method / Appendix E | 2.1 心理測量工具箱（ICC/α · EFA · 偏相關網路） | `study1_observer_composite_scores_clean.csv`、`study1_selfreport_clean.csv`、`study1_study2_merged_participant_level.csv` |
| **Study 1 全 15 配置預測與 GEE+Holm 配對檢定** | Section 3.1.1 · **Figure 6** | 2.1 傳統統計 + 機器學習 + 大模型工具箱 → 2.2 組合出圖 | `study1_significance_frozen.csv`、`study1_labels_all_frozen.csv` |
| **Study 1 三重效度防線（2×2 ANOVA / 偏 Spearman / 置換檢定 / Whisper ASR 遮罩）** | Section 3.1.2 · **Supplementary S1** | 2.1 傳統統計（Bootstrap + Permutation + FDR）→ 2.2 組合出圖 | `study2_construct_anova.csv`、`study2_validity_partial.csv`、`study2_shuffled_identity.csv`、`study1_asr_redaction_audit.csv`、`study1_asr_regularized_r2_audit.csv` |
| **Study 1 解釋可解釋性（26 線索 × 類別關聯與 $\chi^2$ 殘差）** | Section 3.1.3 · **Figure 7** | 2.1 統計交叉表 + 2.2 多 CSV 組合出圖 | `exp4_feature_coding.csv`、`exp4_physio_direction_coding.csv`、`exp4_feature_importance_predicted.csv`、`exp4_feature_lift_predicted.csv` |
| **Study 2 開源模型 Qwen2.5 復現、遮罩控制與雙微調（Exp 8a LoRA vs. Exp 8b Head-FT）** | Section 3.2 · **Figure 6 & Figure 8** | 2.1 大模型工具箱 + 2.2 多 CSV 組合出圖 | `study2_classification_sig.csv`、`study2_gee_vs_exp3.csv`、`study2_holm_contrasts.csv`、`study2_redacted_audit.csv`、`exp8a_lora_sft_summary.csv`、`care_mas_summary.csv`、`moda_agent_v2_summary.csv` |
| **Study 3 跨語料庫 6 配置零樣本泛化（RLTD / MU3D / CH-SIMS-v2）** | Section 3.3 · **Figure 9** | 2.1 大模型工具箱 + 2.2 多 CSV 組合出圖 | `study3_classification_sig.csv`、`study3a_rltd_ml_baselines.csv`、`study3b_mu3d_speaker_clustered_ci.csv`、`study3c_chsimsv2_bert_baseline.csv`、`study3_mcnemar_contrasts.csv` |
| **Supplementary S3：跨語料庫 Exp 8b Head-FT 探針與機率校準** | Supplementary S3 · **Supp. Fig S2** | 2.1 大模型工具箱 + 2.2 多 CSV 組合出圖 | `study4_brier_ece_10k_bootstrap.csv`、`study4_chsimsv2_continuous_10k_bootstrap.csv`、`study4_unified_3corpus_summary.csv` |

---

## 第 1 章：安裝、啟動與一鍵匯入工程

### 1.1 下載與啟動 PsychAI Research Assistant
本目錄（`tutorial_2/`）僅包含**脫敏資料集、教程檔案與一鍵匯入指令碼**，不包含軟體本體。請先安裝 **PsychAI Research Assistant**（Python 3.10+，需安裝 `numpy pandas scipy scikit-learn statsmodels matplotlib seaborn`）。

啟動後瀏覽器會自動開啟 `http://127.0.0.1:8769/?profile=psychai_ra`：
- 點選左上角 **`简中` / `繁中` / `EN`** 可自由切換介面語言。
- **一鍵匯入完整復現工程（推薦）**：
  - Windows：雙擊執行 `import_into_psychai.bat`
  - macOS / Linux / WSL：執行 `python import_into_psychai.py`
  - 匯入完成後點選工具頂部 **「過載 (Reload)」**，即可在專案下拉框選擇 `Tutorial 2: Multimodal LLMs for Psychological Small-Sample Learning (Psych-SSL V4)`。

---

## 第 2 章：步驟 1 —— 資料收集與匯入（Data Collection）

**工具操作路徑**：點選頂部 **「1. 資料收集（Data Collection）」** → 右側 **「第一類：實驗自收資料」** 輸入 `tutorial_2/data/` 路徑並點選 **「登記路徑（Register Path）」** → 點選左側 **「自動掃描生成資料清單（Auto-Scan Data Manifest）」**。

匯入後 `data/` 目錄下全部 25+ 張脫敏 CSV 資料表會自動聯動至步驟 2，核心分組如下：
- **被試級合併表**：`study1_study2_merged_participant_level.csv`（N = 102，含四組實驗標籤、自評、人類評分者、Gemini 與 Qwen 連續評分）
- **心理測量原始表**：`study1_observer_composite_scores_clean.csv`、`study1_selfreport_clean.csv`
- **Study 1 & 2 實驗與審計表**：`study1_significance_frozen.csv`、`study1_labels_all_frozen.csv`、`study2_classification_sig.csv`、`study2_construct_anova.csv`、`study2_gee_vs_exp3.csv`、`study2_holm_contrasts.csv`、`study2_validity_partial.csv`、`study2_shuffled_identity.csv`、`study1_asr_redaction_audit.csv`、`study2_redacted_audit.csv`、`exp8a_lora_sft_summary.csv`、`care_mas_summary.csv`、`moda_agent_v2_summary.csv`
- **Study 1 解釋可解釋性 26 線索編碼表**：`exp4_feature_coding.csv`、`exp4_physio_direction_coding.csv`、`exp4_feature_importance_predicted.csv`、`exp4_feature_lift_predicted.csv`
- **Study 3 & Supplementary S3 跨語料庫表**：`study3_classification_sig.csv`、`study3a_rltd_ml_baselines.csv`、`study3c_chsimsv2_bert_baseline.csv`、`study4_brier_ece_10k_bootstrap.csv`、`study4_unified_3corpus_summary.csv`

---

## 第 3 章：步驟 2.1（一）—— 心理測量檢定過程（Psychometrics）

> **操作路徑**：**「2. 資料分析與視覺化」→「2.1 資料分析」→ 右側「手動分析（Manual Analysis）」→「心理測量（Psychometrics）」**。

### 3.1 人類評分者間信度（ICC(A,k) & Cronbach's α）
- **輸入（Input）**：表 `study1_observer_composite_scores_clean.csv`，勾選 `評分者間信度（ICC / Cronbach α）`，選擇 4 組盲評評分者矩陣。
- **輸出（Output · 統計表）**：

| 構念與條件 | 樣本 × 評分者 | ICC(A,k) | Cronbach's α |
| :--- | :---: | :---: | :---: |
| `audiovisual · INS`（音影片·啟發） | 101 × 4 | **0.8847** | **0.9074** |
| `audiovisual · SYM`（音影片·同情） | 100 × 4 | **0.9000** | **0.9204** |
| `silent · INS`（靜音·啟發） | 100 × 4 | **0.8258** | **0.8398** |
| `silent · SYM`（靜音·同情） | 101 × 4 | **0.6485** | **0.7928** |

### 3.2 被試自評二維構念因子分析（EFA / CFA）
- **輸入（Input）**：表 `study1_selfreport_clean.csv`，勾選 `探索性 / 驗證性因子分析（EFA / CFA）`，題項為 `ET1_sympathy`、`ET2_inspired`、`ET3_admiration`、`ET4_awe`、`ET5_moved`（提取 2 因子）。
- **輸出（Output · 統計表）**：清晰分離為「啟發/崇高感（Factor 1）」與「同情（Factor 2）」：
  - `ET1_sympathy`：F1 = -0.058 / **F2 = +0.976** ($h^2 = 0.955$) → Factor 2
  - `ET2_inspired`：**F1 = +0.909** / F2 = -0.102 ($h^2 = 0.836$) → Factor 1
  - `ET3_admiration`：**F1 = +0.904** / F2 = -0.118 ($h^2 = 0.830$) → Factor 1
  - `ET4_awe`：**F1 = +0.810** / F2 = +0.315 ($h^2 = 0.755$) → Factor 1

### 3.3 心理測量偏相關網路（Psychometric Partial Correlation Network）
- **輸入（Input）**：表 `study1_study2_merged_participant_level.csv`，節點為 `self_sympathy`、`self_inspired`、`gem_vatp_symp`、`gem_vatp_insp`、`qwen_vatp_symp`、`qwen_vatp_insp`。
- **輸出（Output · 中心性表）**：`qwen_vatp_insp`（Strength = 1.333, EI = +1.064）、`qwen_vatp_symp`（1.127, +1.026）、`gem_vatp_symp`（1.100, +0.803）、`self_sympathy`（1.003, +0.538）。

---

## 第 4 章：步驟 2.1（二）—— 傳統統計檢定與效度防線過程（Statistics）

> **操作路徑**：右側切換至 **「統計分析（Statistics）」**，勾選底部穩健性選項：**Bootstrap（5,000–10,000 次）**、**Permutation Test（5,000–10,000 次）** 與 **FDR / Holm 多重校正**。

### 4.1 構念效度 ANOVA、效標效度相關、階層迴歸與非引數檢定

| 分析專案 | 輸入資料表 | 輸入變數（Group / IV → DV） | 核心輸出結果（Part 2 統計表） |
| :--- | :--- | :--- | :--- |
| **構念效度 ANOVA #1** | `study1_study2_merged_participant_level.csv` | Group = `exp_condition` → DV = `qwen_vatp_insp` | $F(3, 96) = 31.986, p < .0001, \eta^2 = 0.500$（Levene $p = 0.091$） |
| **操縱檢定 ANOVA #2** | `study1_study2_merged_participant_level.csv` | Group = `exp_condition` → DV = `self_sympathy` | $F(3, 95) = 96.941, p < .0001, \eta^2 = 0.754$ |
| **效標效度相關 + Bootstrap** | `study1_study2_merged_participant_level.csv` | IVs = `gem_vatp_insp`, `qwen_vatp_insp`, `gem_agentic_insp` → DV = `self_inspired` | `gem_vatp_insp`：$r = +.595, \rho = +.623$；`qwen_vatp_insp`：$r = +.586, \rho = +.574$；`gem_agentic_insp`：$r = +.558, \rho = +.541$（均 $p < .0001$） |
| **跨模型增量效度（階層迴歸）** | `study1_study2_merged_participant_level.csv` | Block 1 = `qwen_vatp_insp`；Block 2 = `+ gem_vatp_insp` → DV = `self_inspired` | Step 1 $R^2 = 0.342$ → Step 2 $R^2 = 0.404$，**$\Delta R^2 = +0.063$** ($\Delta F(1,96) = 10.10, p = 0.0020$) |
| **非引數組間檢定（Kruskal-Wallis）** | `study1_labels_all_frozen.csv` | Group = `true` → DV = `symp` | $H(3) = 356.255, p < .0001, \varepsilon^2 = 0.358$ |

### 4.2 論文核心配對對比（群體平均二項式 GEE + Holm 逐步校正 · Section 3.1.1）
- **輸入（Input）**：`study1_labels_all_frozen.csv`（被試內配對預測結果）與 `study2_gee_vs_exp3.csv` / `study2_holm_contrasts.csv`。
- **輸出（Output · 關鍵配對檢定結果）**：
  - **Exp 2 (V+A) → Exp 3 (V+A+T)**：$\Delta = +.14$（95% CI $[+.05, +.24]$，20 升 6 降），$\text{OR} = 1.78, p = .005, \mathbf{p_{\text{Holm}} = .040}$（唯一透過家族錯誤率校正的模態增量）。
  - **Exp 3 → Exp 5 (CoT) / Exp 6 (KnowInj) / Exp 7 (FewShot) / Exp 8 (FT)**：$\text{OR} = 1.14 / 1.37 / 1.14 / 1.14$，$p_{\text{Holm}} = 1.00 / .35 / 1.00 / 1.00$（均未達顯著）。
  - **Exp 3 → Exp 9 (Agentic)**：13 升 1 降，$\text{OR} = 1.81$（95% CI $[1.28, 2.55]$），$p < .001, \mathbf{p_{\text{Holm}} = .007}$（唯一顯著超越 Exp 3 的調適策略）。
  - **Exp 1 (Vision) → Exp 9 (Agentic)**：$\Delta = +.41$（43 升 4 降），$\text{OR} = 6.06, p_{\text{Holm}} < .001$。

### 4.3 三重效度防線與捷徑審計（Section 3.1.2 & Supplementary S1）
- **輸入（Input）**：`study2_validity_partial.csv`、`study2_shuffled_identity.csv`、`study1_asr_redaction_audit.csv`、`study2_redacted_audit.csv`。
- **輸出（Output · 核心防線指標）**：
  - **四組控制偏 Spearman 相關（排除組別效應）**：Gemini Exp 9 Agentic 對盲評人類評分者的組內偏相關 $\rho = .640$（Sympathy）與 $\rho = .477$（Inspiration）。
  - **5,000–10,000 次組內打亂身份置換檢定**：超額相關 $\Delta\rho = +.240$（Sympathy）與 $\Delta\rho = +.194$（Inspiration），均 $p < .001$，證明模型追蹤的是同一影片內的個體情緒差異而非影片標籤。
  - **Whisper ASR 劇情關鍵詞遮罩審計**：Study 2 本地 Qwen 在「靜音影片 + 遮罩劇情關鍵詞轉寫」（N = 102）下仍顯著高於隨機水平（Acc = **41.0%**, $p = .00025$），且保留對被試自評與人類評分者的組內 Inspiration 追蹤。

### 4.4 解釋可解釋性：26 項多模態線索 × 類別關聯分析（Section 3.1.3）
- **輸入（Input）**：`exp4_feature_coding.csv`（N = 100，5 項文字線索 + 8 項非語言線索）、`exp4_physio_direction_coding.csv`（13 項方向性生理線索：臉頰/額頭/鼻周溫升溫降、心率、HRV）、`exp4_feature_importance_predicted.csv`、`exp4_feature_lift_predicted.csv`。
- **輸出（Output · 核心發現，對應第 7 章 Paper Figure 7）**：
  - **語言線索**區分度最清晰：悲傷/憤怒指向 Sympathy，讚美/興奮指向 Inspiration，“感動/觸動（moved/touched）”為 Elevation 最強標誌；
  - **方向性生理線索**沿雙評估軸系統對齊：臉頰升溫與 HRV 上升集中出現於高同情組（ELVT / SYMP），額頭升溫與心率上升集中出現於高啟發組（ELVT / INSP）。

---

## 第 5 章：步驟 2.1（三）—— 傳統機器學習基線計算過程（Machine Learning）

> **操作路徑**：右側切換至 **「機器學習（Machine Learning）」→「監督式機器學習（Supervised Learning）」**，交叉驗證統一設為 **Stratified 5-Fold CV**（支援「2×2 雙連續評分按中位數轉四分類」）。

- **輸入（Input）**：表 `study1_study2_merged_participant_level.csv`（N = 103），特徵 X = `obs_silent_sym`、`obs_silent_ins`、`qwen_vatp_symp`、`qwen_vatp_insp`；分類任務 Y = `exp_condition`，迴歸任務 Y = `self_inspired`。
- **輸出（Output · 5 折折外評估表）**：

| 模型 | 任務型別 | Out-of-Fold 核心指標 | 補充指標 |
| :--- | :---: | :--- | :--- |
| **隨機森林（Random Forest）** | 四分類 | Acc = **61.17%**, Macro-F1 = **0.6093** | $\kappa = 0.4793$, ECE = 0.0857, AUROC = 0.7737 |
| **支援向量機（SVM）** | 四分類 | Acc = **61.17%**, Macro-F1 = 0.6050 | $\kappa = 0.4789$, ECE = 0.1059, AUROC = 0.7690 |
| **L2 邏輯迴歸（LogReg）** | 四分類 | Acc = 52.43%, Macro-F1 = 0.5147 | $\kappa = 0.3644$, ECE = 0.1165, AUROC = **0.7915** |
| **嶺迴歸（Ridge L2）** | 連續迴歸 | $R^2 = \mathbf{0.2989}$ ($r = 0.551$) | RMSE = 1.2325, MAE = 1.0057 |

*(注：論文 Study 1 中基於原始多模態低階特徵晚融合的隨機森林基線 Exp 10–13 詳見第 6.1 節總表，四分類準確率僅 29.7%–39.8%，顯著低於 MLLM。)*

---

## 第 6 章：步驟 2.1（四）—— 大模型實驗全配置彙總（LLM Analysis）

> **操作路徑**：右側切換至 **「大模型分析（LLM Analysis）」**，按操作來源（API / CLI / 本地）與授權型別（商業專有 / 開源）配置模型與模態路由。

### 6.1 Study 1 全部 15 配置完整對照表（`study1_significance_frozen.csv`）

| 配置編號 | 策略名稱 | 類別 | N | 四分類準確率 (95% CI) | 二維平均準確率 | Macro-F1 | Cohen's κ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Exp 1** | Vision（靜音視覺） | MLLM 模態漸進 | 96 | 33.3% $[24.0\%, 42.7\%]$ | 57.8% | 0.242 | 0.091 |
| **Exp 2** | V+A（視覺+音訊韻律） | MLLM 模態漸進 | 100 | 49.0% $[39.0\%, 59.0\%]$ | 68.0% | 0.444 | 0.311 |
| **Exp 3** | V+A+T（視覺+音訊+文字） | MLLM 模態漸進 | 100 | 63.0% $[54.0\%, 72.0\%]$ | 78.5% | 0.606 | 0.501 |
| **Exp 4** | V+A+T+P（+文字化生理） | MLLM 模態漸進 | 100 | 69.0% $[60.0\%, 78.0\%]$ | 83.5% | 0.689 | 0.587 |
| **Exp 5** | CoT（思維鏈） | 推論期提示策略 | 100 | 66.0% | 81.0% | 0.654 | 0.544 |
| **Exp 6** | KnowInj（心理學知識注入） | 推論期提示策略 | 100 | 70.0% | 83.0% | 0.692 | 0.598 |
| **Exp 7** | FewShot（TF-IDF 少樣本） | 推論期提示策略 | 100 | 66.0% | 78.0% | 0.652 | 0.544 |
| **Exp 8** | FT（Gemini 監督微調） | 引數微調 | 100 | 66.0% | 80.0% | 0.654 | 0.544 |
| **Exp 9** | **Agentic（多智慧體綜合）** | **多智慧體峰值** | **99** | **75.8%** | **87.4%** | **0.752** | **0.675** |
| **Exp 10–13** | RF-V / RF-VA / RF-VAT / RF-All | 傳統隨機森林晚融合 | 101–103 | 29.7% / 35.9% / 35.0% / 39.8% | 55.5%–59.7% | 0.27–0.38 | 0.06–0.20 |
| **Exp 14** | Human-V（盲評人類靜音） | 人類基線 | 100 | 31.0% ($p = .12$) | 54.0% | 0.300 | 0.08 |
| **Exp 15** | **Human-AVT（三評委音影片共識）** | **人類共識基線** | **100** | **73.0%** | **81.5%** | **0.700** | **0.64** |

### 6.2 Study 2 開源 Qwen2.5-Omni-7B 復現與雙微調方案對照（Exp 8a LoRA vs. Exp 8b Head-FT）
- **輸入（Input）**：`study2_classification_sig.csv`、`exp8a_lora_sft_summary.csv`、`care_mas_summary.csv`、`moda_agent_v2_summary.csv`（同一 N = 100 被試，5 折分層交叉驗證）。
- **輸出（Output · 核心對比）**：
  - **Zero-Shot 模態漸進與 7B 提示上限**：Exp 1 Vision **29.4%** → Exp 2 V+A **56.0%** → Exp 4 V+A+T+P **57.0%**；但複雜提示與多智慧體（Exp 5–7/9）停滯於 **43.0%–48.0%**（CARE-MAS 改善至 61.0%，MODA v2 達 67.0%）。
  - **Exp 8a（LoRA SFT，不改架構）**：保留 152k LM Head 訓練 LoRA（$r=16, \alpha=32$，5 折耗時 37.9 分鐘）→ 四分類準確率 **78.0%**（$\Delta = +.300$ vs. Exp 3, $p = .0002$；Macro-F1 = **0.774**, $\kappa = 0.706$）。
  - **Exp 8b（Head-FT，凍結骨幹替換線性分類頭）**：卸除 152k LM Head，直接於凍結末層 Thinker 隱狀態（$d = 3,584$）訓練 L2 分類頭（耗時僅約 **1 分鐘**，提速 ~30×）：
    - $H_{\text{eos}}$ 池化：**75.0%**（$\Delta = +.270, p = .0004$，Macro-AUC = **0.914**, ECE = **0.047**）
    - $H_{\text{mean}}$ 池化：**80.0%**（$\Delta = +.320, p = .0002$，Macro-AUC = **0.943**, ECE = **0.066**）——超越商業 Gemini Agentic（75.8%）與人類共識（73.0%）。

### 6.3 Study 3 跨語料庫零樣本泛化與 Supplementary S3 跨語料庫 Head-FT
- **輸入（Input）**：`study3_classification_sig.csv`、`study3a_rltd_ml_baselines.csv`、`study3c_chsimsv2_bert_baseline.csv`、`study4_brier_ece_10k_bootstrap.csv`、`study4_unified_3corpus_summary.csv`。
- **輸出（Output · 跨語料庫核心指標）**：
  - **RLTD（N = 108 法庭欺騙）**：Vision **46.6%** → V+A+T **66.0%**（追平 5 折監督文字 ML 基線），CoT / KnowInj / Agentic 回落至 59.8%–65.4%。
  - **MU3D（N = 320 實驗室欺騙，80 名說話者）**：Veracity Vision **49.1%** → V+A+T **53.1%**（追平官方人類基線 51.8%），CoT / KnowInj / Agentic 回落至 50.3%–51.3%。
  - **CH-SIMS-v2（N = 228 模態不一致中文情感）**：Vision **73.7%** → V+A+T **78.5%**（超越小樣本微調中文 BERT），CoT / KnowInj / Agentic 下降至 66.4%–68.4%。
  - **Supplementary S3（跨語料庫 5-Fold Cluster-Disjoint Exp 8b Head-FT）**：在全部 3 個外部語料庫上均顯著降低 Brier / ECE 機率校準誤差、消除對齊引發的拒答並挽回真話偏置。

---

## 第 7 章：步驟 2.2 —— 復現論文全部實證結果圖（多 CSV 組合出圖實驗室）

> **通用操作路徑**：點選子標籤 **「2.2 視覺化（Visualization / Interactive Plots）」** → 在右側 **「資料來源（Data Sources）」** 勾選對應多個 CSV（系統自動注入 `DATA_PATHS` 字典）→ 點選 **「即時出圖（Plot Now）」**，同步匯出 **300-DPI PNG + 向量 SVG + 可復現 `.py` 指令碼**。

---

### 7.1 Paper Figure 6：Study 1 全 15 配置進展（疊加 Study 2 Qwen Exp 8a/8b）與峰值混淆矩陣
- **勾選輸入 CSV（4 個）**：`study1_significance_frozen.csv`、`study2_classification_sig.csv`、`exp8a_lora_sft_summary.csv`、`study1_labels_all_frozen.csv`
- **輸出成圖**：`fig_20261229_111616_1.png`（及 `.svg`）

![Paper Figure 6 Study 1 15-Config Progression and Exp 9 Confusion Matrix](psychai_outputs/figures/fig_20261229_111616_1.png)

---

### 7.2 Paper Figure 7：Exp 4（V+A+T+P）解釋中 26 項多模態線索 × 類別關聯與 $\chi^2$ 殘差富集熱圖
- **勾選輸入 CSV（4 個）**：`exp4_feature_coding.csv`、`exp4_physio_direction_coding.csv`、`exp4_feature_importance_predicted.csv`、`exp4_feature_lift_predicted.csv`
- **輸出成圖**：`fig_20261229_111621_1.png`（及 `.svg`）

![Paper Figure 7 Exp 4 Cue-Class Associations and Chi-Square Residuals](psychai_outputs/figures/fig_20261229_111621_1.png)

---

### 7.3 Paper Figure 8：Study 1（Gemini）vs. Study 2（Qwen）8 組匹配配置對照（四分類 & 二維準確率）
- **勾選輸入 CSV（2 個）**：`study1_significance_frozen.csv`、`study2_classification_sig.csv`
- **輸出成圖**：`fig_20261229_111625_1.png`（及 `.svg`）

![Paper Figure 8 Study 1 vs Study 2 Matched 8 Configurations](psychai_outputs/figures/fig_20261229_111625_1.png)

---

### 7.4 Paper Figure 9：跨語料庫零樣本準確率（Study 1–2 折線 vs. Study 3 RLTD / MU3D / CH-SIMS-v2 分組柱狀圖）
- **勾選輸入 CSV（3 個）**：`study1_significance_frozen.csv`、`study2_classification_sig.csv`、`study3_classification_sig.csv`
- **輸出成圖**：`fig_20261229_111629_1.png`（及 `.svg`）

![Paper Figure 9 Cross-Corpus Zero-Shot Accuracy Lines vs Bars](psychai_outputs/figures/fig_20261229_111629_1.png)

---

### 7.5 Supplementary S1：三重效度防線、10k 打亂身份置換檢定與 ASR 遮罩審計
- **勾選輸入 CSV（3 個）**：`study2_validity_partial.csv`、`study2_shuffled_identity.csv`、`study1_asr_redaction_audit.csv`
- **輸出成圖**：`fig_20261229_094931_1.png`（及 `.svg`）

![Supplementary S1 Validity Safeguards and ASR Redaction Audit](psychai_outputs/figures/fig_20261229_094931_1.png)

---

### 7.6 Supplementary S3（Exp 8b Head-FT）：三語料庫凍結表徵探針與校準誤差改善（10k Cluster Bootstrap）
- **勾選輸入 CSV（3 個）**：`study4_brier_ece_10k_bootstrap.csv`、`study4_chsimsv2_continuous_10k_bootstrap.csv`、`study4_unified_3corpus_summary.csv`
- **輸出成圖**：`fig_20261229_094939_1.png`（及 `.svg`）

![Supplementary S3 Exp 8b Head-FT Cross-Corpus Calibration Gains](psychai_outputs/figures/fig_20261229_094939_1.png)

---

## 第 8 章：完整復現自查清單（Checklist）

- [ ] **步驟 1**：掛載 `data/` 目錄（含新增的 4 個 Exp 4 線索編碼 CSV），確認全部資料包聯動至步驟 2。
- [ ] **步驟 2.1（計算與檢定過程）**：核對人類評分者 ICC ≥ 0.88、EFA 二維載荷、2×2 ANOVA、GEE+Holm 配對檢定（Exp 2→3 $p_{\text{Holm}} = .040$；Exp 3→9 $p_{\text{Holm}} = .007$）、三重效度防線、Exp 1–15 全配置、Exp 8a LoRA（78.0%）vs. Exp 8b Head-FT（80.0%）與 Study 3 三語料庫泛化數值。
- [ ] **步驟 2.2（論文全部實證圖）**：在視覺化實驗室畫廊中核對 **Paper Figure 6、Figure 7、Figure 8、Figure 9** 及 **Supplementary S1 / S3** 共 6 張英文 300-DPI 出版級組合圖（PNG + SVG）。
