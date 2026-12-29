# PsychAI Research Assistant 实战教程（中文版）：完整复现多模态大模型心理小样本学习论文（Psych-SSL V4）

> **教程目标**：手把手演示如何使用 **PsychAI Research Assistant（PsychAI RA）**，100% 完整复现论文 *Multimodal Large Language Models for Psychological Small-Sample Learning (Psych-SSL V4)* 中的**全部数据分析、统计检验、效度防线、可解释性编码与实证结果图**。  
> **编排原则**：
> 1. 每一步均明确写清**「工具操作路径」**、**「输入什么（数据表、字段、参数）」**与**「输出什么（精确统计量与结果表）」**；
> 2. **严格区分「计算与检验过程」与「论文正式配图」**：第 3–6 章涵盖论文全部心理测量、传统统计（ANOVA / GEE+Holm / 偏相关 / 阶层回归 / 非参数 / 效度防线）、机器学习基线、大模型 15 配置与双微调（Exp 8a LoRA vs. Exp 8b Head-FT）的计算过程，仅列出清晰表格与数值，**不嵌入与论文无关的中间诊断图**；
> 3. **第 7 章集中呈现论文全部实证结果图**（Paper **Figure 6、Figure 7、Figure 8、Figure 9** + **Supplementary S1 / S3**，全英文 300-DPI PNG + 矢量 SVG，均由 PsychAI RA 的 **2.2 可视化实验室** 通过多 CSV 汇总真实生成；注：论文 Figure 1–5 为实验设计与架构示意图，不属于数据绘图）。

---

## 第 0 章：教程总览与论文 1-to-1 复现对照表

| 论文模块 | 论文对应章节与图表 | PsychAI RA 工具模块 | 核心输入数据表（`data/`） |
| :--- | :--- | :--- | :--- |
| **人类评分者信度与构念结构** | Method / Appendix E | 2.1 心理测量工具箱（ICC/α · EFA · 偏相关网络） | `study1_observer_composite_scores_clean.csv`、`study1_selfreport_clean.csv`、`study1_study2_merged_participant_level.csv` |
| **Study 1 全 15 配置预测与 GEE+Holm 配对检验** | Section 3.1.1 · **Figure 6** | 2.1 传统统计 + 机器学习 + 大模型工具箱 → 2.2 组合出图 | `study1_significance_frozen.csv`、`study1_labels_all_frozen.csv` |
| **Study 1 三重效度防线（2×2 ANOVA / 偏 Spearman / 置换检验 / Whisper ASR 遮罩）** | Section 3.1.2 · **Supplementary S1** | 2.1 传统统计（Bootstrap + Permutation + FDR）→ 2.2 组合出图 | `study2_construct_anova.csv`、`study2_validity_partial.csv`、`study2_shuffled_identity.csv`、`study1_asr_redaction_audit.csv`、`study1_asr_regularized_r2_audit.csv` |
| **Study 1 解释可解释性（26 线索 × 类别关联与 $\chi^2$ 残差）** | Section 3.1.3 · **Figure 7** | 2.1 统计交叉表 + 2.2 多 CSV 组合出图 | `exp4_feature_coding.csv`、`exp4_physio_direction_coding.csv`、`exp4_feature_importance_predicted.csv`、`exp4_feature_lift_predicted.csv` |
| **Study 2 开源模型 Qwen2.5 复现、遮罩控制与双微调（Exp 8a LoRA vs. Exp 8b Head-FT）** | Section 3.2 · **Figure 6 & Figure 8** | 2.1 大模型工具箱 + 2.2 多 CSV 组合出图 | `study2_classification_sig.csv`、`study2_gee_vs_exp3.csv`、`study2_holm_contrasts.csv`、`study2_redacted_audit.csv`、`exp8a_lora_sft_summary.csv`、`care_mas_summary.csv`、`moda_agent_v2_summary.csv` |
| **Study 3 跨语料库 6 配置零样本泛化（RLTD / MU3D / CH-SIMS-v2）** | Section 3.3 · **Figure 9** | 2.1 大模型工具箱 + 2.2 多 CSV 组合出图 | `study3_classification_sig.csv`、`study3a_rltd_ml_baselines.csv`、`study3b_mu3d_speaker_clustered_ci.csv`、`study3c_chsimsv2_bert_baseline.csv`、`study3_mcnemar_contrasts.csv` |
| **Supplementary S3：跨语料库 Exp 8b Head-FT 探针与概率校准** | Supplementary S3 · **Supp. Fig S2** | 2.1 大模型工具箱 + 2.2 多 CSV 组合出图 | `study4_brier_ece_10k_bootstrap.csv`、`study4_chsimsv2_continuous_10k_bootstrap.csv`、`study4_unified_3corpus_summary.csv` |

---

## 第 1 章：安装、启动与一键导入工程

### 1.1 下载与启动 PsychAI Research Assistant
本目录（`tutorial_2/`）仅包含**脱敏数据集、教程文档与一键导入脚本**，不包含软件本体。请先安装 **PsychAI Research Assistant**（Python 3.10+，需安装 `numpy pandas scipy scikit-learn statsmodels matplotlib seaborn`）。

启动后浏览器会自动打开 `http://127.0.0.1:8769/?profile=psychai_ra`：
- 点击左上角 **`简中` / `繁中` / `EN`** 可自由切换界面语言。
- **一键导入完整复现工程（推荐）**：
  - Windows：双击运行 `import_into_psychai.bat`
  - macOS / Linux / WSL：执行 `python import_into_psychai.py`
  - 导入完成后点击工具顶部 **「重载 (Reload)」**，即可在项目下拉框选择 `Tutorial 2: Multimodal LLMs for Psychological Small-Sample Learning (Psych-SSL V4)`。

---

## 第 2 章：步骤 1 —— 数据收集与导入（Data Collection）

**工具操作路径**：点击顶部 **「1. 数据收集（Data Collection）」** → 右侧 **「第一类：实验自收数据」** 输入 `tutorial_2/data/` 路径并点击 **「登记路径（Register Path）」** → 点击左侧 **「自动扫描生成数据清单（Auto-Scan Data Manifest）」**。

导入后 `data/` 目录下全部 25+ 张脱敏 CSV 数据表会自动联动至步骤 2，核心分组如下：
- **被试级合并表**：`study1_study2_merged_participant_level.csv`（N = 102，含四组实验标签、自评、人类评分者、Gemini 与 Qwen 连续评分）
- **心理测量原始表**：`study1_observer_composite_scores_clean.csv`、`study1_selfreport_clean.csv`
- **Study 1 & 2 实验与审计表**：`study1_significance_frozen.csv`、`study1_labels_all_frozen.csv`、`study2_classification_sig.csv`、`study2_construct_anova.csv`、`study2_gee_vs_exp3.csv`、`study2_holm_contrasts.csv`、`study2_validity_partial.csv`、`study2_shuffled_identity.csv`、`study1_asr_redaction_audit.csv`、`study2_redacted_audit.csv`、`exp8a_lora_sft_summary.csv`、`care_mas_summary.csv`、`moda_agent_v2_summary.csv`
- **Study 1 解释可解释性 26 线索编码表**：`exp4_feature_coding.csv`、`exp4_physio_direction_coding.csv`、`exp4_feature_importance_predicted.csv`、`exp4_feature_lift_predicted.csv`
- **Study 3 & Supplementary S3 跨语料库表**：`study3_classification_sig.csv`、`study3a_rltd_ml_baselines.csv`、`study3c_chsimsv2_bert_baseline.csv`、`study4_brier_ece_10k_bootstrap.csv`、`study4_unified_3corpus_summary.csv`

---

## 第 3 章：步骤 2.1（一）—— 心理测量检验过程（Psychometrics）

> **操作路径**：**「2. 数据分析与可视化」→「2.1 数据分析」→ 右侧「手动分析（Manual Analysis）」→「心理测量（Psychometrics）」**。

### 3.1 人类评分者间信度（ICC(A,k) & Cronbach's α）
- **输入（Input）**：表 `study1_observer_composite_scores_clean.csv`，勾选 `评分者间信度（ICC / Cronbach α）`，选择 4 组盲评评分者矩阵。
- **输出（Output · 统计表）**：

| 构念与条件 | 样本 × 评分者 | ICC(A,k) | Cronbach's α |
| :--- | :---: | :---: | :---: |
| `audiovisual · INS`（音视频·启发） | 101 × 4 | **0.8847** | **0.9074** |
| `audiovisual · SYM`（音视频·同情） | 100 × 4 | **0.9000** | **0.9204** |
| `silent · INS`（静音·启发） | 100 × 4 | **0.8258** | **0.8398** |
| `silent · SYM`（静音·同情） | 101 × 4 | **0.6485** | **0.7928** |

### 3.2 被试自评二维构念因子分析（EFA / CFA）
- **输入（Input）**：表 `study1_selfreport_clean.csv`，勾选 `探索性 / 验证性因子分析（EFA / CFA）`，题项为 `ET1_sympathy`、`ET2_inspired`、`ET3_admiration`、`ET4_awe`、`ET5_moved`（提取 2 因子）。
- **输出（Output · 统计表）**：清晰分离为「启发/崇高感（Factor 1）」与「同情（Factor 2）」：
  - `ET1_sympathy`：F1 = -0.058 / **F2 = +0.976** ($h^2 = 0.955$) → Factor 2
  - `ET2_inspired`：**F1 = +0.909** / F2 = -0.102 ($h^2 = 0.836$) → Factor 1
  - `ET3_admiration`：**F1 = +0.904** / F2 = -0.118 ($h^2 = 0.830$) → Factor 1
  - `ET4_awe`：**F1 = +0.810** / F2 = +0.315 ($h^2 = 0.755$) → Factor 1

### 3.3 心理测量偏相关网络（Psychometric Partial Correlation Network）
- **输入（Input）**：表 `study1_study2_merged_participant_level.csv`，节点为 `self_sympathy`、`self_inspired`、`gem_vatp_symp`、`gem_vatp_insp`、`qwen_vatp_symp`、`qwen_vatp_insp`。
- **输出（Output · 中心性表）**：`qwen_vatp_insp`（Strength = 1.333, EI = +1.064）、`qwen_vatp_symp`（1.127, +1.026）、`gem_vatp_symp`（1.100, +0.803）、`self_sympathy`（1.003, +0.538）。

---

## 第 4 章：步骤 2.1（二）—— 传统统计检验与效度防线过程（Statistics）

> **操作路径**：右侧切换至 **「统计分析（Statistics）」**，勾选底部稳健性选项：**Bootstrap（5,000–10,000 次）**、**Permutation Test（5,000–10,000 次）** 与 **FDR / Holm 多重校正**。

### 4.1 构念效度 ANOVA、效标效度相关、阶层回归与非参数检验

| 分析项目 | 输入数据表 | 输入变量（Group / IV → DV） | 核心输出结果（Part 2 统计表） |
| :--- | :--- | :--- | :--- |
| **构念效度 ANOVA #1** | `study1_study2_merged_participant_level.csv` | Group = `exp_condition` → DV = `qwen_vatp_insp` | $F(3, 96) = 31.986, p < .0001, \eta^2 = 0.500$（Levene $p = 0.091$） |
| **操纵检验 ANOVA #2** | `study1_study2_merged_participant_level.csv` | Group = `exp_condition` → DV = `self_sympathy` | $F(3, 95) = 96.941, p < .0001, \eta^2 = 0.754$ |
| **效标效度相关 + Bootstrap** | `study1_study2_merged_participant_level.csv` | IVs = `gem_vatp_insp`, `qwen_vatp_insp`, `gem_agentic_insp` → DV = `self_inspired` | `gem_vatp_insp`：$r = +.595, \rho = +.623$；`qwen_vatp_insp`：$r = +.586, \rho = +.574$；`gem_agentic_insp`：$r = +.558, \rho = +.541$（均 $p < .0001$） |
| **跨模型增量效度（阶层回归）** | `study1_study2_merged_participant_level.csv` | Block 1 = `qwen_vatp_insp`；Block 2 = `+ gem_vatp_insp` → DV = `self_inspired` | Step 1 $R^2 = 0.342$ → Step 2 $R^2 = 0.404$，**$\Delta R^2 = +0.063$** ($\Delta F(1,96) = 10.10, p = 0.0020$) |
| **非参数组间检验（Kruskal-Wallis）** | `study1_labels_all_frozen.csv` | Group = `true` → DV = `symp` | $H(3) = 356.255, p < .0001, \varepsilon^2 = 0.358$ |

### 4.2 论文核心配对对比（群体平均二项式 GEE + Holm 逐步校正 · Section 3.1.1）
- **输入（Input）**：`study1_labels_all_frozen.csv`（被试内配对预测结果）与 `study2_gee_vs_exp3.csv` / `study2_holm_contrasts.csv`。
- **输出（Output · 关键配对检验结果）**：
  - **Exp 2 (V+A) → Exp 3 (V+A+T)**：$\Delta = +.14$（95% CI $[+.05, +.24]$，20 升 6 降），$\text{OR} = 1.78, p = .005, \mathbf{p_{\text{Holm}} = .040}$（唯一通过家族错误率校正的模态增量）。
  - **Exp 3 → Exp 5 (CoT) / Exp 6 (KnowInj) / Exp 7 (FewShot) / Exp 8 (FT)**：$\text{OR} = 1.14 / 1.37 / 1.14 / 1.14$，$p_{\text{Holm}} = 1.00 / .35 / 1.00 / 1.00$（均未达显著）。
  - **Exp 3 → Exp 9 (Agentic)**：13 升 1 降，$\text{OR} = 1.81$（95% CI $[1.28, 2.55]$），$p < .001, \mathbf{p_{\text{Holm}} = .007}$（唯一显著超越 Exp 3 的调适策略）。
  - **Exp 1 (Vision) → Exp 9 (Agentic)**：$\Delta = +.41$（43 升 4 降），$\text{OR} = 6.06, p_{\text{Holm}} < .001$。

### 4.3 三重效度防线与捷径审计（Section 3.1.2 & Supplementary S1）
- **输入（Input）**：`study2_validity_partial.csv`、`study2_shuffled_identity.csv`、`study1_asr_redaction_audit.csv`、`study2_redacted_audit.csv`。
- **输出（Output · 核心防线指标）**：
  - **四组控制偏 Spearman 相关（排除组别效应）**：Gemini Exp 9 Agentic 对盲评人类评分者的组内偏相关 $\rho = .640$（Sympathy）与 $\rho = .477$（Inspiration）。
  - **5,000–10,000 次组内打乱身份置换检验**：超额相关 $\Delta\rho = +.240$（Sympathy）与 $\Delta\rho = +.194$（Inspiration），均 $p < .001$，证明模型追踪的是同一影片内的个体情绪差异而非影片标签。
  - **Whisper ASR 剧情关键词遮罩审计**：Study 2 本地 Qwen 在「静音影片 + 遮罩剧情关键词转写」（N = 102）下仍显著高于随机水平（Acc = **41.0%**, $p = .00025$），且保留对被试自评与人类评分者的组内 Inspiration 追踪。

### 4.4 解释可解释性：26 项多模态线索 × 类别关联分析（Section 3.1.3）
- **输入（Input）**：`exp4_feature_coding.csv`（N = 100，5 项文字线索 + 8 项非语言线索）、`exp4_physio_direction_coding.csv`（13 项方向性生理线索：脸颊/额头/鼻周温升温降、心率、HRV）、`exp4_feature_importance_predicted.csv`、`exp4_feature_lift_predicted.csv`。
- **输出（Output · 核心发现，对应第 7 章 Paper Figure 7）**：
  - **语言线索**区分度最清晰：悲伤/愤怒指向 Sympathy，赞美/兴奋指向 Inspiration，“感动/触动（moved/touched）”为 Elevation 最强标志；
  - **方向性生理线索**沿双评估轴系统对齐：脸颊升温与 HRV 上升集中出现于高同情组（ELVT / SYMP），额头升温与心率上升集中出现于高启发组（ELVT / INSP）。

---

## 第 5 章：步骤 2.1（三）—— 传统机器学习基线计算过程（Machine Learning）

> **操作路径**：右侧切换至 **「机器学习（Machine Learning）」→「监督式机器学习（Supervised Learning）」**，交叉验证统一设为 **Stratified 5-Fold CV**（支持「2×2 双连续评分按中位数转四分类」）。

- **输入（Input）**：表 `study1_study2_merged_participant_level.csv`（N = 103），特征 X = `obs_silent_sym`、`obs_silent_ins`、`qwen_vatp_symp`、`qwen_vatp_insp`；分类任务 Y = `exp_condition`，回归任务 Y = `self_inspired`。
- **输出（Output · 5 折折外评估表）**：

| 模型 | 任务类型 | Out-of-Fold 核心指标 | 补充指标 |
| :--- | :---: | :--- | :--- |
| **随机森林（Random Forest）** | 四分类 | Acc = **61.17%**, Macro-F1 = **0.6093** | $\kappa = 0.4793$, ECE = 0.0857, AUROC = 0.7737 |
| **支持向量机（SVM）** | 四分类 | Acc = **61.17%**, Macro-F1 = 0.6050 | $\kappa = 0.4789$, ECE = 0.1059, AUROC = 0.7690 |
| **L2 逻辑回归（LogReg）** | 四分类 | Acc = 52.43%, Macro-F1 = 0.5147 | $\kappa = 0.3644$, ECE = 0.1165, AUROC = **0.7915** |
| **岭回归（Ridge L2）** | 连续回归 | $R^2 = \mathbf{0.2989}$ ($r = 0.551$) | RMSE = 1.2325, MAE = 1.0057 |

*(注：论文 Study 1 中基于原始多模态低阶特征晚融合的随机森林基线 Exp 10–13 详见第 6.1 节总表，四分类准确率仅 29.7%–39.8%，显著低于 MLLM。)*

---

## 第 6 章：步骤 2.1（四）—— 大模型实验全配置汇总（LLM Analysis）

> **操作路径**：右侧切换至 **「大模型分析（LLM Analysis）」**，按操作来源（API / CLI / 本地）与授权类型（商业专有 / 开源）配置模型与模态路由。

### 6.1 Study 1 全部 15 配置完整对照表（`study1_significance_frozen.csv`）

| 配置编号 | 策略名称 | 类别 | N | 四分类准确率 (95% CI) | 二维平均准确率 | Macro-F1 | Cohen's κ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Exp 1** | Vision（静音视觉） | MLLM 模态渐进 | 96 | 33.3% $[24.0\%, 42.7\%]$ | 57.8% | 0.242 | 0.091 |
| **Exp 2** | V+A（视觉+音频韵律） | MLLM 模态渐进 | 100 | 49.0% $[39.0\%, 59.0\%]$ | 68.0% | 0.444 | 0.311 |
| **Exp 3** | V+A+T（视觉+音频+文本） | MLLM 模态渐进 | 100 | 63.0% $[54.0\%, 72.0\%]$ | 78.5% | 0.606 | 0.501 |
| **Exp 4** | V+A+T+P（+文字化生理） | MLLM 模态渐进 | 100 | 69.0% $[60.0\%, 78.0\%]$ | 83.5% | 0.689 | 0.587 |
| **Exp 5** | CoT（思维链） | 推论期提示策略 | 100 | 66.0% | 81.0% | 0.654 | 0.544 |
| **Exp 6** | KnowInj（心理学知识注入） | 推论期提示策略 | 100 | 70.0% | 83.0% | 0.692 | 0.598 |
| **Exp 7** | FewShot（TF-IDF 少样本） | 推论期提示策略 | 100 | 66.0% | 78.0% | 0.652 | 0.544 |
| **Exp 8** | FT（Gemini 监督微调） | 参数微调 | 100 | 66.0% | 80.0% | 0.654 | 0.544 |
| **Exp 9** | **Agentic（多智能体综合）** | **多智能体峰值** | **99** | **75.8%** | **87.4%** | **0.752** | **0.675** |
| **Exp 10–13** | RF-V / RF-VA / RF-VAT / RF-All | 传统随机森林晚融合 | 101–103 | 29.7% / 35.9% / 35.0% / 39.8% | 55.5%–59.7% | 0.27–0.38 | 0.06–0.20 |
| **Exp 14** | Human-V（盲评人类静音） | 人类基线 | 100 | 31.0% ($p = .12$) | 54.0% | 0.300 | 0.08 |
| **Exp 15** | **Human-AVT（三评委音视频共识）** | **人类共识基线** | **100** | **73.0%** | **81.5%** | **0.700** | **0.64** |

### 6.2 Study 2 开源 Qwen2.5-Omni-7B 复现与双微调方案对照（Exp 8a LoRA vs. Exp 8b Head-FT）
- **输入（Input）**：`study2_classification_sig.csv`、`exp8a_lora_sft_summary.csv`、`care_mas_summary.csv`、`moda_agent_v2_summary.csv`（同一 N = 100 被试，5 折分层交叉验证）。
- **输出（Output · 核心对比）**：
  - **Zero-Shot 模态渐进与 7B 提示上限**：Exp 1 Vision **29.4%** → Exp 2 V+A **56.0%** → Exp 4 V+A+T+P **57.0%**；但复杂提示与多智能体（Exp 5–7/9）停滞于 **43.0%–48.0%**（CARE-MAS 改善至 61.0%，MODA v2 达 67.0%）。
  - **Exp 8a（LoRA SFT，不改架构）**：保留 152k LM Head 训练 LoRA（$r=16, \alpha=32$，5 折耗时 37.9 分钟）→ 四分类准确率 **78.0%**（$\Delta = +.300$ vs. Exp 3, $p = .0002$；Macro-F1 = **0.774**, $\kappa = 0.706$）。
  - **Exp 8b（Head-FT，冻结骨干替换线性分类头）**：卸除 152k LM Head，直接于冻结末层 Thinker 隐状态（$d = 3,584$）训练 L2 分类头（耗时仅约 **1 分钟**，提速 ~30×）：
    - $H_{\text{eos}}$ 池化：**75.0%**（$\Delta = +.270, p = .0004$，Macro-AUC = **0.914**, ECE = **0.047**）
    - $H_{\text{mean}}$ 池化：**80.0%**（$\Delta = +.320, p = .0002$，Macro-AUC = **0.943**, ECE = **0.066**）——超越商业 Gemini Agentic（75.8%）与人类共识（73.0%）。

### 6.3 Study 3 跨语料库零样本泛化与 Supplementary S3 跨语料库 Head-FT
- **输入（Input）**：`study3_classification_sig.csv`、`study3a_rltd_ml_baselines.csv`、`study3c_chsimsv2_bert_baseline.csv`、`study4_brier_ece_10k_bootstrap.csv`、`study4_unified_3corpus_summary.csv`。
- **输出（Output · 跨语料库核心指标）**：
  - **RLTD（N = 108 法庭欺骗）**：Vision **46.6%** → V+A+T **66.0%**（追平 5 折监督文本 ML 基线），CoT / KnowInj / Agentic 回落至 59.8%–65.4%。
  - **MU3D（N = 320 实验室欺骗，80 名说话者）**：Veracity Vision **49.1%** → V+A+T **53.1%**（追平官方人类基线 51.8%），CoT / KnowInj / Agentic 回落至 50.3%–51.3%。
  - **CH-SIMS-v2（N = 228 模态不一致中文情感）**：Vision **73.7%** → V+A+T **78.5%**（超越小样本微调中文 BERT），CoT / KnowInj / Agentic 下降至 66.4%–68.4%。
  - **Supplementary S3（跨语料库 5-Fold Cluster-Disjoint Exp 8b Head-FT）**：在全部 3 个外部语料库上均显著降低 Brier / ECE 概率校准误差、消除对齐引发的拒答并挽回真话偏置。

---

## 第 7 章：步骤 2.2 —— 复现论文全部实证结果图（多 CSV 组合出图实验室）

> **通用操作路径**：点击子标签 **「2.2 可视化（Visualization / Interactive Plots）」** → 在右侧 **「资料来源（Data Sources）」** 勾选对应多个 CSV（系统自动注入 `DATA_PATHS` 字典）→ 点击 **「即时出图（Plot Now）」**，同步导出 **300-DPI PNG + 矢量 SVG + 可复现 `.py` 脚本**。

---

### 7.1 Paper Figure 6：Study 1 全 15 配置进展（叠加 Study 2 Qwen Exp 8a/8b）与峰值混淆矩阵
- **勾选输入 CSV（4 个）**：`study1_significance_frozen.csv`、`study2_classification_sig.csv`、`exp8a_lora_sft_summary.csv`、`study1_labels_all_frozen.csv`
- **输出成图**：`fig_20261229_111616_1.png`（及 `.svg`）

![Paper Figure 6 Study 1 15-Config Progression and Exp 9 Confusion Matrix](psychai_outputs/figures/fig_20261229_111616_1.png)

---

### 7.2 Paper Figure 7：Exp 4（V+A+T+P）解释中 26 项多模态线索 × 类别关联与 $\chi^2$ 残差富集热图
- **勾选输入 CSV（4 个）**：`exp4_feature_coding.csv`、`exp4_physio_direction_coding.csv`、`exp4_feature_importance_predicted.csv`、`exp4_feature_lift_predicted.csv`
- **输出成图**：`fig_20261229_111621_1.png`（及 `.svg`）

![Paper Figure 7 Exp 4 Cue-Class Associations and Chi-Square Residuals](psychai_outputs/figures/fig_20261229_111621_1.png)

---

### 7.3 Paper Figure 8：Study 1（Gemini）vs. Study 2（Qwen）8 组匹配配置对照（四分类 & 二维准确率）
- **勾选输入 CSV（2 个）**：`study1_significance_frozen.csv`、`study2_classification_sig.csv`
- **输出成图**：`fig_20261229_111625_1.png`（及 `.svg`）

![Paper Figure 8 Study 1 vs Study 2 Matched 8 Configurations](psychai_outputs/figures/fig_20261229_111625_1.png)

---

### 7.4 Paper Figure 9：跨语料库零样本准确率（Study 1–2 折线 vs. Study 3 RLTD / MU3D / CH-SIMS-v2 分组柱状图）
- **勾选输入 CSV（3 个）**：`study1_significance_frozen.csv`、`study2_classification_sig.csv`、`study3_classification_sig.csv`
- **输出成图**：`fig_20261229_111629_1.png`（及 `.svg`）

![Paper Figure 9 Cross-Corpus Zero-Shot Accuracy Lines vs Bars](psychai_outputs/figures/fig_20261229_111629_1.png)

---

### 7.5 Supplementary S1：三重效度防线、10k 打乱身份置换检验与 ASR 遮罩审计
- **勾选输入 CSV（3 个）**：`study2_validity_partial.csv`、`study2_shuffled_identity.csv`、`study1_asr_redaction_audit.csv`
- **输出成图**：`fig_20261229_094931_1.png`（及 `.svg`）

![Supplementary S1 Validity Safeguards and ASR Redaction Audit](psychai_outputs/figures/fig_20261229_094931_1.png)

---

### 7.6 Supplementary S3（Exp 8b Head-FT）：三语料库冻结表征探针与校准误差改善（10k Cluster Bootstrap）
- **勾选输入 CSV（3 个）**：`study4_brier_ece_10k_bootstrap.csv`、`study4_chsimsv2_continuous_10k_bootstrap.csv`、`study4_unified_3corpus_summary.csv`
- **输出成图**：`fig_20261229_094939_1.png`（及 `.svg`）

![Supplementary S3 Exp 8b Head-FT Cross-Corpus Calibration Gains](psychai_outputs/figures/fig_20261229_094939_1.png)

---

## 第 8 章：完整复现自查清单（Checklist）

- [ ] **步骤 1**：挂载 `data/` 目录（含新增的 4 个 Exp 4 线索编码 CSV），确认全部数据包联动至步骤 2。
- [ ] **步骤 2.1（计算与检验过程）**：核对人类评分者 ICC ≥ 0.88、EFA 二维载荷、2×2 ANOVA、GEE+Holm 配对检定（Exp 2→3 $p_{\text{Holm}} = .040$；Exp 3→9 $p_{\text{Holm}} = .007$）、三重效度防线、Exp 1–15 全配置、Exp 8a LoRA（78.0%）vs. Exp 8b Head-FT（80.0%）与 Study 3 三语料库泛化数值。
- [ ] **步骤 2.2（论文全部实证图）**：在可视化实验室画廊中核对 **Paper Figure 6、Figure 7、Figure 8、Figure 9** 及 **Supplementary S1 / S3** 共 6 张英文 300-DPI 出版级组合图（PNG + SVG）。
