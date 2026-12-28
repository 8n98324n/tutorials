<div align="right"><sub>版本：<b>v1.0.0</b> · 最后更新：<b>2026-12-28</b></sub></div>

<div align="center">

# 教学范例 2：使用 PsychAI RA 复现心理学小样本多模态大模型研究（Psych-SSL V4）

**数据分析专项复现包（传统统计分析 + 机器学习分析 + 多模态大语言模型分析）**

[English](./README.md) | [繁體中文](./README.zh-TW.md) | **简体中文**

</div>

---

## 简介

本目录为 **PsychAI Research Assistant (PsychAI RA)** 教学范例 2 的独立脱敏复现包，完整呈现三研究实证论文（*Addressing the Psychological Small-Sample Learning Problem with Multimodal Large Language Models: Measurement Safeguards, Cross-Model Replication, and Generalization Across Subtle States*）中的**全部核心数据分析**：

- **零重跑、直接检视全部真实成果**：本包已将论文中已完成的 **18 项数据分析**（**传统统计 5 项 + 机器学习 5 项 + 大语言模型 8 项**）对应的界面参数设置、数据源挂载、原始 Prompt 提示词、冻结实算结果表与 13 幅 300-DPI 论文图表完整封装于 [`project_state_tutorial2_complete.json`](./project_state_tutorial2_complete.json)。
- **100% 脱敏合规**：不包含任何原始受试者视频与个人隐私信息（PII），仅含脱敏指标 CSV（`data/`）与可视化图件（`psychai_outputs/figures/`）。

---

## 第一步：下载并安装 PsychAI Research Assistant (PsychAI RA)

1. 前往官方仓库下载 **PsychAI Research Assistant (PsychAI RA)**：
   - GitHub：**[https://github.com/8n98324n/PsychAI_RA](https://github.com/8n98324n/PsychAI_RA)**
2. 安装共享核心库 `psychai` 并启动 PsychAI Research Assistant：
   - **Windows 用户**：双击 `PsychAI_RA.exe` 或 `Start_PsychAI_RA.bat`。
   - **macOS / Linux / Python 用户**：执行 `python run_psychai_ra.py`（自动打开 `http://127.0.0.1:8769/?profile=psychai_ra`）。
   - *（提示：请确认 PsychAI RA 目录下的 `profile.json` 已启用 `data_analysis` 模块，以便检视阶段 4 的数据分析卡片。）*

---

## 第二步：将教学范例 2 一键导入为 PsychAI RA 独立专案

### 方式 A：使用简易导入脚本（推荐 — 自动导入专案 + 全部图表 + 自动绑定本地数据路径）

在本目录运行轻量导入脚本：
- **Windows 用户**：双击 `import_into_psychai.bat`（或在终端执行 `python import_into_psychai.py --psychai-dir <你的PsychAI_RA目录>`）。
- **macOS / Linux 用户**：在终端执行 `bash import_into_psychai.sh`（或 `python3 import_into_psychai.py --psychai-dir <你的PsychAI_RA目录>`）。

启动 PsychAI Research Assistant（`http://127.0.0.1:8769/?profile=psychai_ra`），在顶部专案下拉菜单直接切换至 **`教学范例2：多模态大模型解决心理学小样本学习 (Psych-SSL V4)`**，即可浏览全部 18 张分析卡片与原始提示词！

### 方式 B：在 PsychAI Research Assistant 界面直接导入 JSON

1. 启动 PsychAI Research Assistant（`http://127.0.0.1:8769/?profile=psychai_ra`）。
2. 点击顶部工具栏 **`📂 匯入 JSON`**，选择本目录的 [`project_state_tutorial2_complete.json`](./project_state_tutorial2_complete.json)。
3. 系统会自动将其注册为独立专案（`tutorial_2_psych_ssl`），不会覆盖您现有的其他专案。*（若需同步显示全部高清图件，推荐使用方式 A 或将 `psychai_outputs/figures/*.png` 复制到 `<PsychAI_RA>/projects/tutorial_2_psych_ssl/psychai_outputs/figures/`。）*

---

## 已挂载的 18 项核心数据分析总览（阶段 4.1 手动工具箱）

| 工具箱 | 卡片数 | 对应论文分析内容（Study 1 – Study 3） |
| :--- | :---: | :--- |
| **📊 传统统计分析** | **5** | 1. 构念效度 2×2 ANOVA（同情×启发同构/异构 η²）<br>2. 三效标分离与刺激内偏相关（实验条件 / 观察者共识 / 自评）<br>3. McNemar Holm-FDR 配对检验与 10,000 次打乱身份置换诊断<br>4. Whisper ASR 语义捷径正则化 R² 增量层次回归审计<br>5. 跨三语料库发言人聚类 10k Bootstrap 与 Brier/ECE 校准检验 |
| **🤖 机器学习分析** | **5** | 1. Study 1 传统多模态随机森林基线（Exp 10–13：29.7% → 39.8%）<br>2. Study 1 ASR TF-IDF + L2 LogReg 剧情关键词遮罩审计（81% → 61%）<br>3. Study 3A (RLTD) & Study 3B (MU3D) 监督式欺骗检测基线与个体内标准化<br>4. Study 3C (CH-SIMS-v2) BERT-base-Chinese + L2 小样本学习曲线（n = 50–2404）<br>5. 冻结 MLLM 表征线性探针（`H_eos` / `H_mean` + L2 / PCA32 跨三语料库） |
| **✨ 大语言模型分析** | **8** | 1. Study 1 Gemini 2.5 Flash 模态渐进（V → V+A → V+A+T → +Physio：33.3% → 69.0%）<br>2. Study 2 Qwen2.5-Omni-7B（本地 RTX 5090）模态渐进与生理文字化融合（29.4% → 57.0%）<br>3. 思维链推理 CoT（Exp 5，附完整 `COT_BLOCK` 提示词）<br>4. 心理学构念知识注入（Exp 6，附完整 `KNOW_BLOCK` 提示词）<br>5. 少样本四象限示范（Exp 7，附完整 `FEWSHOT_BLOCK` 提示词）<br>6. 多智能体证据整合（Gemini Agentic 75.8% / CARE-MAS 61–63% / MODA v2 67.0%）<br>7. 小样本 LoRA 有监督微调（Exp 8a Out-of-Fold CV：78.0%, κ = 0.706）<br>8. Study 3 跨数据集细微情绪零样本与冻结表征 Head-FT（RLTD / MU3D / CH-SIMS-v2） |
