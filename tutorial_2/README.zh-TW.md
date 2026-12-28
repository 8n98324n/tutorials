<div align="right"><sub>版本：<b>v1.0.0</b> · 最後更新：<b>2026-12-28</b></sub></div>

<div align="center">

# 教學範例 2：使用 PsychAI RA 復現心理學小樣本多模態大模型研究（Psych-SSL V4）

**數據分析專項復現包（傳統統計分析 + 機器學習分析 + 多模態大語言模型分析）**

[English](./README.md) | **繁體中文** | [简体中文](./README.zh-CN.md)

</div>

---

## 簡介

本目錄為 **PsychAI Research Assistant (PsychAI RA)** 教學範例 2 的獨立脫敏復現包，完整呈現三研究實證論文（*Addressing the Psychological Small-Sample Learning Problem with Multimodal Large Language Models: Measurement Safeguards, Cross-Model Replication, and Generalization Across Subtle States*）中的**全部核心數據分析**：

- **零重跑、直接檢視全部真實成果**：本包已將論文中已完成的 **18 項數據分析**（**傳統統計 5 項 + 機器學習 5 項 + 大語言模型 8 項**）對應的介面參數設定、資料來源掛載、原始 Prompt 提示詞、凍結實算結果表與 13 幅 300-DPI 論文圖表完整封裝於 [`project_state_tutorial2_complete.json`](./project_state_tutorial2_complete.json)。
- **100% 脫敏合規**：不包含任何原始受試者影片與個人隱私資訊（PII），僅含脫敏指標 CSV（`data/`）與視覺化圖件（`psychai_outputs/figures/`）。

---

## 第一步：下載並安裝 PsychAI Research Assistant (PsychAI RA)

1. 前往官方倉庫下載 **PsychAI Research Assistant (PsychAI RA)**：
   - GitHub：**[https://github.com/8n98324n/PsychAI_RA](https://github.com/8n98324n/PsychAI_RA)**
2. 安裝共享核心函式庫 `psychai` 並啟動 PsychAI Research Assistant：
   - **Windows 用戶**：雙擊 `PsychAI_RA.exe` 或 `Start_PsychAI_RA.bat`。
   - **macOS / Linux / Python 用戶**：執行 `python run_psychai_ra.py`（自動開啟 `http://127.0.0.1:8769/?profile=psychai_ra`）。
   - *（提示：請確認 PsychAI RA 目錄下的 `profile.json` 已啟用 `data_analysis` 模組，以便檢視階段 4 的數據分析卡片。）*

---

## 第二步：將教學範例 2 一鍵匯入為 PsychAI RA 獨立專案

### 方式 A：使用簡易匯入腳本（推薦 — 自動匯入專案 + 全部圖表 + 自動綁定本機資料路徑）

在本目錄執行輕量匯入腳本：
- **Windows 用戶**：雙擊 `import_into_psychai.bat`（或在終端執行 `python import_into_psychai.py --psychai-dir <您的PsychAI_RA目錄>`）。
- **macOS / Linux 用戶**：在終端執行 `bash import_into_psychai.sh`（或 `python3 import_into_psychai.py --psychai-dir <您的PsychAI_RA目錄>`）。

啟動 PsychAI Research Assistant（`http://127.0.0.1:8769/?profile=psychai_ra`），在頂部專案下拉選單直接切換至 **`教学范例2：多模态大模型解决心理学小样本学习 (Psych-SSL V4)`**，即可瀏覽全部 18 張分析卡片與原始提示詞！

### 方式 B：在 PsychAI Research Assistant 介面直接匯入 JSON

1. 啟動 PsychAI Research Assistant（`http://127.0.0.1:8769/?profile=psychai_ra`）。
2. 點擊頂部工具列 **`📂 匯入 JSON`**，選擇本目錄的 [`project_state_tutorial2_complete.json`](./project_state_tutorial2_complete.json)。
3. 系統會自動將其註冊為獨立專案（`tutorial_2_psych_ssl`），不會覆蓋您現有的其他專案。*（若需同步顯示全部高清圖件，推薦使用方式 A 或將 `psychai_outputs/figures/*.png` 複製到 `<PsychAI_RA>/projects/tutorial_2_psych_ssl/psychai_outputs/figures/`。）*

---

## 已掛載的 18 項核心數據分析總覽（階段 4.1 手動工具箱）

| 工具箱 | 卡片數 | 對應論文分析內容（Study 1 – Study 3） |
| :--- | :---: | :--- |
| **📊 傳統統計分析** | **5** | 構念效度 2×2 ANOVA、三效標分離與刺激內偏相關、McNemar Holm-FDR 與 10,000 次打亂身分置換診斷、Whisper ASR 正則化 R² 增量層次迴歸審計、跨三語料庫發言人聚類 10k Bootstrap 與 Brier/ECE 校準檢驗 |
| **🤖 機器學習分析** | **5** | Study 1 傳統多模態隨機森林基線（Exp 10–13）、Study 1 ASR TF-IDF + L2 LogReg 劇情遮罩審計、Study 3A/3B RLTD 與 MU3D 監督式欺騙基線、Study 3C CH-SIMS-v2 BERT-base-Chinese 小樣本學習曲線、凍結 MLLM 表徵線性探針（`H_eos` / `H_mean` + L2 / PCA32） |
| **✨ 大語言模型分析** | **8** | Study 1 Gemini 2.5 Flash 模態漸進（Exp 1–4）、Study 2 Qwen2.5-Omni-7B 本地 RTX 5090 復現與生理文字化融合、思維鏈 CoT（Exp 5）、心理學構念知識注入（Exp 6）、少樣本四象限示範（Exp 7）、多智能體證據整合（Agentic Exp 9 / CARE-MAS / MODA v2）、小樣本 LoRA SFT（Exp 8a：78.0%）、Study 3 跨資料集細微情緒零樣本與凍結表徵 Head-FT |
