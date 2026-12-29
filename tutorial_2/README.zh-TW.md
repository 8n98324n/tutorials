<div align="right"><sub>版本：<b>v1.1.0</b> · 最後更新：<b>2026-12-29</b></sub></div>

<div align="center">

# 教學範例 2：使用 PsychAI Research Assistant 復現多模態大語言模型心理學小樣本學習論文（Psych-SSL V4）

**實證論文復現：《以多模態大語言模型解決心理學小樣本學習難題（Psych-SSL V4）》**

[English](./README.md) | **繁體中文** | [简体中文](./README.zh-CN.md)

</div>

---

## 簡介

本目錄為使用 **PsychAI Research Assistant（`PsychAI RA`）** 完整復現 **Psych-SSL V4** 論文（涵蓋 Study 1–3 與 Supplementary S3 全部實證分析與論文圖表）的開源教學復現包。本專案由北京師範大學灣區應用心理學院人工智慧與積極心理課題組**劉世群老師（Ivan Liu）**（[個人網頁](https://basaps.bnu.edu.cn/szdw/zrjs/fg/ae50d47a263f4df38ab9fb3bac33f336.htm)）製作，提供：

- **三語逐步實戰操作教程**（英文、繁體中文、簡體中文），逐項詳列工具操作路徑、輸入資料表與欄位、以及驗證後的精確統計結果表；
- **32 份脫敏 CSV 資料表**（[`data/`](./data/)），涵蓋 Study 1（Gemini 2.5 Flash，Exp 1–15）、Study 2（Qwen2.5-Omni-7B，Exp 8a LoRA SFT vs. Exp 8b Head-FT）、Study 1 Exp 4 26 類多模態線索編碼、Study 3（RLTD / MU3D / CH-SIMS-v2）及 Supplementary S3 校準審計資料；
- **一鍵匯入 PsychAI Research Assistant 腳本**（`import_into_psychai.py/.bat/.sh`），自動載入 **18 張實算分析卡片**與 **6 張英文 300-DPI 論文實證組合圖**（`PNG + SVG`，由工具 2.2 可視化實驗室多 CSV 組合繪製 `DATA_PATHS` 真實產出）。

---

## 線上電子書與文件（繁體中文）

| 資源項目 | 連結 |
| :--- | :--- |
| **📖 線上電子書 — T2-01（安裝匯入與 18 項核心分析）** | **[https://8n98324n.github.io/tutorials/zh-TW/t2_overview/](https://8n98324n.github.io/tutorials/zh-TW/t2_overview/)** |
| **📖 線上電子書 — T2-02（論文實證圖表 Paper Fig 6–9 與 Supp S1/S3）** | **[https://8n98324n.github.io/tutorials/zh-TW/t2_figures/](https://8n98324n.github.io/tutorials/zh-TW/t2_figures/)** |
| **完整單頁實戰教程（Markdown）** | [`TUTORIAL_ZH_TW.md`](./TUTORIAL_ZH_TW.md) |
| **預建 PsychAI RA 完整專案快照** | [`project_state_tutorial2_complete.json`](./project_state_tutorial2_complete.json) |
| **工具實算 300-DPI 論文圖表（PNG + SVG）** | [`psychai_outputs/figures/`](./psychai_outputs/figures/) |

---

## 三步驟快速復現指南

1. **安裝並啟動 PsychAI Research Assistant**（獨立倉庫：[`psychai_ra`](https://github.com/8n98324n/psychai_ra)）：
   - 需 Python 3.10+ 與科學計算套件（`numpy pandas scipy scikit-learn statsmodels matplotlib seaborn`）。
2. **一鍵匯入本教學專案至 PsychAI Research Assistant**：
   - **Windows**：雙擊執行 [`import_into_psychai.bat`](./import_into_psychai.bat)
   - **macOS / Linux / WSL**：終端機執行 `python import_into_psychai.py`（或 `./import_into_psychai.sh`）
3. **開啟並逐項檢視或重跑**：
   - 啟動 PsychAI Research Assistant（`http://127.0.0.1:8769/?profile=psychai_ra`），點選頂部 **「重載（Reload）」**，在專案下拉選單選擇 **`Tutorial 2: Multimodal LLMs for Psychological Small-Sample Learning (Psych-SSL V4)`**。
   - 依 [`TUTORIAL_ZH_TW.md`](./TUTORIAL_ZH_TW.md) 逐步檢視或重跑 18 張分析卡片（步驟 2.1）與 6 張跨 CSV 論文實證圖（步驟 2.2）。
