<div align="right"><sub>版本：v1.0.0 · 最後更新：2026-12-27</sub></div>

<div align="center">

# PsychAI Scientist 官方教學範例庫

端到端可重現多模態科研工作流、完整演算法手冊與公開資料集一鍵腳本

[English](./README.md) | 繁體中文 | [简体中文](./README.zh-CN.md)

</div>

---

## 簡介

本倉庫收錄 [PsychAI Scientist](https://github.com/8n98324n/PsychAI_Scientist) 與核心 [`psychai`](https://github.com/8n98324n/psychai) Python 函式庫的官方實戰教學、完整使用手冊、公開資料集一鍵重建腳本與已驗證圖表。本專案由北京師範大學灣區應用心理學院人工智能與積極心理課題組劉世群老師（[個人網頁](https://basaps.bnu.edu.cn/szdw/zrjs/fg/ae50d47a263f4df38ab9fb3bac33f336.htm)）製作。

> 📖 線上電子書（繁體中文版）：直接在瀏覽器閱讀完整 15 章使用手冊、演算法原理指南與端到端實戰案例：[https://8n98324n.github.io/tutorials/zh-TW/](https://8n98324n.github.io/tutorials/zh-TW/)

## 教學範例目錄

| 目錄 | 主題 | 核心內容 | 線上電子書與資源 |
| :--- | :--- | :--- | :--- |
| [`tutorial_1/`](./tutorial_1/) | 端到端多模態計算心理學實戰（《「口是心非」的情緒》） | 15 章完整使用手冊與演算法原理指南、階段 4.1 九大工具箱 74 模組、十通道原始感測資料、49 幅真實圖表與三研究完整論文 | [📖 線上電子書（繁中）](https://8n98324n.github.io/tutorials/zh-TW/) · [重現說明](./tutorial_1/README.zh-TW.md) · [分章 PDF](./tutorial_1/docs/zh-TW/manual_pdfs/) |
| [`tutorial_2/`](./tutorial_2/) | PsychAI RA 全英文數據分析與多表組合出版級作圖實戰（*Psych-SSL V4* 三研究） | 全英文實算（心理測量 3 + 傳統統計 5 + 機器學習 4 + 大模型 4）＋ Step 2.2 多 CSV 組合繪圖 (`DATA_PATHS`) 實算產出 5 幅 300-DPI 出版級組合圖、一鍵匯入 PsychAI RA | [📖 Online Book (EN)](https://8n98324n.github.io/tutorials/t2_overview/) · [English Guide & Import](./tutorial_2/README.md) · [Figure Cookbook (EN)](./tutorial_2/docs/Tutorial2_Figure_and_Analysis_Guide_en.md) |

## 快速開始

1. 下載並一鍵啟動 [PsychAI Scientist](https://github.com/8n98324n/PsychAI_Scientist)（Windows 雙擊 `start_psychai_scientist.bat`；macOS 雙擊 `Start_PsychAI_Scientist.command`）。
2. 開啟 [線上電子書（繁體中文版）](https://8n98324n.github.io/tutorials/zh-TW/) 或前往 [`tutorial_1/README.zh-TW.md`](./tutorial_1/README.zh-TW.md) 取得 `PsychAI_OmniDemo_v1` 資料集（支援 Google Drive、百度網盤或一鍵腳本重建）並依手冊重現。

## 第三方開源授權與版權宣告

本專案整合、封裝或改寫參考了多項開源科研專案與工具函式庫，包含 **ASReview**（Apache-2.0）、**OpenScientist**（Apache-2.0）、**BabelDOC**（AGPL-3.0）、**PaperPush**（GPL-3.0）、**IS2AI 紅外熱成像地標**（MIT）、**MediaPipe**（Apache-2.0）、**PyMuPDF**（AGPL-3.0）、**openSMILE**（Python 封裝為 MIT，惟底層引擎限**非商業學術研究免費使用**，商業用途需另向 audEERING GmbH 取得授權），以及公開教學資料集（**CREMA-D** ODbL v1.0、**BIDMC** ODC-By v1.0、**NeuroKit2** MIT、**GoEmotions** Apache-2.0、**KTH／UCI EEG** 學術研究授權）。

- 所有改寫或整合自 Apache-2.0、MIT、BSD、GPL-3.0 與 AGPL-3.0 專案之模組均與本倉庫授權條款完全相容，並依法保留原作者版權聲明與修改說明（不代表原作者或機構之背書）。
- 公開資料集一律保留其原始授權條款，**不適用**本倉庫的程式碼開源協議，僅供學術研究與教學示範。
- 完整第三方開源軟體、預訓練模型與資料集授權清冊請見 [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md)。

## 授權條款

本倉庫程式碼與文件採用 [LICENSE](./LICENSE) 授權；公開資料集保留其原始開源研究授權。

## AI 輔助開發與作者貢獻說明

本專案秉持開放科學與學術透明原則，明確揭露人類作者與人工智慧（AI）在本教學庫中的分工：

- 人類作者核心主導（劉世群 / Ivan Liu）：設計全部實戰案例選題（包括《「口是心非」的情緒》三研究多模態典範）、公開基準資料集篩選與評估邏輯、15 章使用手冊與演算法原理大綱，並對全部實算結果與 APA 統計解讀進行人工核驗。
- AI 助手的角色（編寫與腳本輔助）：在人類作者審閱與指導下，AI 助手協助撰寫與翻譯 15 章中英雙語手冊文本、線上電子書排版腳本及一鍵資料集重建腳本。
- 零造假保證：本倉庫文件中的所有數值表格、統計檢定結果與 300-DPI 圖表（含全部 49 幅基準圖）皆由倉庫內附帶的可重現 Python 腳本實算產出，絕非大語言模型杜撰。

## 開源致謝與參考專案

本教學庫中的可重現腳本與基準案例使用了以下開源資料集與科研庫，特此致謝：
- 公開基準資料集：[CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D)（ODbL v1.0）與 [CHIPS Thermal Face Dataset](https://github.com/dev-chip/chips-thermal-face-dataset)，以及經典心理學公開資料集（`epi.bfi`、`sleepstudy`、`HolzingerSwineford1939`）。
- 核心科研 Python 庫：[MediaPipe](https://github.com/google-ai-edge/mediapipe)、[openSMILE](https://github.com/audeering/opensmile-python)、[SHAP](https://github.com/shap/shap)、[scikit-learn](https://github.com/scikit-learn/scikit-learn)、[statsmodels](https://github.com/statsmodels/statsmodels)、[PyTorch](https://github.com/pytorch/pytorch)、[Gensim](https://github.com/piskvorky/gensim)、[jieba](https://github.com/fxsjy/jieba) 與 [Plotly](https://github.com/plotly/plotly.py)。
