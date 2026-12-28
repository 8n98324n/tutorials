<div align="right"><sub>版本：<b>v1.0.0</b> · 最後更新：<b>2026-12-27</b></sub></div>

<div align="center">

# 教學範例 1：PsychAI Scientist 端到端多模態計算心理學完整重現包

**實戰案例：《「口是心非」的情緒：社交評價壓力下情緒掩飾的人格前因、客觀身心洩漏與跨通道辨識》**

[English](./README.md) | **繁體中文** | [简体中文](./README.zh-CN.md)

</div>

---

## 簡介

本目錄為 **PsychAI Scientist** 官方旗艦實戰案例（對應工作台內「教學範例2：多模態資料分析」）的完整零造假重現包，提供。本專案由北京師範大學灣區應用心理學院人工智能與積極心理課題組劉世群老師（[個人網頁](https://basaps.bnu.edu.cn/szdw/zrjs/fg/ae50d47a263f4df38ab9fb3bac33f336.htm)）製作。主要提供：

- **三語完整 15 章使用手冊與演算法原理指南**（英文、繁體中文、簡體中文，均包含分章 Markdown 與無參考文獻獨立高清 PDF）；
- **一鍵公開原始資料集重建腳本**（`download_data.py/.bat/.sh`）與**已組裝完成之雙軌雲端載點**（Google Drive 與百度網盤）；
- **完整可投稿三研究實證論文成稿**（49 幅真實工具輸出圖表、6 張 APA 三線表）與完整專案狀態快照（`project_state_backup_complete.json`）。

---

## 線上電子書與文件導覽（繁體中文版）

| 資源類型 | 連結 |
| :--- | :--- |
| **📖 線上電子書（繁體中文版）** | **[https://8n98324n.github.io/tutorials/zh-TW/](https://8n98324n.github.io/tutorials/zh-TW/)** |
| **15 章使用手冊（Markdown）** | [`docs/zh-TW/manual_chapters/00_目錄與手冊導覽.md`](./docs/zh-TW/manual_chapters/00_目錄與手冊導覽.md) |
| **15 份獨立 PDF（無參考文獻）** | [`docs/zh-TW/manual_pdfs/`](./docs/zh-TW/manual_pdfs/) |
| **完整手冊合訂本** | [`PsychAI_Scientist_User_Manual_and_Principles_zhTW.md`](./docs/zh-TW/PsychAI_Scientist_User_Manual_and_Principles_zhTW.md) |
| **完整實證論文成稿** | [`PsychAI_Tutorial1_Full_Manuscript_zhTW.md`](./docs/zh-TW/PsychAI_Tutorial1_Full_Manuscript_zhTW.md) |

> 三種語言版本共用同一份 [`psychai_outputs/`](./psychai_outputs/) 下的 49 幅真實輸出圖件（零重複佔用空間）；所有原始資料集與 CSV 特徵表均已透過 `.gitignore` 嚴格排除不上傳。

---

## 三步驟完整重現指南

### 第一步：取得原始多模態資料集（`PsychAI_OmniDemo_v1`）

#### 方式 A：直接下載已組裝完成的完整教學資料集（推薦）

| 下載源 | 連結與說明 |
| :--- | :--- |
| **Google Drive（海外／學術網路推薦）** | https://drive.google.com/drive/folders/1efSXGLqV9Rih1O4u_TqVUrr76HRvxc2u?usp=sharing |
| **百度網盤（中國大陸推薦）** | https://pan.baidu.com/p/s/11aAWtjZWU7pW8ZsauXPLgQ?pwd=bv2t （提取碼：`bv2t`） |

下載後解壓為 `PsychAI_OmniDemo_v1/` 資料夾即可（建議存放於 PsychAI Scientist 的 `datasets_downloads/PsychAI_OmniDemo_v1`）。

#### 方式 B：從各公開原始來源一鍵腳本重新下載並本機組裝

- **Windows 使用者**：雙擊執行 `download_data.bat`（或執行 `python download_data.py`）
- **macOS / Linux 使用者**：執行 `bash download_data.sh`（或 `python3 download_data.py`）
- 可加上 `--out-dir /your/data/path` 自訂下載目錄。

### 第二步：在 PsychAI Scientist 中掛載資料並重現

1. 下載並啟動 [PsychAI Scientist](https://github.com/8n98324n/PsychAI_Scientist)（Windows 雙擊 `start_psychai_scientist.bat`；macOS 雙擊 `Start_PsychAI_Scientist.command`），瀏覽器開啟 `http://127.0.0.1:8767`。
2. **從零親手重現**：新建專案 → 於階段 3 掛載 `PsychAI_OmniDemo_v1` → 依照第 11–14 章逐步完成研究一至研究三全部 75 項實證分析。
3. **直接檢視完整成品**：將 `project_state_backup_complete.json` 匯入專案目錄即可瀏覽完整分析卡片、3D 腦電曲面與論文成稿。

### 第三步：查閱演算法原理、工作台操作與論文成稿

- **第 1–7 章**：九大分析工具箱（74 項模組）演算法原理與讀圖指南。
- **第 8–10 章**：PsychAI Scientist 全流程工作台操作手冊（部署、多模型路由、PDF 精讀器、個人寫作風格、PaperPush 與 Rebuttal 返修）。
- **第 11–15 章**：三研究實操復盤與完整可投稿論文成稿。

---

## 第三方開源授權與版權宣告

本專案整合、封裝或改寫參考了多項開源科研專案與工具函式庫，包含 **ASReview**（Apache-2.0）、**OpenScientist**（Apache-2.0）、**BabelDOC**（AGPL-3.0）、**PaperPush**（GPL-3.0）、**IS2AI 紅外熱成像地標**（MIT）、**MediaPipe**（Apache-2.0）、**PyMuPDF**（AGPL-3.0）、**openSMILE**（Python 封裝為 MIT，惟底層引擎限**非商業學術研究免費使用**，商業用途需另向 audEERING GmbH 取得授權），以及公開教學資料集（**CREMA-D** ODbL v1.0、**BIDMC** ODC-By v1.0、**NeuroKit2** MIT、**GoEmotions** Apache-2.0、**KTH／UCI EEG** 學術研究授權）。

- 所有改寫或整合自 Apache-2.0、MIT、BSD、GPL-3.0 與 AGPL-3.0 專案之模組均與本倉庫授權條款完全相容，並依法保留原作者版權聲明與修改說明（不代表原作者或機構之背書）。
- 公開資料集一律保留其原始授權條款，**不適用**本倉庫的程式碼開源協議，僅供學術研究與教學示範。
- 完整第三方開源軟體、預訓練模型與資料集授權清冊請見 [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)。
