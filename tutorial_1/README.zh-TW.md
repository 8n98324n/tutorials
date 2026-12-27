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

## 多語言手冊與論文導覽

| 語言版本 | 15 章使用手冊（Markdown） | 15 份獨立 PDF | 手冊合訂本 | 完整實證論文 |
| :--- | :--- | :--- | :--- | :--- |
| **繁體中文** | [`docs/zh-TW/manual_chapters/`](./docs/zh-TW/manual_chapters/00_目錄與手冊導覽.md) | [`docs/zh-TW/manual_pdfs/`](./docs/zh-TW/manual_pdfs/) | [完整手冊（繁中）](./docs/zh-TW/PsychAI_Scientist_User_Manual_and_Principles_zhTW.md) | [完整論文（繁中）](./docs/zh-TW/PsychAI_Tutorial1_Full_Manuscript_zhTW.md) |
| **简体中文** | [`docs/zh-CN/manual_chapters/`](./docs/zh-CN/manual_chapters/00_目录与手册导航.md) | [`docs/zh-CN/manual_pdfs/`](./docs/zh-CN/manual_pdfs/) | [完整手册（简中）](./docs/zh-CN/PsychAI_Scientist_User_Manual_and_Principles_zhCN.md) | [完整论文（简中）](./docs/zh-CN/PsychAI_Tutorial1_Full_Manuscript_zhCN.md) |
| **English** | [`docs/en/manual_chapters/`](./docs/en/manual_chapters/00_Table_of_Contents.md) | [`docs/en/manual_pdfs/`](./docs/en/manual_pdfs/) | [Full Manual (EN)](./docs/en/PsychAI_Scientist_User_Manual_and_Principles_en.md) | [Full Paper (EN)](./docs/en/PsychAI_Tutorial1_Full_Manuscript_en.md) |

> 三種語言版本共用同一份 [`psychai_outputs/`](./psychai_outputs/) 下的 49 幅真實輸出圖件（零重複佔用空間）；所有原始資料集與 CSV 特徵表均已透過 `.gitignore` 嚴格排除不上傳。

---

## 三步驟完整重現指南

### 第一步：取得原始多模態資料集（`PsychAI_OmniDemo_v1`）

#### 方式 A：直接下載已組裝完成的完整教學資料集（推薦）

| 下載源 | 連結與說明 |
| :--- | :--- |
| **Google Drive（海外／學術網路推薦）** | https://drive.google.com/drive/folders/1efSXGLqV9Rih1O4u_TqVUrr76HRvxc2u?usp=sharing |
| **百度網盤（中國大陸推薦）** | https://pan.baidu.com/p/s/11aAWtjZWU7pW8ZsauXPLgQ?pwd=bv2t （提取碼：`bv2t`） |

下載後解壓為 `PsychAI_OmniDemo_v1/` 資料夾即可（建議存放於 PsychAI Scientist 的 `datasets_downloads/PsychAI_OmniDemo_v1`）。亦可掃描下方二維碼開啟百度網盤：

<img src="./assets/baidu_pan_qr.png" alt="百度網盤資料集下載二維碼" width="180" />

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
