<div align="right"><sub>Version: <b>v1.0.0</b> · Last Updated: <b>2026-12-27</b></sub></div>

<div align="center">

# Tutorial 1: End-to-End Multimodal Computational Psychology in PsychAI Scientist

**Worked Case Study: *"Words vs. Feelings" — Personality Antecedents, Objective Psychophysiological Leakage, and Cross-Modal Recognition Under Social-Evaluative Stress***

**English** | [繁體中文](./README.zh-TW.md) | [简体中文](./README.zh-CN.md)

</div>

---

## Overview

This directory is the complete, zero-fabrication reproduction package for the flagship **PsychAI Scientist** multimodal worked example (corresponding to *Tutorial Example 2* inside the workbench). This project is developed by **Prof. Shiqun Liu (Ivan Liu)**, Artificial Intelligence and Positive Psychology Research Group, Bay Area School of Applied Psychology, Beijing Normal University ([Personal Webpage](https://basaps.bnu.edu.cn/szdw/zrjs/fg/ae50d47a263f4df38ab9fb3bac33f336.htm)). It provides:

- **Complete 15-Chapter User Manual & Algorithm Principles Guide** in **three languages** (English, Traditional Chinese, and Simplified Chinese — both split Markdown chapters and standalone publication-grade PDFs without references);
- **One-Click Public Dataset Reconstruction Scripts** (`download_data.py/.bat/.sh`) **plus two pre-assembled cloud mirrors** (Google Drive & Baidu Pan);
- **Full Submission-Ready 3-Study Empirical Manuscript** (49 real tool-generated figures, 6 APA tables) and the complete reproducible project state snapshot (`project_state_backup_complete.json`).

---

## Multilingual Documentation Hub

| Language | 15-Chapter Manual (Markdown) | 15 Standalone PDFs | Combined Manual | Full Manuscript |
| :--- | :--- | :--- | :--- | :--- |
| **English** | [`docs/en/manual_chapters/`](./docs/en/manual_chapters/00_Table_of_Contents.md) | [`docs/en/manual_pdfs/`](./docs/en/manual_pdfs/) | [Full Manual (EN)](./docs/en/PsychAI_Scientist_User_Manual_and_Principles_en.md) | [Full Paper (EN)](./docs/en/PsychAI_Tutorial1_Full_Manuscript_en.md) |
| **繁體中文** | [`docs/zh-TW/manual_chapters/`](./docs/zh-TW/manual_chapters/00_目錄與手冊導覽.md) | [`docs/zh-TW/manual_pdfs/`](./docs/zh-TW/manual_pdfs/) | [完整手冊（繁中）](./docs/zh-TW/PsychAI_Scientist_User_Manual_and_Principles_zhTW.md) | [完整論文（繁中）](./docs/zh-TW/PsychAI_Tutorial1_Full_Manuscript_zhTW.md) |
| **简体中文** | [`docs/zh-CN/manual_chapters/`](./docs/zh-CN/manual_chapters/00_目录与手册导航.md) | [`docs/zh-CN/manual_pdfs/`](./docs/zh-CN/manual_pdfs/) | [完整手册（简中）](./docs/zh-CN/PsychAI_Scientist_User_Manual_and_Principles_zhCN.md) | [完整论文（简中）](./docs/zh-CN/PsychAI_Tutorial1_Full_Manuscript_zhCN.md) |

> All three language editions share a single deduplicated set of 49 verified figures in [`psychai_outputs/`](./psychai_outputs/). Raw datasets and CSV feature tables are strictly excluded from Git (`.gitignore`).

---

## Three-Step Reproduction Guide

### Step 1: Obtain the Multimodal Dataset (`PsychAI_OmniDemo_v1`)

The teaching dataset integrates large-sample psychometric scales ($N = 500 / 231 / 301$) with **10 raw objective sensing channels** (facial video, micro-expressions, speech acoustics, leak-free transcripts, eye tracking, facial thermal imaging, EEG brainwaves, body pose, gait video, cardiac PPG/ECG, and electrodermal EDA). Choose either option:

#### Option A: Download the Pre-Assembled Package Directly (Recommended)

| Mirror | Link & Notes |
| :--- | :--- |
| **Google Drive (International / Academic)** | https://drive.google.com/drive/folders/1efSXGLqV9Rih1O4u_TqVUrr76HRvxc2u?usp=sharing |
| **Baidu Pan (Mainland China)** | https://pan.baidu.com/p/s/11aAWtjZWU7pW8ZsauXPLgQ?pwd=bv2t (Extraction code: `bv2t`) |

Unzip into `PsychAI_OmniDemo_v1/` (recommended location: `datasets_downloads/PsychAI_OmniDemo_v1` inside your PsychAI Scientist data folder). You can also scan the Baidu Pan QR code:

<img src="./assets/baidu_pan_qr.png" alt="Baidu Pan Dataset QR Code" width="180" />

#### Option B: Re-Download & Assemble from Original Public Sources

- **Windows**: double-click `download_data.bat` (or run `python download_data.py`)
- **macOS / Linux**: run `bash download_data.sh` (or `python3 download_data.py`)
- Pass `--out-dir /your/path` to customize the destination directory.

### Step 2: Launch PsychAI Scientist & Reproduce (or Inspect Snapshot)

1. Download and launch [PsychAI Scientist](https://github.com/8n98324n/PsychAI_Scientist) (Windows: `start_psychai_scientist.bat`; macOS: `Start_PsychAI_Scientist.command`) and open `http://127.0.0.1:8767`.
2. **Reproduce from scratch**: Create a new project, mount `PsychAI_OmniDemo_v1/` in Stage 3, and follow Chapters 11–14 to execute Study 1 (Preprocessing, Psychometrics, Traditional Stats, Ridge BDI Prediction), Study 2 (10-Channel Unimodal Sensing, Leak-Free NLP, CV, LLM Calibration Deficit), and Study 3 (Multimodal Fusion, ML Baselines, 80× Permutation Falsification).
3. **Or inspect the completed project**: Copy `project_state_backup_complete.json` into a PsychAI Scientist project directory to browse all 75 completed analysis cards, interactive 3D EEG surface plots, and the full manuscript.

### Step 3: Explore the Manual & Full Empirical Paper

- **Chapters 1–7**: Algorithm principles & reading guides for all 9 Stage 4.1 toolboxes (74 modules).
- **Chapters 8–10**: Complete PsychAI Scientist workbench manual (deployment, model routing, PDF reader, personal writing style, PaperPush, Rebuttal engine).
- **Chapters 11–15**: Step-by-step worked case study + full submission-ready manuscript.
