<div align="right"><sub>Version: <b>v1.1.0</b> · Last Updated: <b>2026-12-29</b></sub></div>

<div align="center">

# Tutorial 2: Multimodal LLMs for Psychological Small-Sample Learning in PsychAI Research Assistant

**Worked Paper Reproduction: *"Addressing the Psychological Small-Sample Problem with Multimodal Large Language Models (Psych-SSL V4)"***

**English** | [繁體中文](./README.zh-TW.md) | [简体中文](./README.zh-CN.md)

</div>

---

## Overview

This directory is the complete, tool-verified reproduction package for using **PsychAI Research Assistant (`PsychAI RA`)** to reproduce all empirical analyses and publication figures of the **Psych-SSL V4** paper across Studies 1–3 and Supplementary S3. Developed by **Prof. Shiqun Liu (Ivan Liu)**, Artificial Intelligence and Positive Psychology Research Group, Bay Area School of Applied Psychology, Beijing Normal University ([Personal Webpage](https://basaps.bnu.edu.cn/szdw/zrjs/fg/ae50d47a263f4df38ab9fb3bac33f336.htm)).

- **Complete Step-by-Step Operational Tutorial** in **three languages** (English, Traditional Chinese, and Simplified Chinese), specifying exact inputs, tool UI paths, and verified statistical outputs;
- **32 Sanitized CSV Datasets** ([`data/`](./data/)) covering Study 1 (Gemini 2.5 Flash, Exp 1–15), Study 2 (Qwen2.5-Omni-7B, Exp 8a LoRA SFT vs. Exp 8b Head-FT), Study 1 Exp 4 26-Cue Interpretability Coding, Study 3 (RLTD / MU3D / CH-SIMS-v2), and Supplementary S3 calibration audits;
- **1-Click Import into PsychAI Research Assistant** (`import_into_psychai.py/.bat/.sh`) loading **18 verified analysis cards** and **6 English 300-DPI Paper empirical figures** (`PNG + SVG`) generated live via PsychAI RA's Multi-CSV Visualization Lab (`DATA_PATHS`).

---

## Online Book & Documentation (English)

| Resource | Link |
| :--- | :--- |
| **📖 Online Book — T2-01 (Setup, Import & 18 Analyses)** | **[https://8n98324n.github.io/tutorials/t2_overview/](https://8n98324n.github.io/tutorials/t2_overview/)** |
| **📖 Online Book — T2-02 (Paper Figures 6–9 & Supp S1/S3)** | **[https://8n98324n.github.io/tutorials/t2_figures/](https://8n98324n.github.io/tutorials/t2_figures/)** |
| **Complete Standalone Tutorial (Markdown)** | [`TUTORIAL_EN.md`](./TUTORIAL_EN.md) |
| **Pre-Built PsychAI RA Project Snapshot** | [`project_state_tutorial2_complete.json`](./project_state_tutorial2_complete.json) |
| **Tool-Generated 300-DPI Paper Figures (PNG + SVG)** | [`psychai_outputs/figures/`](./psychai_outputs/figures/) |

---

## Quick Start: 3-Step Reproduction

1. **Install & Launch PsychAI Research Assistant** (separate repository: [`psychai_ra`](https://github.com/8n98324n/psychai_ra)):
   - Requires Python 3.10+ (`numpy pandas scipy scikit-learn statsmodels matplotlib seaborn`).
2. **Import Tutorial 2 into PsychAI Research Assistant**:
   - **Windows**: Double-click [`import_into_psychai.bat`](./import_into_psychai.bat)
   - **macOS / Linux / WSL**: Run `python import_into_psychai.py` (or `./import_into_psychai.sh`)
3. **Open & Explore**:
   - Launch PsychAI Research Assistant (`http://127.0.0.1:8769/?profile=psychai_ra`), click **Reload**, and select **`Tutorial 2: Multimodal LLMs for Psychological Small-Sample Learning (Psych-SSL V4)`** in the top project switcher.
   - Follow [`TUTORIAL_EN.md`](./TUTORIAL_EN.md) to inspect or re-run any of the 18 analysis cards (Step 2.1) and 6 Multi-CSV Paper figures (Step 2.2).
