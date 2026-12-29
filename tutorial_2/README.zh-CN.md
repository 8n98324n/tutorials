<div align="right"><sub>版本：<b>v1.1.0</b> · 最后更新：<b>2026-12-29</b></sub></div>

<div align="center">

# 教学范例 2：使用 PsychAI Research Assistant 复现多模态大语言模型心理学小样本学习论文（Psych-SSL V4）

**实证论文复现：《以多模态大语言模型解决心理学小样本学习难题（Psych-SSL V4）》**

[English](./README.md) | [繁體中文](./README.zh-TW.md) | **简体中文**

</div>

---

## 简介

本目录为使用 **PsychAI Research Assistant（`PsychAI RA`）** 完整复现 **Psych-SSL V4** 论文（涵盖 Study 1–3 与 Supplementary S3 全部实证分析与论文图表）的开源教学复现包。本项目由北京师范大学湾区应用心理学院人工智能与积极心理课题组**刘世群老师（Ivan Liu）**（[个人网页](https://basaps.bnu.edu.cn/szdw/zrjs/fg/ae50d47a263f4df38ab9fb3bac33f336.htm)）制作，提供：

- **三语逐步实战操作教程**（英文、繁体中文、简体中文），逐项详列工具操作路径、输入数据表与字段、以及验证后的精确统计结果表；
- **32 份脱敏 CSV 数据表**（[`data/`](./data/)），涵盖 Study 1（Gemini 2.5 Flash，Exp 1–15）、Study 2（Qwen2.5-Omni-7B，Exp 8a LoRA SFT vs. Exp 8b Head-FT）、Study 1 Exp 4 26 类多模态线索编码、Study 3（RLTD / MU3D / CH-SIMS-v2）及 Supplementary S3 校准审计数据；
- **一键导入 PsychAI Research Assistant 脚本**（`import_into_psychai.py/.bat/.sh`），自动载入 **18 张实算分析卡片**与 **6 张英文 300-DPI 论文实证组合图**（`PNG + SVG`，由工具 2.2 可视化实验室多 CSV 组合绘制 `DATA_PATHS` 真实产出）。

---

## 在线电子书与文档（简体中文）

| 资源项目 | 链接 |
| :--- | :--- |
| **📖 在线电子书 — T2-01（安装导入与 18 项核心分析）** | **[https://8n98324n.github.io/tutorials/zh/t2_overview/](https://8n98324n.github.io/tutorials/zh/t2_overview/)** |
| **📖 在线电子书 — T2-02（论文实证图表 Paper Fig 6–9 与 Supp S1/S3）** | **[https://8n98324n.github.io/tutorials/zh/t2_figures/](https://8n98324n.github.io/tutorials/zh/t2_figures/)** |
| **完整单页实战教程（Markdown）** | [`TUTORIAL_ZH.md`](./TUTORIAL_ZH.md) |
| **预建 PsychAI RA 完整项目快照** | [`project_state_tutorial2_complete.json`](./project_state_tutorial2_complete.json) |
| **工具实算 300-DPI 论文图表（PNG + SVG）** | [`psychai_outputs/figures/`](./psychai_outputs/figures/) |

---

## 三步骤快速复现指南

1. **安装并启动 PsychAI Research Assistant**（独立仓库：[`psychai_ra`](https://github.com/8n98324n/psychai_ra)）：
   - 需 Python 3.10+ 与科学计算库（`numpy pandas scipy scikit-learn statsmodels matplotlib seaborn`）。
2. **一键导入本教学项目至 PsychAI Research Assistant**：
   - **Windows**：双击运行 [`import_into_psychai.bat`](./import_into_psychai.bat)
   - **macOS / Linux / WSL**：终端运行 `python import_into_psychai.py`（或 `./import_into_psychai.sh`）
3. **打开并逐项检视或重跑**：
   - 启动 PsychAI Research Assistant（`http://127.0.0.1:8769/?profile=psychai_ra`），点击顶部 **「重载（Reload）」**，在项目下拉菜单选择 **`Tutorial 2: Multimodal LLMs for Psychological Small-Sample Learning (Psych-SSL V4)`**。
   - 按 [`TUTORIAL_ZH.md`](./TUTORIAL_ZH.md) 逐步检视或重跑 18 张分析卡片（步骤 2.1）与 6 张跨 CSV 论文实证图（步骤 2.2）。
