<div align="right"><sub>版本：v1.0.0 · 最后更新：2026-12-27</sub></div>

<div align="center">

# PsychAI Scientist 官方教学范例库

端到端可复现多模态科研工作流、完整算法手册与公开数据集一键脚本

[English](./README.md) | [繁體中文](./README.zh-TW.md) | 简体中文

</div>

---

## 简介

本仓库收录 [PsychAI Scientist](https://github.com/8n98324n/PsychAI_Scientist) 与核心 [`psychai`](https://github.com/8n98324n/psychai) Python 库的官方实战教学、完整使用手册、公开数据集一键重建脚本与已验证图表。本项目由北京师范大学湾区应用心理学院人工智能与积极心理课题组刘世群老师（[个人网页](https://basaps.bnu.edu.cn/szdw/zrjs/fg/ae50d47a263f4df38ab9fb3bac33f336.htm)）制作。

> 📖 在线电子书（简体中文版）：直接在浏览器阅读完整 15 章使用手册、算法原理指南与端到端实战案例：[https://8n98324n.github.io/tutorials/zh/](https://8n98324n.github.io/tutorials/zh/)

## 教学范例目录

| 目录 | 主题 | 核心内容 | 在线电子书与资源 |
| :--- | :--- | :--- | :--- |
| [`tutorial_1/`](./tutorial_1/) | 端到端多模态计算心理学实战（《“口是心非”的情绪》） | 15 章完整使用手册与算法原理指南、阶段 4.1 九大工具箱 74 模块、十通道原始感测数据、49 幅真实图表与三研究完整论文 | [📖 在线电子书（简中）](https://8n98324n.github.io/tutorials/zh/) · [复现说明](./tutorial_1/README.zh-CN.md) · [分章 PDF](./tutorial_1/docs/zh-CN/manual_pdfs/) |
| [`tutorial_2/`](./tutorial_2/) | PsychAI RA 全英文数据分析与多表组合出版级作图实战（*Psych-SSL V4* 三研究） | 全英文实算（心理测量 3 + 传统统计 5 + 机器学习 4 + 大模型 4）＋ Step 2.2 多 CSV 组合绘图 (`DATA_PATHS`) 实算产出 5 幅 300-DPI 出版级组合图、一键导入 PsychAI RA | [📖 Online Book (EN)](https://8n98324n.github.io/tutorials/t2_overview/) · [English Guide & Import](./tutorial_2/README.md) · [Figure Cookbook (EN)](./tutorial_2/docs/Tutorial2_Figure_and_Analysis_Guide_en.md) |

## 快速开始

1. 下载并一键启动 [PsychAI Scientist](https://github.com/8n98324n/PsychAI_Scientist)（Windows 双击 `start_psychai_scientist.bat`；macOS 双击 `Start_PsychAI_Scientist.command`）。
2. 打开 [在线电子书（简体中文版）](https://8n98324n.github.io/tutorials/zh/) 或前往 [`tutorial_1/README.zh-CN.md`](./tutorial_1/README.zh-CN.md) 获取 `PsychAI_OmniDemo_v1` 数据集（支持 Google Drive、百度网盘或一键脚本重建）并按手册复现。

## 第三方开源授权与版权宣告

本项目整合、封装或改写参考了多项开源科研项目与工具函数库，包括 **ASReview**（Apache-2.0）、**OpenScientist**（Apache-2.0）、**BabelDOC**（AGPL-3.0）、**PaperPush**（GPL-3.0）、**IS2AI 红外热成像地标**（MIT）、**MediaPipe**（Apache-2.0）、**PyMuPDF**（AGPL-3.0）、**openSMILE**（Python 封装为 MIT，但底层引擎仅限**非商业学术研究免费使用**，商业用途需另向 audEERING GmbH 获取授权），以及公开教学数据集（**CREMA-D** ODbL v1.0、**BIDMC** ODC-By v1.0、**NeuroKit2** MIT、**GoEmotions** Apache-2.0、**KTH / UCI EEG** 学术研究授权）。

- 所有改写或整合自 Apache-2.0、MIT、BSD、GPL-3.0 与 AGPL-3.0 项目的模块均与本仓库授权条款完全兼容，并依法保留原作者版权声明与修改说明（不代表原作者或机构的背书）。
- 公开数据集一律保留其原始授权条款，**不适用**本仓库的代码开源协议，仅供学术研究与教学示范。
- 完整第三方开源软件、预训练模型与数据集授权清册请见 [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md)。

## 授权条款

本仓库代码与文档采用 [LICENSE](./LICENSE) 授权；公开数据集保留其原始开源研究授权。

## AI 辅助开发与作者贡献说明

本项目秉持开放科学与学术透明原则，明确披露人类作者与人工智能（AI）在本教学库中的分工：

- 人类作者核心主导（刘世群 / Ivan Liu）：设计全部实战案例选题（包括《“口是心非”的情绪》三研究多模态范式）、公开基准数据集筛选与评估逻辑、15 章使用手册与算法原理大纲，并对全部实算结果与 APA 统计解读进行人工核验。
- AI 助手的角色（编写与脚本辅助）：在人类作者审阅与指导下，AI 助手协助撰写与翻译 15 章中英双语手册文本、在线电子书排版脚本及一键数据集重建脚本。
- 零造假保证：本仓库文档中的所有数值表格、统计检验结果与 300-DPI 图表（含全部 49 幅基准图）均由仓库内附带的可复现 Python 脚本实算生成，绝非大语言模型杜撰。

## 开源致谢与参考项目

本教学库中的可复现脚本与基准案例使用了以下开源数据集与科研库，特此致谢：
- 公开基准数据集：[CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D)（ODbL v1.0）与 [CHIPS Thermal Face Dataset](https://github.com/dev-chip/chips-thermal-face-dataset)，以及经典心理学公开数据集（`epi.bfi`、`sleepstudy`、`HolzingerSwineford1939`）。
- 核心科研 Python 库：[MediaPipe](https://github.com/google-ai-edge/mediapipe)、[openSMILE](https://github.com/audeering/opensmile-python)、[SHAP](https://github.com/shap/shap)、[scikit-learn](https://github.com/scikit-learn/scikit-learn)、[statsmodels](https://github.com/statsmodels/statsmodels)、[PyTorch](https://github.com/pytorch/pytorch)、[Gensim](https://github.com/piskvorky/gensim)、[jieba](https://github.com/fxsjy/jieba) 与 [Plotly](https://github.com/plotly/plotly.py)。
