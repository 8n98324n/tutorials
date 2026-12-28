<div align="right"><sub>版本：<b>v1.0.0</b> · 最后更新：<b>2026-12-27</b></sub></div>

<div align="center">

# 教学范例 1：PsychAI Scientist 端到端多模态计算心理学完整复现包

**实战案例：《“口是心非”的情绪：社交评价压力下情绪掩饰的人格前因、客观身心泄露与跨通道识别》**

[English](./README.md) | [繁體中文](./README.zh-TW.md) | **简体中文**

</div>

---

## 简介

本目录为 **PsychAI Scientist** 官方旗舰实战案例（对应工作台内「教学范例2：多模态数据分析」）的完整零造假复现包，提供。本项目由北京师范大学湾区应用心理学院人工智能与积极心理课题组刘世群老师（[个人网页](https://basaps.bnu.edu.cn/szdw/zrjs/fg/ae50d47a263f4df38ab9fb3bac33f336.htm)）制作。主要提供：

- **三语完整 15 章使用手册与算法原理指南**（英文、繁体中文、简体中文，均包含分章 Markdown 与无参考文献独立高清 PDF）；
- **一键公开原始数据集重建脚本**（`download_data.py/.bat/.sh`）与**已组装完成的双轨云端下载源**（Google Drive 与百度网盘）；
- **完整可投稿三研究实证论文成稿**（49 幅真实工具输出图表、6 张 APA 三线表）与完整项目状态快照（`project_state_backup_complete.json`）。

---

## 在线电子书与文档导航（简体中文版）

| 资源类型 | 链接 |
| :--- | :--- |
| **📖 在线电子书（简体中文版）** | **[https://8n98324n.github.io/tutorials/zh/](https://8n98324n.github.io/tutorials/zh/)** |
| **15 章使用手册（Markdown）** | [`docs/zh-CN/manual_chapters/00_目录与手册导航.md`](./docs/zh-CN/manual_chapters/00_目录与手册导航.md) |
| **15 份独立 PDF（无参考文献）** | [`docs/zh-CN/manual_pdfs/`](./docs/zh-CN/manual_pdfs/) |
| **完整手册合订本** | [`PsychAI_Scientist_User_Manual_and_Principles_zhCN.md`](./docs/zh-CN/PsychAI_Scientist_User_Manual_and_Principles_zhCN.md) |
| **完整实证论文成稿** | [`PsychAI_Tutorial1_Full_Manuscript_zhCN.md`](./docs/zh-CN/PsychAI_Tutorial1_Full_Manuscript_zhCN.md) |

> 三种语言版本共享同一份 [`psychai_outputs/`](./psychai_outputs/) 下的 49 幅真实输出图件（零重复占用空间）；所有原始数据集与 CSV 特征表均已通过 `.gitignore` 严格排除不上传。

---

## 三步完整复现指南

### 第一步：获取原始多模态数据集（`PsychAI_OmniDemo_v1`）

#### 方式 A：直接下载已组装好的完整教学数据集（推荐）

| 下载源 | 链接与说明 |
| :--- | :--- |
| **Google Drive（海外 / 学术网推荐）** | https://drive.google.com/drive/folders/1efSXGLqV9Rih1O4u_TqVUrr76HRvxc2u?usp=sharing |
| **百度网盘（中国大陆推荐）** | https://pan.baidu.com/p/s/11aAWtjZWU7pW8ZsauXPLgQ?pwd=bv2t （提取码：`bv2t`） |

下载后解压为 `PsychAI_OmniDemo_v1/` 目录即可（推荐存放于 PsychAI Scientist 的 `datasets_downloads/PsychAI_OmniDemo_v1`）。

#### 方式 B：从各公开原始来源一键脚本重新下载并本地组装

- **Windows 用户**：双击运行 `download_data.bat`（或在终端执行 `python download_data.py`）
- **macOS / Linux 用户**：在终端执行 `bash download_data.sh`（或 `python3 download_data.py`）
- 可通过 `--out-dir /your/data/path` 指定自定义下载路径。

### 第二步：在 PsychAI Scientist 中挂载数据并复现

1. 下载并启动 [PsychAI Scientist](https://github.com/8n98324n/PsychAI_Scientist)（Windows 双击 `start_psychai_scientist.bat`；macOS 双击 `Start_PsychAI_Scientist.command`），浏览器打开 `http://127.0.0.1:8767`。
2. **从零亲手复现**：新建项目 → 在阶段 3 挂载 `PsychAI_OmniDemo_v1` → 对照第 11–14 章逐步完成研究一至研究三全部 75 项实证分析。
3. **直接检视完整成品**：将 `project_state_backup_complete.json` 导入项目目录即可浏览完整分析卡片、3D 脑电曲面与论文成稿。

### 第三步：查阅算法原理、工作台操作与论文成稿

- **第 1–7 章**：九大分析工具箱（74 项模块）算法原理与读图指南。
- **第 8–10 章**：PsychAI Scientist 全流程工作台操作手册（部署、多模型路由、PDF 精读器、个人写作风格、PaperPush 与 Rebuttal 返修）。
- **第 11–15 章**：三研究实操复盘与完整可投稿论文成稿。

---

## 第三方开源授权与版权宣告

本项目整合、封装或改写参考了多项开源科研项目与工具函数库，包括 **ASReview**（Apache-2.0）、**OpenScientist**（Apache-2.0）、**BabelDOC**（AGPL-3.0）、**PaperPush**（GPL-3.0）、**IS2AI 红外热成像地标**（MIT）、**MediaPipe**（Apache-2.0）、**PyMuPDF**（AGPL-3.0）、**openSMILE**（Python 封装为 MIT，但底层引擎仅限**非商业学术研究免费使用**，商业用途需另向 audEERING GmbH 获取授权），以及公开教学数据集（**CREMA-D** ODbL v1.0、**BIDMC** ODC-By v1.0、**NeuroKit2** MIT、**GoEmotions** Apache-2.0、**KTH / UCI EEG** 学术研究授权）。

- 所有改写或整合自 Apache-2.0、MIT、BSD、GPL-3.0 与 AGPL-3.0 项目的模块均与本仓库授权条款完全兼容，并依法保留原作者版权声明与修改说明（不代表原作者或机构的背书）。
- 公开数据集一律保留其原始授权条款，**不适用**本仓库的代码开源协议，仅供学术研究与教学示范。
- 完整第三方开源软件、预训练模型与数据集授权清册请见 [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)。
