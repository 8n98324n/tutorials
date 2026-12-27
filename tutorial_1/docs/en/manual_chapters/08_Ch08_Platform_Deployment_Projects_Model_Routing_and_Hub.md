> **Part II: PsychAI Scientist Complete Workbench User Manual (Setup, Stages 1–6 & All Platform Features)** | [Back to Table of Contents](./00_Table_of_Contents.md)

# Chapter 8　PsychAI Scientist Platform Deployment, Project Management, Model Routing, and Efficiency Center User Manual

This chapter provides a comprehensive introduction to the foundational architecture and global support functions of the PsychAI Scientist research workbench, covering installation-free startup configuration, full-lifecycle multi-project management, dual-track cloud and local large language model routing, the built-in PDF literature reader, the personal writing style engine, long-term research memory and skill library, the public dataset management center, and full-chain log auditing, helping users establish an efficient, secure, and reproducible working environment before entering specific research stages.

## 8.1 Platform Startup, Data Directory Configuration, and Multilingual Localization

PsychAI Scientist adopts a front-end/back-end separated, local-first architecture (listening on `http://127.0.0.1:8767` by default) and supports one-click, installation-free startup on Windows and macOS/Linux environments. All research project files, analysis outputs, and private data are by default strictly stored in the local disk directory specified by the user, and no raw data is forcibly uploaded.

1. **Local Data Directory Configuration (`launcher.local.ini` / `PSYCHAI_DATA_DIR`)**: Users can specify a unified project root directory in the startup configuration (`projects/`, `config/`, etc. are all located under this directory). The system automatically performs bidirectional mapping between Windows and WSL paths, ensuring seamless read/write access for cross-system scripts and visualization engines.
2. **Global Multilingual Switching and Automatic Terminology Localization**: The upper-right corner of the interface supports one-click switching among **Simplified Chinese (`zh-CN`)**, **Traditional Chinese (`zh-TW`)**, and **English (`en`)**. The back end includes the `psychai.i18n` localization engine. When the interface language is set to Simplified Chinese, the system automatically converts all `/api/` responses (including Stage 4 toolbox results, error messages, chart labels, and academic terminology such as "dependent variable / participant / folder / frequency band / complexity") into standard Simplified Chinese in real time, completely eliminating mixed simplified/traditional characters and missing-glyph (tofu) issues in charts.
3. **Health Check and Local File Browsing**: The back-end connectivity status is monitored in real time via `/api/health`, and zero-copy direct preview of local datasets, audio, video, and high-resolution figures is enabled through native system directory and file pickers (`/api/fs/pick-folder`, `/api/fs/pick-file`, `/api/fs/list-folder`).

## 8.2 Multi-Project Management and "Reverse Hydration of Prior Stages from an Existing Manuscript"

The left side of the workbench provides a multi-project switching and management panel (`/api/projects`, `/api/projects/delete`):

1. **Creation, Cloning, and Isolation**: Each research project has an independent folder and a `project_state.json` state snapshot. Complete copying of an existing project is supported for conducting control-group experiments or teaching demonstrations, avoiding damage to original research records.
2. **Front-End/Back-End Anti-Overwrite State Synchronization**: Each time a project is loaded, the system automatically compares the local browser cache with the back-end `project_state.json` in terms of card count, update time, and Stage 4.3/5.5/5.6 completion, always taking the more complete and more recent back-end empirical record as authoritative, thereby preventing data loss upon refresh.
3. **Reverse Hydration of Prior Stages from an Existing Paper (`/api/project/hydrate-prior-stages`)**: For researchers who already have a draft or semi-finished manuscript, the system supports importing the existing document and automatically extracting the research question, theoretical hypotheses, variable definitions, and experimental design in reverse, filling the structured fields of Stage 1 through Stage 2 with one click and directly connecting to Stage 4 data analysis or Stage 5 polishing and submission.

## 8.3 Dual-Track Large Model Routing (Cloud API + Local Open-Source/CLI) and Transparent Cost Management

In the upper-right corner under "Model Settings" (`/api/settings/models`, `/api/settings/test-model`, `/api/pricing/catalog`), users can flexibly assign inference backends to different research tasks:

| Backend Type | Typical Configuration and Applicable Scenarios | Privacy and Cost Characteristics |
| :--- | :--- | :--- |
| **Cloud Commercial API** | Supports mainstream interfaces such as DeepSeek, OpenAI, Anthropic Claude, and Google Gemini; suitable for literature synthesis, introduction drafting, multi-model joint review, and English academic polishing | Billed by token; the system includes a real-time price catalog and estimates costs before execution |
| **Local Open-Source / LAN SSH Models** | Supports local Ollama / vLLM deployment or connection to laboratory GPU servers (e.g., Qwen, Llama, multimodal vision models); suitable for local inference involving private faces, speech, or clinical data | Cost is `$0.00`; raw data never leaves the intranet |
| **Local Proprietary CLI Engines** | Supports connecting to locally authorized AI CLI tools to perform complex long-text orchestration and code auditing at zero additional API cost | Shares subscription quota; suitable for long-form writing and multi-turn code debugging |

All API keys are managed through local secure storage and automatically redacted in logs (masking sensitive fields such as `api_key`, `token`, and `authorization`). After configuration, users can click "Test Connection" to verify response latency and model availability with one click.

## 8.4 Built-In Literature Reader (PDF Reader)

To meet the needs of literature review and methodological verification, the platform includes a native PDF intensive-reading workspace (`/api/reader/list-pdfs`, `/api/reader/pdf-page`, `/api/reader/translate`, `/api/reader/chat`, `/api/reader/save-notes`):

1. **Page-by-Page High-Resolution Rendering and Bilingual Side-by-Side Translation**: Directly scans PDF files in the project literature library, supporting page-by-page viewing and one-click academic Chinese translation while preserving technical terminology and statistical symbols.
2. **AI Intensive-Reading Dialogue Anchored to the Current Page**: While reading any page, users can ask the AI follow-up questions about experimental paradigm details, statistical model specifications, or similarities and differences relative to the study's hypotheses; the system automatically injects the current page text as context.
3. **Structured Literature Note Accumulation**: Supports one-click saving of distilled theoretical viewpoints, effect-size benchmarks, and methodological limitations to the project literature notes library for direct citation in Stage 1.3 introduction writing and the Stage 5 discussion section.

## 8.5 Personal Writing Style Engine (Personal Writing Style)

To avoid the uniform "machine flavor" of AI-generated text, the system provides a dedicated personal writing style learning and injection engine (`/api/writing-style/upload`, `/api/writing-style/synthesize`, `/api/writing-style/chat`, `/api/writing-style/save-skill`):

1. **Upload Personal Representative Works**: Users can upload 1 to 5 of their own published or satisfactory academic papers/manuscripts as style samples (samples can be added or deleted at any time via `/api/writing-style/delete-sample`).
2. **Multi-Dimensional Style Profile Extraction**: The system automatically analyzes the samples' sentence rhythm, argumentation logic, transition-word preferences, methodological reporting density, and degree of academic restraint, synthesizing an editable "Personal Writing Style Skill Card."
3. **One-Click Global Injection**: When drafting the Stage 1.3 introduction, Stage 2.2 methods, and Stage 5 full text, checking "Enable Personal Writing Style" causes the prompt pipeline to automatically inject this style profile, making the final manuscript closely match the scholar's individual academic tone.

## 8.6 Long-Term Research Memory, Personal Skill Library, and Fine-Tuning Data Export

Through the "Long-Term Memory and Skill Center" (`/api/memory`, `/api/memory/add`, `/api/memory/analyze`, `/api/memory/toggle`, `/api/memory/export-finetune`), the platform enables cross-project accumulation of experience:

- **Toggleable Research Rule Memory**: Users can store frequently used statistical reporting conventions (e.g., "always apply Holm-Bonferroni correction," "reject over-inference from small samples"), target journal preferences, or common reviewer concerns as permanent memory entries, and enable or disable them per project at any time.
- **Human-AI Collaborative Fine-Tuning Data Accumulation**: When users revise AI drafts or review analysis suggestions, the system can optionally export high-quality "original draft → expert revision" pairs as a standard JSONL fine-tuning dataset, facilitating subsequent training of domain-specific small models in the laboratory.

## 8.7 Public Dataset Center, Full-Chain Log Auditing, and Autonomous Agents

1. **Public Dataset Management Center (`/api/datasets`, `/api/datasets/check-status`, `/api/datasets/keys`)**: Centrally registers the paths, modality composition, participant scale, and access credentials of local and public multimodal datasets, verifies disk mount status with one click, and avoids redundant downloads across projects that consume storage.
2. **Full-Chain Activity Logs and Error Diagnostics (`/api/logs`, `/api/logs/export`, `/api/feedback/diagnostics`)**: The back end automatically records every data scan, analysis card run, elapsed time (millisecond-level), and parameter snapshot, supporting one-click export of complete audit logs or generation of a de-identified diagnostic package, meeting top-journal requirements for computational process traceability.
3. **Autonomous Agent Execution Entry (`/api/agent/run`)**: Supports delegating cross-step composite research tasks (e.g., "automatically inspect for missing data and sequentially run preprocessing and reliability/validity testing") to a controlled agent for execution, while retaining complete human review checkpoints at every step.

---

[← Previous: Chapter 7](./07_Ch07_Machine_Learning_and_Reinforcement_Learning.md) | [Table of Contents](./00_Table_of_Contents.md) | [Next: Chapter 9 →](./09_Ch09_Research_Design_Data_Mounting_and_Stage4_1_Scheduling.md)
