> **Part II: PsychAI Scientist Complete Workbench User Manual (Setup, Stages 1–6 & All Platform Features)** | [Back to Table of Contents](./00_Table_of_Contents.md)

# Chapter 9 User Manual for Pre-Research Design, Data Mounting, and Stage 4.1 Analysis Scheduling (Stages 1 to 4.1)

## 9.1 Stages 1.1 to 1.2: From Everyday Observation to Scientific Questions

### 9.1.1 Ideation Dialogue: Seeking Theoretical Tension

"That people say one thing and mean another" is common knowledge; for it to become a research question, there must at minimum be competing theoretical expectations, measurements capable of distinguishing them, and discriminating results that bear on theory. The ideation dialogue in Stage 1.1 probes these three points layer by layer. The teaching case dialogue asks in sequence: when verbal and bodily signals are inconsistent, which is closer to true arousal? If bodily signals are more accurate, can human observers and language models detect this inconsistency? If a single signal is too noisy, can integrating multiple channels compensate? These three questions correspond to H2, H3, and H4, respectively, while Study 1 answers a more fundamental premise: what is the structure of individual differences in personality and emotional susceptibility? Each study is driven by the limitations of the previous one—precisely the logic expressed by the two return arrows in Figure 1-1.

There is a simple criterion for testing theoretical tension: if the results contradict your hypothesis, will you still have learned something valuable? If a contrary result only makes you feel that "the experiment failed," the question remains at the level of verifying common knowledge.

### 9.1.2 Cross-Database Search and the "One Slot, One Reference; 1-to-1 Citation Synchronization" Principle

Stage 1.2 searches across multiple academic databases, storing each candidate reference in an independent citation slot. One slot, one reference means that each slot corresponds to exactly one reference verifiable via DOI or an authoritative index; 1-to-1 citation synchronization means that a one-to-one correspondence exists between the in-text citation set C and the reference list set R, that is, |C \setminus R| = 0 and |R \setminus C| = 0. This principle addresses a risk peculiar to the language-model era: model-generated references may appear plausible yet not exist. The platform stipulates that citation slots can only be filled by search results, and the writing module can only cite existing slots; when body text or a slot is deleted, the platform flags the resulting orphaned items. Journal editors increasingly use automated tools to verify DOIs, and a single unresolvable reference is enough to undermine an editor's trust in the entire manuscript.

## 9.2 Stages 1.3 to 1.4: Introduction, Value Cards, and Hypothesis Ranking

### 9.2.1 Writing Craft for the Funnel-Style Introduction

The introduction starts from a macro-level theoretical problem, gradually narrows to a specific knowledge gap, and finally lands on the present study's questions and hypotheses. The platform enforces three norms here. First, pure prose: the introduction is an argument, and bulleted writing severs the causal links between sentences. Second, zero boldface: boldface draws attention to isolated keywords rather than to the chain of argument. Third, concept-first rather than dataset-first: the introduction discusses constructs such as "the dissociation between speech and physiological arousal under social-evaluative pressure," not "we have a video library of 120 trials." A dataset-centered introduction leads readers to regard the work as a study conducted because "we had data on hand, so we ran some analyses."

### 9.2.2 Research Value Cards and Hypothesis Coverage Mapping

Before finalizing the introduction, researchers write value cards V1 to Vn, each stating in one or two sentences a specific theoretical, methodological, or applied contribution. The platform constructs a coverage matrix M from these, where M_jk = 1 indicates that value V_j is supported by hypothesis H_k. The coverage check requires at least one 1 in every row (no empty contributions) and at least one 1 in every column (no orphan hypotheses). In the teaching case, "revealing the validity blind spot of self-report under social-evaluative pressure" is supported by H2, "testing the limits of humans and language models in detecting masked emotion" by H3, and "verifying the incremental validity of multi-channel integration" by H4, while H1 provides the individual-differences foundation for the remaining values.

### 9.2.3 Why Hypotheses Are Ordered by Theoretical Importance Rather Than Experimental Sequence

Numbering hypotheses by experimental sequence reflects the researcher's work schedule rather than the paper's argumentative structure. Readers treat the first hypothesis they encounter as the core claim; if the most important theoretical claim is placed fourth, reviewers will misjudge where the paper's contribution lies. In multi-study papers, study numbering may follow logical progression, but sub-hypotheses within a study and the order of discussion across studies should be organized by theoretical importance.

### 9.2.4 Hypothesis Elo Ranking

Theoretical importance is difficult to score directly, so the platform uses pairwise comparisons, borrowing the Elo (1978) dynamic rating system commonly used in chess: multiple language-model reviewers judge which of two hypotheses is more important along three dimensions—novelty, falsifiability, and contribution to the core question. Before each match, the system first estimates the expected win rate from the two hypotheses' current rating difference; after the match, it dynamically adjusts both ratings according to the gap between the actual win/draw/loss outcome and the expected win rate, multiplied by the update step K—an upset victory over a high-rated hypothesis adds more points, while an expected victory over a low-rated hypothesis adds fewer. Both humans and models are better at answering "which is more important, A or B?" than "is A a 7.3 or a 7.8?" After multiple rounds of comparison the ratings converge, and researchers determine the presentation order accordingly. Elo results are only suggestions; when they conflict with the researcher's theoretical judgment, one should reflect on the cause of the conflict rather than comply mechanically.

### 9.2.5 Automatic Compliance Check for Zero Dataset Names

To enforce concept-first writing, the platform compiles the data document names, variable names, and internal codes registered in the project into a banned-word list D, and scans the introduction and hypothesis text T sentence by sentence; if T ∩ D ≠ ∅, a violation is flagged. For example, if a hypothesis statement contains `master_metadata.csv` or `arousal_group`, it will be required to be rewritten in construct terms such as "emotional arousal level."

### 9.2.6 Multi-Model Target-Journal Acceptance-Rate Iteration Curve

Before finalizing, the platform asks multiple language models to act as target-journal reviewers, giving an acceptance-probability estimate p_m,t for the t-th draft, and plots the iteration curve of the mean p_t = \frac1M\sum_m=1^M p_m,t together with inter-model dispersion. When the improvement between adjacent rounds p_t - p_t-1 falls below a preset threshold, or inter-model disagreement continues to widen, the platform recommends stopping iteration. This curve is used to judge whether revisions are still producing substantive improvement, not to predict the true acceptance rate: the models' estimates are uncalibrated and only compare the relative merits of different versions under a consistent standard; multiple models are used to reduce single-model bias. Writing the curve's values into a cover letter as the true acceptance rate is a misuse.

## 9.3 Stages 2.1 to 2.3: Execution SOP, Research Methods, and Preregistration

### 9.3.1 Division of Labor Between the Author-Version Execution SOP and the Paper's Methods Section

The two documents describe the same study but address different readers. The author-version SOP is for laboratory operators and must be written so that it can be followed step by step: device power-on order, synchronization of cameras and thermal imagers, verbatim instructions, inter-trial rest duration, document naming rules, and handling and logging of equipment failures. For Study 2, for example, the SOP must specify the presentation order of the 120 trials, the procedure for independent coding by three raters, and the acquisition and alignment of the nine channels.

The methods section of the paper is for reviewers and replicators; it must describe the design, participants, materials, procedure, and analysis plan, and strictly obey one rule: no results whatsoever. A sentence such as "Because AU26 performed best, we selected it as the primary indicator" is circular reasoning that uses results to justify methodological choices, and it will make reviewers suspect that indicators were chosen post hoc. All justifications for choices in the methods section must come from theory or prior literature.

### 9.3.2 The Anti-p-Hacking Logic of Official Preregistration

Stage 2.3 supports OSF preregistration, the concise AsPredicted preregistration, and Registered Reports. The platform provides six core fields for OSF preregistration: research hypotheses, study design, sample size and stopping rule, measured variables and indicators, statistical analysis plan, and data exclusion criteria.

Using the formula from Section 1.1.2: the root of p-hacking is that k is invisible; preregistration fixes k at 1 for confirmatory analyses before seeing the data and leaves a timestamped record on a public platform. Analyses beyond the preregistration are not prohibited, but they must be labeled exploratory. Registered Reports go further: journals review the research question and methods before data collection and, once accepted, in principle commit to publication regardless of whether results are significant (Chambers, 2013), institutionally severing publication bias.

In multimodal research, the number of selectable features, frequency bands, time windows, and model combinations runs into the thousands, so k inflates easily; preregistration must therefore specify the primary indicators, the participant-wise cross-validation scheme, and the multiple-comparison correction method. A vague statement such as "We will use machine learning methods to predict emotional arousal" constrains almost no choices and, in reviewers' eyes, is no different from having no preregistration at all.

## 9.4 Stage 3: Raw-Data Read-Only Protection Lock and Automatic Data Inventory Scanning

### 9.4.1 Raw-Data Read-Only Protection Lock

Multimodal raw data are non-renewable; once participants leave the laboratory, a video or waveform accidentally deleted or overwritten by a preprocessing script can never be recovered. The most common accidents come precisely from the analysis scripts themselves: a filtering script that writes its output path to its input path can overwrite an entire batch of raw documents in seconds.

The read-only protection lock guards against such accidents at three levels. At mounting, the platform registers a checksum (e.g., a SHA-256 hash) h_i = H(x_i) for each raw document; during analysis, all toolboxes have read-only permission on the raw directory, and write requests are rejected and redirected to the output directory; before joint review and packaging, checksums are recomputed, and if there exists any i such that H(x_i') ≠ h_i, the raw data are judged to have been altered and packaging is blocked. In this way, "the raw data were never altered" becomes a verifiable fact rather than a verbal promise.

### 9.4.2 Automatic Data Inventory Scanning

After mounting is complete, the platform identifies documents by modality and generates an inventory recording the number of documents, the number of extractable features, and the number of samples matchable to metadata. The table below summarizes the teaching case's inventory; all values come from actual platform computation records.

| Modality | Documents | Features | Matched to Metadata |
|---|---|---|---|
| Facial expression | 36 | 28 | 6 |
| Speech acoustics | 72 | 29 | 6 |
| Text transcripts | 36 | 15 | 216 |
| Eye tracking | 24 | 14 | 4 |
| Thermal imaging | 20 | 12 | 20 |
| Posture | 24 | 9 | 4 |
| Gait | 20 | 9 | 20 |
| ECG | 20 | 9 | 20 |
| Electrodermal activity | 20 | 3 | 20 |
| EEG | 20 | 17 | 20 |

This inventory exposes a key problem early: facial, speech, eye-tracking, and posture modalities have only 4 to 6 matched samples, and AU26's r = -.834 in Study 2 rests on only 6 matched samples. Seeing this at Stage 3 allows researchers to decide before analysis whether to collect supplementary data, adjust matching rules, or mark these modalities as exploratory in the preregistration; discovering it only at the writing stage often leaves no option but to gloss over it in the limitations. Stage 4.3 later listed "insufficient sample size and statistical power in Study 2" as one of the main counter-hypotheses, and its root lies in this inventory.

The inventory also reports the basic structure of the data. The arousal grouping variable in the metadata document has two classes, N = 120, a class imbalance ratio of 2.00:1, and a normalized Shannon entropy of 0.92. This reminds researchers that classification models must report not only accuracy but also Macro-F1 and Cohen's κ; otherwise a model that always predicts the majority class can still reach an accuracy of about 0.67.

### 9.4.3 `psychai_outputs/` Output Isolation Specification

All derived documents are written to `psychai_outputs/` and organized into subdirectories by purpose: `figures/` holds unimodal analysis figures, `multimodal_fusion/` holds fusion comparison figures, `stage4_viz/` holds paper figures drawn in Stage 4.2, and `unimodal_text/` holds text analysis results. Output isolation has three benefits: the raw and output directories are physically separated, making the read-only lock easy to enforce; deleting the entire `psychai_outputs/` and re-running should yield identical results, which is itself a reproducibility check; and packaging can clearly distinguish raw data from regenerable analysis products, handling them separately according to journal and data-repository requirements.

### 9.4.4 APA 7 Report Sentence Examples

> Missing-value diagnostics on the trait dataset (N = 231, 5 variables) detected 0 missing cells. Outlier screening using the IQR criterion identified 26 extreme values, which were winsorized to boundary thresholds while preserving all participants. The arousal grouping variable (N = 120) showed an imbalance ratio of 2.00:1 (normalized Shannon entropy = 0.92); classification performance was therefore reported with Macro-F1 and Cohen's κ in addition to accuracy.

Chinese version: "特质数据集（N = 231，5 个变量）的缺失值诊断未检出缺失单元。依据 IQR 准则检出 26 个极端值，以缩尾法处理至边界阈值，未剔除任何被试。唤醒分组变量（N = 120）的类别不平衡比为 2.00:1（归一化香农熵 = 0.92），因此分类表现除准确率外另报告 Macro-F1 与 Cohen's κ。" Note that the report sentence uses construct names rather than document names, consistent with the norm in Section 2.2.5.

### 9.4.5 Common Pitfalls and Reviewer-Proofing Points

First, archiving preprocessed data as if it were raw data. If what is submitted is a filtered, winsorized, or standardized version, no one can check whether the preprocessing decisions were reasonable. Second, ignoring match rates. Speech has 72 documents but only 6 matched to metadata; the sample size reported in the paper must be the matched sample size that actually entered the analysis. Third, standardizing or selecting features on the full sample before splitting cross-validation folds—this is the leakage described in Section 1.1.3; Stage 3 should explicitly register participant IDs as the grouping key, preparing for group-disjoint cross-validation in Stage 4.

---

## Summary of This Part

Chapter 1 explained three structural risks of the traditional research workflow, along with the five design principles and six-stage workflow the platform uses to address them. Chapter 2 discussed the three stages before analysis begins: Stage 1 turns everyday observations into hypotheses with theoretical tension, ranked by importance; Stage 2 writes the design into an execution SOP, a methods section, and a preregistration; Stage 3 mounts raw data under read-only protection and inventory scanning. The shared purpose of the three stages is to fix, before seeing results, all decisions that could affect conclusions. Once readers enter the toolbox in Part 2, they will find that whether analysis results are credible is largely determined in these three stages.

## References

Chambers, C. D. (2013). Registered reports: A new publishing initiative at Cortex. *Cortex, 49*(3), 609–610. https://doi.org/10.1016/j.cortex.2012.12.016

Elo, A. E. (1978). *The rating of chessplayers, past and present*. Arco.

Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), 100804. https://doi.org/10.1016/j.patter.2023.100804

Paulhus, D. L. (1984). Two-component models of socially desirable responding. *Journal of Personality and Social Psychology, 46*(3), 598–609. https://doi.org/10.1037/0022-3514.46.3.598

Simmons, J. P., Nelson, L. D., & Simonsohn, U. (2011). False-positive psychology: Undisclosed flexibility in data collection and analysis allows presenting anything as significant. *Psychological Science, 22*(11), 1359–1366. https://doi.org/10.1177/0956797611417632

## 9.5 Detailed Guide to Extended Practical Features for Stages 1 to 3

Beyond the core workflow, Stages 1 to 3 include several specialized tools that enhance research efficiency and methodological rigor:

1. **Existing Manuscript Import and Attachment Parsing (`/api/stage1/import-manuscript`, `/api/chat/parse-attachment`)**: In the Stage 1.1 ideation dialogue, you can drag in PDF, Word, Markdown, or data-description documents directly; the system automatically parses the full text and extracts core constructs. If an old draft exists, it can be imported directly to generate a structured research dossier.
2. **Introduction Citation Authenticity Audit (`/api/stage1/audit-intro-citations`)**: Before finalizing the introduction in Stage 1.3, clicking "Citation Audit" automatically checks whether every in-text `(Author, Year)` citation corresponds one-to-one with the reference list, flagging orphan citations, year mismatches, or suspected fabricated references—safeguarding academic integrity.
3. **Public Dataset Acquisition and "Design–Data Match Diagnosis" (`/api/stage3/acquire-dataset`, `/api/stage3/compare-design-datasets`)**: After mounting data in Stage 3, the system not only supports access to raw files via local upload or path binding, but also compares the Stage 2 experimental design variables against the actually mounted Stage 3 data columns in one click, automatically flagging "indicators required by the design but missing from the data" or "sample-size and statistical-power gaps," thereby eliminating structural mismatches before analysis begins.

## 9.6 Stage 4.1 Data Analysis Scheduling Center: User Guide to AI-Suggested Orchestration and the Manual Operation Area

Upon entering Stage 4.1, the interface adopts a two-column collaborative layout: **left column "4.1 Data Analysis Results Overview (Zero Fake Data)" + right column "Analysis Scheduling Operation Area"**:

1. **AI Analysis Suggestions and Controlled Toolbox Dialogue (`/api/stage4/toolbox-chat`, `/api/stage4/diagnose`)**: Switch to the "AI Analysis Suggestions" tab; based on the hypotheses and variable lists locked in Stages 1–3, the system automatically recommends a sensible analysis sequence (unimodal → deep learning/NLP/CV → large models and multimodal fusion → traditional mechanistic statistics and machine learning), and supports fine-tuning parameters and diagnosing data anomalies through natural-language dialogue.
2. **Manual Data Analysis Operation Area and Switching Among the Nine Toolboxes**: Switch to the "Manual Data Analysis" tab to directly invoke the nine toolboxes detailed in Part 1 of this manual (74 modules in total). For unimodal toolboxes, you can first use the **subfolder Scope selector (`/api/stage4/unimodal/inspect-scopes`)** to precisely specify the raw directory corresponding to a modality (e.g., restricting facial expression to `video_audio/`, gait to `gait/`, and thermal imaging to `thermal/`), completely avoiding cross-modality mis-scanning.
3. **Dual Modes of "Trial Run ≤3 Items" and "Full Execution"**: Both unimodal and computationally intensive tasks provide "Trial Run" and "Full Execution" buttons. It is recommended to first use "Trial Run (≤3 items)" to verify feature-extraction quality, visualization animations, and feature encyclopedia descriptions within seconds, and then click "Full Execution" to process the entire dataset once confirmed (the system automatically skips already trial-run samples to avoid redundant computation).
4. **Repeated Instantiation of the Same Tool Across Multiple Studies**: The same statistical tool (e.g., `anova_lmm` or `nonparam_group`) can be executed multiple times for different research questions or different dependent variables; the system automatically generates independently numbered cards (e.g., `stats_anova_lmm` and `stats_anova_lmm__2`), fully preserving the progressive analysis thread of Studies 1, 2, and 3.
5. **Four-Quadrant Classification Target Generator and Master Results Management (`/api/stage4/ml/create-quadrant-target`, `/api/stage4/master-results`, `/api/stage4/delete-card-outputs`)**: For continuous psychological scales (e.g., neuroticism × emotional suppression), the machine-learning module allows one-click splitting by median or theoretical threshold to generate binary or four-quadrant labels; all completed cards support collapsing, single-card re-running, complete deletion of corresponding disk outputs, and one-click aggregation into a master results panel for direct citation in Stage 5 paper writing.

---

[← Previous: Chapter 8](./08_Ch08_Platform_Deployment_Projects_Model_Routing_and_Hub.md) | [Table of Contents](./00_Table_of_Contents.md) | [Next: Chapter 10 →](./10_Ch10_Visualization_Falsification_and_Stage5_6_Submission.md)
