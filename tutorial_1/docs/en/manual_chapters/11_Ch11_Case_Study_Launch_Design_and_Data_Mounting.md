> **Part III: End-to-End Worked Case Study & Full Empirical Manuscript ("Words vs. Feelings")** | [Back to Table of Contents](./00_Table_of_Contents.md)

# Chapter 11　Instance Launch: From Everyday Psychological Intuition to Research Design, Preregistration, and Data Mounting (Operational Review of Stages 1 to 3)

## 11.1 Six Rounds of Ideation: From "Saying It's Fine When Criticized" to a Trilogy

The starting point is a common scenario: an employee is criticized by a supervisor in a meeting, says "It's fine, I'll revise it when I get back," yet their jaw tightens. The verification document does not include the original text of the ideation dialogue. Below, based on the hypotheses ultimately formulated (see Table 11-1), we review which problems each of the six rounds of dialogue resolved in turn.

The first round defined the phenomenon as a construct. "Saying one thing while feeling another" was rewritten as "the dissociation between verbal report and physiological arousal under social-evaluative pressure," which is precisely what Gross and John (2003) call expressive suppression. The second round probed individual differences: if people differ in their tendency to conceal, one must first characterize the structure of personality and emotional susceptibility, and Study 1 (questionnaire) arose from this. The third round pointed out that self-report is itself subject to social desirability, so questionnaires alone cannot answer "how much arousal is really occurring"; the project therefore turned to objective laboratory measurement, and Study 2 arose from this. The fourth round probed applied value: if bodily signals leak emotion, can human coders and large language models read them out? This round gave rise to the sub-question of "human–machine blind spots in reading others." The fifth round noted noise in single channels: when matched samples are small, the effect of any single indicator is highly unstable, so multiple cross-channel integration strategies need to be compared, and Study 3 arose from this. The sixth round conducted a falsifiability check, writing for each hypothesis "what result would count as a refutation"—for example, if fusion does not outperform the best unimodal model, H4 is falsified.

These six rounds of dialogue embody the standard set out in Chapter 2: every study is driven by the limitations of the preceding study, and contrary results are equally informative.

## 11.2 Stage 1.4: Emotion Value Score Rises from 76.0 to 89.3

Stage 1.4 targeted the journal Emotion, with multiple models acting as reviewers and assigning scores. Platform run records show a mean score of 76.0 in the first round and 89.3 in the second. Following the specification in Section 2.2.6, these two values are used only to compare the relative merits of two versions under the same set of criteria and must not be treated as estimates of acceptance probability.

What changed between the two rounds can be inferred from how the finalized hypotheses were written. First, the introduction shifted from a dataset-centered framing such as "we collected ten classes of signals" to a main thread built on the theoretical tension of "dissociation between verbal report and physiological arousal." Second, the hypotheses were reordered by theoretical importance, and each hypothesis stated its competing expectation—for example, H4 explicitly predicted that equal-weight late fusion would decline due to dilution by weak channels, which made the hypotheses falsifiable. Third, document names and variable names were removed from the main text, passing the zero-dataset-name check. The score improvement came mainly from changes in argumentative structure rather than from wording polish. If the next round's improvement falls below the preset threshold, iteration should stop and the project should move to Stage 2.

## 11.3 Stage 2: SOP and Six-Field OSF Preregistration

The author-version SOP specified the presentation order of the 120 trials in Study 2, the procedure by which three coders independently rated arousal, and group-disjoint 3-fold cross-validation using participant ID as the grouping key. The six fields of the OSF preregistration were completed according to Table 11-1, with the hypothesis text taken from the knowledge-state document of Stage 4.3.

Table 11-1　Key Points of the Six-Field OSF Preregistration

| Field | Key Points Entered in This Case |
|---|---|
| Research hypotheses | H1: Personality exhibits a robust multifactorial structure; sociability and impulsivity directly predict extraversion without mediation by agreeableness; neuroticism and trait anxiety predict depression across samples. H2: Under social-evaluative pressure, facial muscle activity and facial temperature gradients reveal suppressed arousal more sensitively than neutral linguistic features. H3: Human coders show limited agreement, and uncalibrated large language models produce systematic low-arousal misjudgments with overconfidence. H4: Early fusion and attention fusion outperform the best unimodal and metadata models, whereas equal-weight late fusion declines due to dilution |
| Research design | Study 1: cross-sectional questionnaire; Study 2: laboratory multi-channel within-participant design; Study 3: fusion decoding comparison |
| Sample size and stopping rules | Questionnaires N = 500, 231, 301; trial metadata N = 120; fusion N = 36 |
| Measured variables | EPI, BFI, BDI, trait anxiety; ten classes of raw channels; binary arousal grouping |
| Statistical analysis plan | Hierarchical regression, bootstrap mediation, SEM, Holm and BH-FDR correction; participant-grouped disjoint cross-validation; primary metrics ROC-AUC, Macro-F1, κ |
| Exclusion criteria | Winsorize by the IQR criterion without excluding participants; documents failing signal-quality checks are logged but not deleted |

## 11.4 Stage 3: Mounting `PsychAI_OmniDemo_v1`

Stage 3 mounted the read-only `PsychAI_OmniDemo_v1` demonstration data package as the raw data source. Here the nature of the teaching benchmark must be stated explicitly: this is public demonstration data bundled with the platform, not a new sample collected specifically for the "saying one thing while feeling another" hypothesis. This paper treats it as a methodological benchmark for "real computation, no fabricated data"; what it demonstrates is the workflow, and all substantive conclusions need to be replicated in new samples. The matched counts for each modality are given in the inventory in Section 2.4.2. Study 2 has only 6 matched samples for face and voice and only 4 for eye tracking and posture; this limitation runs through all subsequent interpretation.

---

[← Previous: Chapter 10](./10_Ch10_Visualization_Falsification_and_Stage5_6_Submission.md) | [Table of Contents](./00_Table_of_Contents.md) | [Next: Chapter 12 →](./12_Ch12_Case_Study_Study1_Walkthrough.md)
