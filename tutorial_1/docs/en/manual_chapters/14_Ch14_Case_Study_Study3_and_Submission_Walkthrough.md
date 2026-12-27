> **Part III: End-to-End Worked Case Study & Full Empirical Manuscript ("Words vs. Feelings")** | [Back to Table of Contents](./00_Table_of_Contents.md)

# Chapter 14　Practical Retrospective on Study 3 and Submission Finalization: Multimodal Fusion Pitfalls, 80 Permutations of Falsification, and One-Click Packaging

## 14.1 In-Depth Pitfall Case C: Equal-Weight Dilution of Weak Modalities and Small-Sample Stacking Overfitting

Study 3 fused four modalities—face, voice, text, and thermal imaging—on a sample of N = 36. When used individually, the four modalities achieved ROC-AUCs of 0.858 for face, 0.868 for voice, 0.431 for text, and 0.127 for thermal imaging. The results of the four fusion strategies were as follows: early fusion 0.906 (0.038 higher than the best single modality), attention fusion 0.896 (0.028 higher), late fusion 0.819 (0.049 lower), and stacking fusion 0.823 (0.045 lower).

First, consider why late fusion declined. The output of equal-weight late fusion is p = \frac14\sum_m p_m. The thermal modality's AUC of 0.127 is markedly below 0.5, indicating that its direction reversed across cross-validation folds. Under equal-weight averaging, thermal imaging and near-chance text each received 25% of the weight, diluting the signal from face and voice. Attention fusion assigns weights as w_m = \exp(e_m)/\sum_k \exp(e_k); the learned allocation was 45.6% voice, 44.6% face, and 4.9% each for text and thermal imaging, effectively down-weighting the weak modalities automatically. Early fusion concatenates the features of all four modalities and feeds them to a single model, which can directly ignore noise at the feature level.

Now consider stacking fusion. Its meta-learner assigned 44.0% of the weight to thermal imaging, 40.5% to face, and only 9.2% to voice. When training a second-level model on 36 samples, the meta-learner readily fits the directionally unstable spurious signal of thermal imaging—a classic case of small-sample stacking overfitting (Varoquaux, 2018). Using 8 models to classify with metadata alone yielded AUROCs between 0.405 and 0.528 (GBDT = 0.405, logistic regression = 0.528), indicating that the fusion gain came from behavioral and physiological signals rather than from metadata.

![Figure 14-1　Overview of cross-paradigm arousal decoding performance](../../../psychai_outputs/stage4_viz/fig1_cross_paradigm_arousal.png)

Reading guide. The vertical axis of Panel A is the cross-validated ROC-AUC (N = 36), with two reference lines: the dark blue dashed line marks the best single modality at 0.868, and the light dotted line marks chance at 0.500. From left to right, the four single modalities appear first, followed by the four fusion strategies. Only attention fusion (teal) and early fusion (red) cross the dashed line; brackets above the bars indicate the gain relative to the best single modality, while the negative values inside the two light orange bars indicate the loss of late fusion and stacking fusion relative to the best single modality. The thermal imaging bar lies far below the chance line, suggesting direction reversal. Panel B requires comparing two scales: the first four light orange bars are large language model accuracies (all 0.333), and the line above them shows their self-rated confidence (0.80 to 0.81); the dashed arrow between the two visually displays the calibration deficit. The next three gray-blue bars are the AUROCs of the metadata models, all close to the chance line. The rightmost red bar repeats the early fusion value of 0.906 as a reference. Because the figure plots accuracy and AUROC on the same vertical axis, the manuscript's figure caption must explain that the two have different meanings.

## 14.2 Stages 4.2 to 4.3: Supplementary Main Figures and 80-Permutation Negative Control

Stage 4.2 produced 4 additional cross-module main figures: the overall flowchart fig0, and fig1 through fig3 cited in this chapter. They integrate results scattered across individual cards into a single argumentative framework.

The first round of falsification in Stage 4.3 did not go smoothly. The negative control card errored because it could not locate the path to the Study 1 data documentation, and the knowledge state was judged as `needs_more_falsification`. The confidence levels for each hypothesis were: H1 55, H2 40, H3 35, and H4 45. The falsification module also listed five counter-hypotheses, including the absence of permutation tests, possible overfitting given R² = 0.960, insufficient statistical power in Study 2, baseline confounding in the large language model, and the possibility that the fusion gain arose from channel leakage. After correcting the path, the permutation negative control was run. The platform run log shows that 80 permutations yielded p_perm = 0.0123.

The origin of 0.0123 is straightforward: permutation significance equals "the number of null-distribution values exceeding the observed value plus 1" divided by "the total number of permutations plus 1." Among B = 80 permutations, none reached the true observed statistic; therefore, 1/(80 + 1) ≈ 0.0123 is already the smallest p value reportable under 80 permutations, meaning the resolution of significance is truncated (Phipson & Smyth, 2010). The counter-hypothesis module recommended more than 1000 permutations. Before formal submission, the number of permutations should be increased according to this recommendation, and permutation tests should be performed individually on all key statistics for H2 through H4.

## 14.3 Stage 5: Three-Model Joint Review, PaperPush Checkup, and APA Submission Package

In Stage 5.4, three models respectively played the roles of methodologist, domain expert, and statistical reviewer to conduct a joint review of the manuscript. In this example, all three parties' opinions should point to the problems exposed earlier: sample size, FDR correction, the tautology of R² = 0.960, and the insufficient number of permutations. The author must judge each comment on its merits before deciding whether to revise, rather than accepting everything wholesale.

In Stage 5.5, PaperPush executes 9 pre-submission checkups, with the definitions of specific items given in Chapter 10. The items most relevant to this example are: whether the numbers in the text are consistent with `verified_data/`, whether citations and references correspond one-to-one, whether dataset names appear in the main text, and whether raw data checksums have been altered. If any item fails, packaging is blocked.

Stage 5.6 generates the APA submission package, including the main text, figures, statistical tables in the supplementary materials, and code and data availability statements. During packaging, raw data and `psychai_outputs/` are handled separately per Section 2.4.3.

At this point, the three studies of "saying one thing and doing another" have progressed from everyday observation to a submission package. The third installment will present the complete paper appendix generated by this workflow, allowing readers to compare it sentence by sentence with this chapter and trace which card each number came from.

---

## Chapter Summary

This chapter reviewed the complete operation of the teaching example in chronological order. The three in-depth pitfall cases correspond to three common types of error: labels leaking into features through document names, large language model confidence becoming decoupled from accuracy, and fusion on small samples treating weak modalities as signal. The three cases share a common lesson: values that are too high, too neat, or fall exactly on a boundary should first be treated as alarms requiring investigation.

## References

Baltrušaitis, T., Ahuja, C., & Morency, L.-P. (2019). Multimodal machine learning: A survey and taxonomy. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 41*(2), 423–443. https://doi.org/10.1109/TPAMI.2018.2798607

Epskamp, S., Borsboom, D., & Fried, E. I. (2018). Estimating psychological networks and their accuracy: A tutorial paper. *Behavior Research Methods, 50*(1), 195–212. https://doi.org/10.3758/s13428-017-0862-1

Gross, J. J., & John, O. P. (2003). Individual differences in two emotion regulation processes: Implications for affect, relationships, and well-being. *Journal of Personality and Social Psychology, 85*(2), 348–362. https://doi.org/10.1037/0022-3514.85.2.348

Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), 100804. https://doi.org/10.1016/j.patter.2023.100804

Phipson, B., & Smyth, G. K. (2010). Permutation p-values should never be zero: Calculating exact p-values when permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology, 9*(1), Article 39. https://doi.org/10.2202/1544-6115.1585

Varoquaux, G. (2018). Cross-validation failure: Small sample sizes lead to large error bars. *NeuroImage, 180*, 68–77. https://doi.org/10.1016/j.neuroimage.2017.06.061

---

[← Previous: Chapter 13](./13_Ch13_Case_Study_Study2_Walkthrough.md) | [Table of Contents](./00_Table_of_Contents.md) | [Next: Chapter 15 →](./15_Ch15_Full_Submission_Ready_Empirical_Manuscript.md)
