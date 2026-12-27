> **Part III: End-to-End Worked Case Study & Full Empirical Manuscript ("Words vs. Feelings")** | [Back to Table of Contents](./00_Table_of_Contents.md)

# Chapter 13　Research 2 Practical Retrospective: Ten-Channel Psychophysiological Leakage, Eight-Stage NLP, Seven-Stage CV, and the Blind Spot of Human and Machine Mind-Reading

## 13.1 Operational Order of the Ten Raw Channels

The operational order is arranged from largest to smallest matched sample size: run the n = 20 channels first, then the small-sample channels, so that a reasonable expectation of effect sizes can be established as early as possible. Table 13-1 lists the strongest feature for each channel.

Table 13-1　Top Feature per Channel (OLS / Pearson)

| Channel | Top Feature | n | r | p | FDR q |
|---|---|---|---|---|---|
| Thermal imaging | Forehead–nose temperature difference | 20 | −0.593 | .0058 | .0697 |
| EEG | Spectral entropy | 20 | −0.439 | .053 | .4657 |
| ECG | Lead II peak | 20 | −0.337 | .1458 | .5155 |
| Gait | Knee symmetry difference | 20 | 0.336 | .1471 | .9757 |
| Electrodermal activity | Mean | 20 | 0.202 | .393 | .9775 |
| Facial | AU26 median | 6 | −0.834 | .0391 | .8108 |
| Speech | MFCC-1 standard deviation | 6 | −0.775 | .0702 | .6276 |
| Eye tracking | Left iris horizontal displacement | 4 | −0.947 | .0532 | .567 |
| Posture | Right head-angle variance | 4 | 0.775 | .2252 | .8365 |
| Text | Emphasis punctuation ratio | 216 | −0.128 | .0601 | — |

The thermal card extracts temperature at 61 facial points; the forehead–nose temperature difference is computed as Δ T = T_forehead - T_nose. When arousal rises, sympathetic activation causes vasoconstriction at the tip of the nose, and the temperature difference therefore changes. The EEG card computes 2D and 3D spectra for 8 leads; the full-sample rapid metrics are: relative α power 0.3874, relative β power 0.1979, θ/β ratio 0.5942, frontal α asymmetry 0.2859, and spectral entropy 4.4691, computed as H = -\sum_f P(f)\log_2 P(f).

One pattern in the table deserves attention: the small-sample channels have the largest |r|. The |r| = 0.947 for eye tracking is based on only 4 samples. Under the null of zero correlation, the sampling standard error of r at n = 4 is approximately 1/\sqrtn-1 ≈ 0.58. After FDR correction, none of the ten channels has a q below .05. H2 receives only directional support.

Research 2 also includes a dedicated set of tests: using the effect sizes of 29 speech features as the dependent variable, dynamic features are compared with static features. Levene's test gives F = 1.444, p = .240; the Shapiro-Wilk test for the dynamic group gives W = 0.856, p = .013, indicating departure from normality. Therefore an ANOVA is run first, yielding F(1, 27) = 0.18, p = .674, η² = .007; this is then cross-checked with a Mann-Whitney test, U = 87.00, p = .5208. The unit of analysis in this set of tests is the feature rather than the participant, and this must be stated clearly in reporting.

## 13.2 In-Depth Pitfall Case A: NLP Document-Name Path Leakage Audit

Platform run logs show that on the first run of the eight-stage NLP pipeline, text classification achieved Acc = 1.000. Having learned from Research 2, the reader should know that flat, emotion-masking speech cannot be perfectly classified. The audit proceeds in three steps. Step 1: inspect the vocabulary. High-frequency words in the BoW included document-path fragments. The `transcript_file` column in the original table stored the document path of each transcript; the document name itself encoded trial and condition information and was ingested as text during vectorization. This falls under what Kapoor and Narayanan (2023) classify as "features containing label proxy variables." Step 2: generate `clean_transcripts.csv`, retaining only the utterance body. Step 3: rerun all eight stages.

The true results after cleaning are as follows. BoW identified 300 terms, with a mean of 16.4 words per document and a mean TTR of 0.974. TF-IDF had a vocabulary size of V = 500, reduced by SVD to 8 dimensions explaining only 18.8% of the variance. In LDA (K = 4), Topic 4 accounted for 66.4% of the mean document weight. Word2Vec trained 300-dimensional word vectors for 633 words, and FastText extracted 300-dimensional subword vectors. The GRU achieved a validation accuracy of 0.667 (Macro-F1 = 0.603), the BiLSTM 0.767 (Macro-F1 = 0.656), and the Transformer linear probe 0.642 (Macro-F1 = 0.570).

These results require one further layer of reading. With an imbalance ratio of 2:1, a model that always predicts the majority class has an accuracy of exactly 0.667, so the GRU learned nothing. The BiLSTM had a training loss of 0.0789 and a validation loss of 0.9650, indicating clear overfitting. In addition, "it s," "utterance," "spoken," and "o clock" all had IDF = 1.000, meaning they appeared in all 120 documents, and the cosine similarities of Word2Vec nearest neighbors were all 1.00. This shows that the text itself consists of templated time-announcement sentences, and residual template words should also be cleaned. A leakage audit must not stop at "the scores came down"; it must trace until every high-weight feature has psychological meaning.

## 13.3 Seven-Stage CV

Eighty visual stimuli were passed sequentially through seven cards. The color histogram gave a mean brightness of 118.7 (SD = 35.5) and a colorfulness of 72.9. Canny edge density was 4.31%, and Shannon entropy was 4.45 bits. HOG used 9 orientations for a total of 324 dimensions. GLCM homogeneity was 0.792 and contrast was 1.99. ORB yielded a mean of 70.2 keypoints per image, and BoVW used K = 12 visual words. The CNN linear probe achieved an accuracy of 0.512, with a Macro-F1 of only 0.278. ViT used 64 patches and 4 attention heads. The CNN probe was near chance, indicating that low-level visual statistics are insufficient to distinguish arousal—a sharp contrast with the facial AU results: features learned directly from pixels are not equivalent to theoretically grounded facial action units.

## 13.4 In-Depth Pitfall Case B: The Calibration Deficit of Large Language Models

Inter-rater agreement among the three human coders was ICC(A,k) = 0.518 (Cronbach's α = 0.531), showing that human judgments of masked emotion are inherently inconsistent. Next, DeepSeek (deepseek-chat) rated 6 trials under each of four prompting strategies; the platform transcribed speech and facial information into text and fed it in together with the transcripts. The result was that all 24 judgments across the four strategies were LowArousal: all 4 high-arousal trials were misclassified and the 2 low-arousal trials were correctly classified, so Acc = 0.333. The F1 for the high-arousal class was 0, the F1 for the low-arousal class was 2 × (1/3 × 1)/(1/3 + 1) = 0.5, and Macro-F1 = 0.25. Because predictions were constant, κ = 0. Meanwhile, mean self-reported confidence ranged from 0.80 to 0.81.

The chain-of-thought logs explain why. For the first high-arousal trial, the CoT reasoning was: "The mean and all percentiles of speech fundamental frequency are markedly low (z ≈ −1.3 to −1.5), and F0 variability is near baseline, suggesting a flat intonation and low arousal; although facial AU04 and AU07 are elevated, AU01, AU02, and AU05 are markedly reduced…" The model did see leakage cues such as brow furrowing (AU04) and eyelid tightening (AU07), but allowed the flat speech and low fundamental frequency to override them. It read the state the participant wanted to display, not the state the participant was suppressing—and this is precisely the anchoring that H3 predicts. Note also that all 6 trials came from the same participant, S01, so this result cannot be generalized to other participants.

The degree of calibration is measured by expected calibration error (ECE), i.e., the weighted average of the difference between each group's actual accuracy and self-reported confidence after grouping by model confidence. In this case all judgments fell into a single high-confidence bin, so ECE ≈ |0.333 − 0.80| ≈ 0.47. No matter how the prompting strategy was varied, prompt engineering could not change the direction of the model's anchoring.

![Figure 13-1　Panorama of ten-channel unimodal effects and fusion weight allocation](../../../psychai_outputs/stage4_viz/fig2_unimodal_effect_landscape.png)

Reading guide. In Panel A, the horizontal axis is the |r| of each channel's top feature, and the matched sample size appears in parentheses in the vertical-axis label. When reading, check the parentheses first, then the bar length: the longest bars, eye tracking (0.947) and posture (0.775), both have only n = 4, and neither p value is significant; only facial AU26 (teal) and the thermal temperature difference (red) are shown in color, and asterisks indicate uncorrected significance. Neutral text has n = 216 and the shortest bar (0.128), which is exactly the contrast H2 predicts: the language channel shows almost no leakage. Panel B is a foreshadowing of Chapter 14: the three stacked bars show the percentage weights assigned to the four modalities by late fusion, stacked fusion, and attention fusion, respectively, and the legend annotates the AUC of each modality used alone.

APA 7 reporting sentence:

> Across four prompting strategies, the language model classified all six trials as low arousal (accuracy = .33, Macro-F1 = .25, κ = .00) while reporting mean confidence of .80–.81, indicating marked miscalibration.

---

[← Previous: Chapter 12](./12_Ch12_Case_Study_Study1_Walkthrough.md) | [Table of Contents](./00_Table_of_Contents.md) | [Next: Chapter 14 →](./14_Ch14_Case_Study_Study3_and_Submission_Walkthrough.md)
