> **Part I: Core Analysis Toolboxes — Algorithm Principles & Usage Reference (Stage 4.1, 9 Toolboxes / 74 Modules)** | [Back to Table of Contents](./00_Table_of_Contents.md)

# Chapter 6　Large Language Model Cross-Modal Reasoning and Multimodal Fusion Toolbox: A Principles Manual for 4 Strategies and 4 Architectures

## 6.1 Four LLM Prompting Strategies and the Calibration Deficit

### 6.1.1 Modality Routing and the Four Strategies

Text-only language models cannot directly read waveforms or video, so the platform employs automatic modality routing: text transcripts are fed in verbatim; facial and vocal signals are first extracted as features in the unimodal cards of Chapter 6 and then transcribed into natural-language descriptions based on subject-baseline z scores, e.g., "mean fundamental frequency z ≈ −1.4" or "AU04 elevated." The model outputs structured JSON containing the predicted label, confidence, and rationale, with the parse rate reported separately.

The four strategies correspond to different inferential assumptions. `zero_shot` provides only the task definition and estimates y=\arg\max_y P_θ(y\mid 指令,x); `cot` (Wei et al., 2022) requires generating a reasoning chain r before answering, P(y\mid x)=\sum_r P(y\mid r,x)P(r\mid x); `knowledge_inj` injects domain knowledge into the prompt, such as "when concealing emotion, vocal pitch can be deliberately flattened, and localized AU activation is more reliable than the overall facial expression"; `few_shot` retrieves several labeled examples as in-context demonstrations, amounting to parameter-free conditional learning.

### 6.1.2 Example: Dual Anchoring and Overconfidence

The teaching case evaluates DeepSeek (deepseek-chat) in trial-run mode on 6 trials (4 high-arousal, 2 low-arousal, from the same subject). All four strategies produced identical results: Accuracy = 0.333, Macro-F1 = 0.250, κ = 0.000, parse rate 100%; mean confidence was 0.80 for zero-shot and few-shot, and 0.81 for CoT and knowledge injection.

![Figure 8-1　Row-normalized confusion matrix and per-class recall for the CoT strategy (N = 6)](../../../psychai_outputs/figures/llm/cot_m_deepseek_api_part3_cm.png)

Reading guide. The cell values in Panel A are row-normalized: both rows place 100% of predictions in the LowArousal column, and the HighArousal column is 0.00 throughout. Panel B translates this into recall: 0.00 for high arousal and 1.00 for low arousal. The model outputs the same class for every trial, so κ is exactly 0; the accuracy of 0.333 equals the proportion of low-arousal trials, below the 0.667 obtained by "always guessing high arousal."

The reasoning summaries reveal the failure mechanism. Nearly every rationale begins with "mean and quantiles of vocal fundamental frequency significantly decreased (z ≈ −1.3 to −1.5)" and "the text consists of monotonous, repetitive time-announcement statements," then dismisses elevations in AU04 and AU07 as "frowning, concentration." Low fundamental frequency and neutral script constitute dual anchoring, yet these two cues are precisely the surface channels the subject deliberately suppressed, while the localized facial activity that might leak arousal is rationalized away by the reasoning chain. CoT and knowledge injection did not correct the bias; instead, they produced more fluent erroneous rationales.

The calibration deficit is typically measured by Expected Calibration Error (ECE) (Guo et al., 2017): bin predictions by the model's self-reported confidence, compute the absolute gap between "actual accuracy" and "mean confidence" within each bin, and average weighted by sample proportion. Under the single-bin approximation in this example, the model's self-rated confidence is about 0.80 while actual accuracy is only 0.333, a gap of about 0.47, exposing pronounced overconfidence.

> Across four prompting strategies, DeepSeek (N = 6 trials) achieved accuracy = .333 (Macro-F1 = .250, Cohen's κ = .000, parse rate = 100%) while reporting mean confidence of .80–.81; all trials were classified as low arousal.

Pitfalls: With only 6 trials from a single subject, any conclusion can serve only as hypothesis generation; the majority-class baseline, chance baseline, and permutation κ must be reported alongside; temperature, model version, and call date must be documented in the Methods; z-score transcription itself may presuppose direction (the phrase "significantly decreased" already carries interpretation), so an ablation of transcription wording should be conducted.

## 6.2 Four Multimodal Fusion Architectures and the Weak-Modality Dilution Trap

### 6.2.1 The Four Architectures

Let the features of M modalities be \mathbfx^(m) and the unimodal classifier output probabilities be p^(m). Early fusion concatenates features into \mathbfx=[\mathbfx^(1);\dots;\mathbfx^(M)] and trains a ridge-regularized classifier with loss \mathcalL=\sum_i\ell(y_i,\mathbfw^→p\mathbfx_i)+λ\lVert\mathbfw\rVert_2²; in this example the four modalities total 29 + 29 + 15 + 12 = 85 dimensions with N = 36, so p>n and regularization is essential. Late fusion averages probabilities with equal weights, p=\frac1M\sum_m p^(m). Weighted attention fusion learns modality weights α_m=\exp(s_m)/\sum_k\exp(s_k), p=\sum_mα_m p^(m), where s_m is determined by unimodal performance within the training folds. Stacking fusion takes unimodal out-of-fold predictions as input and trains a meta-learner p=g\bigl(p^(1),\dots,p^(M)\bigr) (Wolpert, 1992).

Unimodal baseline ROC-AUCs are: audio 0.868, facial 0.858, text 0.431, thermal 0.127. Fusion results are shown in the table below.

| Architecture | Fusion ROC-AUC | Δ vs. best unimodal | Modality weights (facial/audio/text/thermal) |
|---|---|---|---|
| `early` | 0.906 | +0.038 | nominally equal |
| `weighted_attention` | 0.896 | +0.028 | 0.446 / 0.456 / 0.049 / 0.049 |
| `late` | 0.819 | −0.049 | 0.25 / 0.25 / 0.25 / 0.25 |
| `stacking` | 0.823 | −0.045 | 0.405 / 0.092 / 0.063 / 0.440 |

![Figure 8-2　ROC-AUC comparison of unimodal baselines and early fusion (N = 36)](../../../psychai_outputs/multimodal_fusion/fusion_early_compare.png)

Reading guide. Gray bars are the four unimodal baselines and the purple bar is the fusion result; the vertical axis is ROC-AUC, with 0.5 as chance level (no reference line is drawn in the figure, so readers must add it themselves). The facial and audio bars are close, text is below 0.5, and thermal is only 0.127. Early fusion at 0.906 exceeds audio by 0.038. Thermal being far below 0.5 does not mean it is "usefully reversed": in small-sample cross-validation, held-out samples shift the training-fold class means in the opposite direction, producing systematically below-chance out-of-fold scores—a known anti-learning artifact.

![Figure 8-3　ROC-AUC comparison of unimodal baselines and weighted attention fusion (N = 36)](../../../psychai_outputs/multimodal_fusion/fusion_weighted_attention_compare.png)

Reading guide. The four gray bars are identical to Figure 8-2; only the purple bar changes: 0.896. Comparing with the weights in the table above, attention assigns 90.2% of the weight to audio (45.6%) and facial (44.6%), with text and thermal at only 4.9% each. This set of weights is itself a modality-validity report: it effectively shuts off the two below-chance channels and thereby preserves the fusion gain.

![Figure 8-4　ROC-AUC comparison of unimodal baselines and equal-weight late fusion (N = 36)](../../../psychai_outputs/multimodal_fusion/fusion_late_compare.png)

Reading guide. The purple bar drops to 0.819, below both the facial and audio gray bars. The reason is that equal-weight averaging forces 25% of the vote onto each of the two weak modalities. Stacking should in principle learn to down-weight weak modalities automatically, but with 36 samples the meta-learner assigned the highest weight (0.440) to thermal, chasing precisely the anti-learning artifact described above, and the result likewise fell below baseline (0.823). This is weak-modality dilution: more modalities are not always better—adding below-chance channels drags down the strong channels.

> Early fusion of facial, acoustic, lexical and thermal features (N = 36) yielded ROC-AUC = .906, exceeding the best unimodal baseline (audio, .868; Δ = +.038), whereas equal-weight late fusion fell below it (.819; Δ = −.049).

Pitfalls: With N = 36, confidence intervals for AUC are wide (Varoquaux, 2018), and Δ = +0.038 without a DeLong test or permutation test cannot be called "significantly better"; standardization, feature selection, and weight learning must all be performed within training folds; all attempted fusion architectures must be reported—reporting only the best one constitutes selective reporting.

---

[← Previous: Chapter 5](./05_Ch05_NLP_and_Computer_Vision_Toolboxes.md) | [Table of Contents](./00_Table_of_Contents.md) | [Next: Chapter 7 →](./07_Ch07_Machine_Learning_and_Reinforcement_Learning.md)
