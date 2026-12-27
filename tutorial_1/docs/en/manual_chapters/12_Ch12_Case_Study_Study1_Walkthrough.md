> **Part III: End-to-End Worked Case Study & Full Empirical Manuscript ("Words vs. Feelings")** | [Back to Table of Contents](./00_Table_of_Contents.md)

# Chapter 12　Practical Review of Study 1: Traditional Psychometrics, Mechanism Statistics, and Generalization Prediction of Depression

## 12.1 Ten Preprocessing Steps

The main data for Study 1 are a combined personality and depression sample (N = 231). Ten preprocessing cards were run in sequence, with the following results: the missingness diagnostic detected 0 missing cells, and the sample size remained 231 after KNN imputation; the IQR criterion detected 26 extreme values, all of which were winsorized; before and after z-score standardization, the mean absolute skewness was 0.50 in both cases; the imbalance ratio of the arousal grouping was 2.00:1, and one-hot encoding of the five categorical covariates yielded 47 columns in total; PCA retained 3 components, explaining 75.6% of the variance cumulatively (PC1 = 37.7%, PC2 = 26.9%); the KL divergence of t-SNE was 0.645; LDA used the 6-class emotion labels as the target, and LD1 explained 81.2% of the between-group variance; among the second-order interaction terms, the one most strongly correlated with the target was neuroticism × extraversion (|r| = 0.180); feature selection, with VIF < 10 as the criterion, retained 6 of 8 candidates; and at the construct level, 5 aggregate and ratio indicators were synthesized.

One point here is worth pausing over: skewness was 0.50 both before and after standardization. The z transformation z = (x - x)/s is a linear transformation that changes only location and scale, not the shape of the distribution. To correct skewness, one should instead use a logarithmic or Box-Cox transformation.

## 12.2 Clustering: K-Means and DBSCAN

K-Means (K = 3) was applied to 7 standardized features; the three clusters contained 68, 90, and 73 participants, respectively, with a silhouette coefficient of 0.191; Ward hierarchical clustering yielded a silhouette coefficient of 0.172. The silhouette coefficient is defined as s_i = (b_i - a_i)/\max(a_i, b_i), where a_i is the average distance from a sample to the other points in its own cluster and b_i is the average distance to the nearest neighboring cluster. Both methods fell below 0.25, indicating that the personality space is closer to a continuous distribution and that no clear "personality types" exist. DBSCAN (eps = 1.8, min_samples = 4) found only 1 core cluster (203 participants, 87.9%), plus 28 noise points (12.1%). These noise points should be cross-checked against the IQR winsorization list and treated as a candidate exclusion set for subsequent sensitivity analyses.

## 12.3 EFA, IRT, and Psychological Networks

For the 20 items (N = 500), the KMO was 0.815, and EFA extracted 3 factors with eigenvalues greater than or equal to 1, explaining 46.7% of the variance in total. Item A1 loaded −0.208 on F1, with a communality of only 0.044. IRT 2PL gave the same diagnosis: A1's discrimination a = 0.35 was the lowest in the entire scale (full-scale range 0.35 to 1.04), and its item–total correlation was only 0.108; it should be checked for whether it is a reverse-scored item that was omitted. In the regularized partial correlation network, A2 had the highest strength centrality (0.911), but its expected influence was only +0.352; A3 had a strength centrality of 0.883 and an expected influence of +0.820. Strength centrality is the sum of absolute edge weights, S_i = \sum_j |w_ij|, whereas expected influence retains the sign, EI_i = \sum_j w_ij. The large gap between the two indicates that A2 carries a considerable number of negative edges. Calling A2 an "intervention target" based on strength alone would mislead readers (Epskamp et al., 2018).

## 12.4 Mechanism Statistics and Triangulation of Demographic Methods

Hierarchical regression used the extraversion total score as the dependent variable. In Step 1, sociability was entered, R² = 0.719, ΔF(1, 229) = 585.81; in Step 2, impulsivity was added, ΔR² = 0.237, ΔF(1, 228) = 1215.77; in Step 3, the lie scale score and neuroticism were added, ΔR² = 0.004, ΔF(2, 226) = 11.92, with a final R² = 0.960. The incremental ΔF test here essentially measures "whether the additional explained variance contributed by each additional degree of freedom of the newly entered variables is significantly large relative to the residual mean square."

However, R² = 0.960 is not a substantive finding. The EPI extraversion total score is itself mainly composed of the sociability and impulsivity subscales; this is a tautology of part and whole. Although the ΔR² = 0.004 in Step 3 is significant, it has no practical meaning at N = 231.

In the bootstrap mediation (500 resamples), path a (sociability → agreeableness) was β = 0.204, p = .0018; path b was β = 0.003, p = .9366; the indirect effect was ab = +0.001, 95% CI [−0.014, +0.018]; the total effect was c = 0.848, and the direct effect was c' = 0.847. Two points require attention here. First, the card is named `bootstrap_10k`, but only 500 resamples were actually drawn; the actual number must be reported. Second, a confidence interval containing 0 only indicates that no mediation was detected; one cannot directly say that "mediation is proven not to exist." Supporting "no mediation" would require an equivalence test.

In the SEM (N = 301), the standardized coefficient for x1 → x4 was β = 0.375, and the R² of x4 was 0.140. All four correlations remained significant after Holm and BH-FDR correction; among them, the correlation with neuroticism was r = -0.177, with a Holm-corrected p = .0071. In the demographic section, the effect of gender on educational attainment was cross-validated by three methods: ANOVA F(1, 445) = 0.89, p = .3473, η² = .002; Mann-Whitney U = 21464.00, p = .3676; and 500 permutations yielded p = .4072. The parametric test, nonparametric test, and permutation test converged, ruling out gender as a confound for educational attainment.

## 12.5 Ridge Prediction of Depression

Using 8 features to predict BDI, Ridge regression yielded a 3-fold out-of-fold R² = 0.422 (r = 0.651, RMSE = 4.383, MAE = 3.276), with R² of 0.3766 and 0.3862 for the first two folds, respectively. This value is the estimate in Study 1 that can represent generalization ability. In addition, the feature selection card retained 6 features, whereas Ridge used 8; the manuscript must explain the relationship between the two and confirm that feature selection was performed within folds.

![Figure 12-1　Psychometrics, personality mechanisms, and generalization prediction of depression in Study 1](../../../psychai_outputs/stage4_viz/fig3_psychometric_personality_mechanisms.png)

Reading guide. The vertical axis of Panel A is explained variance R². The three bars on the left represent the three steps of hierarchical regression, rising from 0.719 to 0.956 and then to 0.960, with ΔR² and asterisks annotated above the bars. The red bar on the far right is the out-of-fold R² of Ridge regression predicting depression (0.422). The first three bars are in-sample fit, whereas the last bar is out-of-sample prediction; the two cannot be compared directly in magnitude. The red bar is half as tall as the blue-green bars, which actually makes it more credible. The horizontal box at the top reports the mediation result ab = +0.001, with the CI crossing 0, labeled n.s. The horizontal axis of Panel B shows the 4 nodes with the highest centrality; dark blue bars represent strength centrality and teal bars represent expected influence. When reading this figure, note the gap between the two bars: A2 has the largest gap (0.911 vs. +0.352), whereas the two bars for C2 are equal in height (both 0.807), indicating that all edges of C2 are positive. The horizontal box at the top summarizes the EFA and IRT parameters. There is an overlap between the legend and the horizontal box, and the layout should be adjusted before submission.

APA 7 reporting sentence:

> Ridge regression predicted depressive symptoms with an out-of-fold R² = .42 (r = .65, RMSE = 4.38) under 3-fold cross-validation. The bootstrap indirect effect of sociability on extraversion via agreeableness was negligible, ab = .001, 95% CI [−.014, .018].

---

[← Previous: Chapter 11](./11_Ch11_Case_Study_Launch_Design_and_Data_Mounting.md) | [Table of Contents](./00_Table_of_Contents.md) | [Next: Chapter 13 →](./13_Ch13_Case_Study_Study2_Walkthrough.md)
