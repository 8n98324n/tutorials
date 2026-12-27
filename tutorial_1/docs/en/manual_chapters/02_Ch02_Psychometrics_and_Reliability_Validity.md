> **Part I: Core Analysis Toolboxes — Algorithm Principles & Usage Reference (Stage 4.1, 9 Toolboxes / 74 Modules)** | [Back to Table of Contents](./00_Table_of_Contents.md)

# Chapter 2 Psychometrics and Reliability/Validity Toolbox: A Principle Manual for 4 Classic Measurement Models

## 2.1 Inter-Rater Reliability and Internal Consistency (`irr_alpha`)

In Study 2, raters were asked to rate the intensity of 120 emotional clips. If raters disagree with one another, subsequent conclusions about "whether observers can detect masking" cannot stand. The intraclass correlation coefficient (ICC) partitions the total variance of ratings into three components: true intensity differences among clips (target variance), systematic differences in overall elevation or depression among raters (rater variance), and the remaining random noise (residual). The platform by default computes the two-way random-effects, absolute-agreement, average-measures form ICC(A, k) for k raters (McGraw & Wong, 1996). Its logic is as follows: first, subtract random noise from between-clip variance to obtain a "signal" that can be reliably distinguished; then compare this signal against "signal plus rater systematic bias." Systematic bias is averaged over the number of clips n before comparison. Therefore, the more raters differ in overall level and the greater the random noise, the lower the ICC.

Cronbach's α follows a slightly different logic: first sum the variances of each rating column, then compare this sum with the variance of the total score. The stronger the covariance among columns, the more the total-score variance exceeds the sum of column variances, and the closer α is to 1. The formula also includes a correction coefficient that adjusts for the number of columns k, allowing results with different numbers of columns to be compared. Mathematically, α equals the consistency form ICC(C, k). It examines only whether the ordering of clips is consistent and does not penalize systematic mean differences among raters; the absolute-agreement form counts such differences as error, so typically α ≥ ICC(A, k).

In the teaching case with 3 rating columns × 120 clips, ICC(A, 3) = 0.518 and α = 0.531.

![Figure 4-1 Summary of inter-rater reliability ICC(A, k) (3 rating columns, N = 120)](../../../psychai_outputs/figures/stats/irr_part3_bar.png)

Reading guide. The vertical axis is ICC(A, k), ranging from 0 to 1; the red dashed line is the "good" lower bound of .75 recommended by Koo and Li (2016). The bar height of 0.518 is far below the dashed line and, by their criteria, falls at the very bottom of the "moderate" range (.50 to .75). If multiple constructs or conditions are involved, one bar should be drawn for each, with 95% confidence intervals attached.

Viewing 0.518 and 0.531 together is more informative. They differ by only 0.013, indicating that rating inconsistency is mainly not because one column is systematically higher or lower, but because the same clip is ranked differently across columns. Attention should also be paid to the data structure: metadata reveal that the three columns are intensity ratings under audio-only, face-only, and multimodal conditions, respectively. Rather than three interchangeable raters, they are three information channels. Low agreement therefore has two explanations: high rating noise, or genuinely inconsistent intensity information conveyed by different channels. The latter explanation is precisely the core of the "saying one thing while meaning another" theme, and researchers must distinguish the two in their design.

> Agreement among the three intensity ratings (120 clips) was moderate, ICC(A, 3) = .518 (two-way random effects, absolute agreement, average measures); Cronbach's α = .531.

Pitfall-avoidance points: When reporting, one must specify the full model (one-way or two-way, random or mixed), the type (consistency or absolute agreement), and the unit (single or average); if any of the three differs, the value will differ. Confidence intervals should also be reported. α assumes equal item loadings (tau equivalence); when this assumption is not met, ω should be reported instead (McNeish, 2018).

## 2.2 Exploratory and Confirmatory Factor Analysis (`efa_cfa`)

Factor analysis assumes that each observed item score consists of two parts: the weighted contribution of a small number of latent factors according to their respective loadings, plus the error unique to that item. It follows that items are correlated entirely because they share the same set of latent factors. The entire correlation structure can be reproduced as "loadings × inter-factor correlations × loadings" plus the unique variance of each item. Communality h² refers to the proportion of variance in an item that can be explained by common factors; in an orthogonal solution, it is the sum of squared loadings of that item across factors.

Before analysis, the KMO test is used to examine whether the data are suitable for factor analysis. KMO compares two types of correlations: ordinary correlations among items and partial correlations after controlling for all other items. If correlations among items arise mainly from common components, the partial correlations remaining after controlling for other items will be small. In this case KMO approaches 1, indicating that common factors extractable from the data do exist; if partial correlations are about as large as ordinary correlations, KMO is low. A KMO above .80 is generally regarded as good (Kaiser, 1974). EFA is used to explore structure, whereas CFA tests a pre-specified structure in a new sample.

In the teaching case, EFA was conducted on 20 items (N = 500), with KMO = 0.815; 3 factors were extracted based on eigenvalues ≥ 1, jointly accounting for 46.7% of the variance.

![Figure 4-2 Scree plot (A) and three-factor loading matrix (B) for 20 items](../../../psychai_outputs/figures/psychometrics/efa_part3_scree.png)

Reading guide. In Panel A, the horizontal axis is the factor number and the vertical axis is the eigenvalue; the red dashed line indicates eigenvalue = 1. The first eigenvalue is about 4.8, followed by successive declines. Careful inspection reveals a problem: the fourth point is about 1.6, still clearly above the dashed line, and only the fifth point falls near 1, whereas the card reports retaining 3 factors. Scree plots usually display eigenvalues of the unreduced correlation matrix; common-factor extraction changes the eigenvalues, so the two algorithms may yield different numbers of factors. Reports must state which matrix the retention rule was based on and should cross-check with parallel analysis.

In Panel B, rows are items and columns are factors; redder colors indicate more positive loadings and bluer colors more negative loadings, and the bottom of each column shows the variance contribution of each factor (F1 = 24.0%, F2 = 13.3%, F3 = 9.3%). N1 to N5 load .41 to .70 on F2, forming a clear neuroticism factor. C1 to C3 are positive on F3 while C4 and C5 are negative, suggesting that the latter two items are reverse-scored. A-type and E-type items both cluster on F1, with E1 and E2 negative. Most items have moderate loadings on F1, a typical feature of an unrotated solution. Judging from the item coding, there should be four content dimensions; the three-factor solution may have merged agreeableness and extraversion.

A1 merits separate attention: its loadings are F1 = −0.208, F2 = +0.028, F3 = +0.013, with a communality of only 0.044, meaning that more than 95% of its variance is not explained by common factors. By comparison, A2 has h² = 0.367, A3 has h² = 0.418, and A4 has h² = 0.301.

> An exploratory factor analysis of 20 items (N = 500; KMO = .815) retained 3 factors with eigenvalues ≥ 1.0, jointly accounting for 46.7% of the variance. Item A1 showed a negligible communality (h² = .044).

Pitfall-avoidance points: Specify the extraction method (principal axis factoring or maximum likelihood, not PCA) and the rotation method (psychological constructs are usually correlated, so oblique rotation should be chosen). The number of factors should be determined by parallel analysis, not by the Kaiser criterion alone (Fabrigar et al., 1999). Reverse-scored items must be recoded first. EFA and CFA must not use the same sample; otherwise, the CFA fit merely repeats the EFA results.

## 2.3 Two-Parameter Item Response Theory (`irt`)

Classical test theory provides only a single reliability value for an entire scale, whereas IRT describes how each item performs at different levels of the latent trait. The two-parameter logistic model (2PL) assumes that the probability of endorsing an item rises in an S-shaped curve as the respondent's latent trait level θ increases. The location of the curve is determined by difficulty b, which is the θ at which the endorsement probability is exactly .50; the steepness of the curve is determined by discrimination a. The larger a is, the greater the difference in endorsement probability between respondents slightly above or below b, and the better the item separates the two groups. The model is computed as follows: first calculate the difference between the respondent's trait and the item difficulty (θ − b), multiply by discrimination a, and then compress the result to between 0 and 1 via the logistic function to obtain the endorsement probability.

The measurement precision provided by each item at different θ is characterized by the information function, which equals a² multiplied by "endorsement probability × non-endorsement probability." When the endorsement probability is .50, the latter term is maximized, so the information function peaks at a²/4 at θ = b. The information of the whole test is the sum of item information; the standard error of measurement at a given θ equals the reciprocal of the square root of test information at that point—the more information, the smaller the standard error (Embretson & Reise, 2000).

In the teaching case, a 2PL calibration of 20 items (N = 500) yielded discrimination parameters a ranging from 0.35 to 1.04 and difficulty parameters b ranging from −2.42 to −0.09. The parameters for the first four items are: A1 a = 0.350, b = −1.594, item-total correlation r_it = .108; A2 a = 0.683, b = −1.241, r_it = .373; A3 a = 0.779, b = −0.738, r_it = .417; A4 a = 0.571, b = −1.239, r_it = .319.

![Figure 4-3 2PL item characteristic curves for six items](../../../psychai_outputs/figures/psychometrics/irt_part3_icc.png)

Reading guide. The horizontal axis is the latent trait θ (−3 to 3), and the vertical axis is the probability of responding at or above the median; the gray dashed line is .50. The horizontal coordinate of each curve's intersection with the dashed line is that item's difficulty b, and the slope at the intersection reflects discrimination a. A1 (blue line) is the flattest: from θ = −3 to 3, its probability rises only from about .38 to .83, barely distinguishing high- from low-trait individuals, making it a low-discrimination item. A3 (green line) is the steepest, crossing .50 near θ ≈ −0.7, and is the most discriminating item in the figure. Calculated as a²/4, the peak information of A3 is about 0.152 and that of A1 about 0.031, with the former roughly 5 times the latter. All intersections fall on the θ < 0 side, indicating that most respondents find these items easy to endorse; test information is concentrated in the lower-trait range, and measurement precision is poorer for high-trait individuals.

> A 2PL IRT calibration of 20 items (N = 500) yielded discrimination parameters from a = 0.35 to 1.04 and thresholds from b = −2.42 to −0.09. Item A1 showed the lowest discrimination (a = 0.35; r_it = .108), whereas A3 was the most informative of the agreeableness items (a = 0.78).

There are three pitfall-avoidance points. First, the vertical-axis label indicates that items were modeled after median dichotomization. Dichotomizing Likert items loses information; formal analyses should instead use the graded response model (GRM). Second, 2PL assumes unidimensionality, whereas the EFA in Section 2.2 already showed that these 20 items have at least 3 factors. Calibrating items from multiple dimensions together makes parameters difficult to interpret; they should be calibrated separately by dimension. Third, A1 had a communality of only 0.044 in EFA, the lowest discrimination in IRT, and an item-total correlation of only .108—three indicators pointing to the same conclusion. In the commonly used BFI item coding, A1 is a reverse-scored item; researchers should first confirm whether it has been reverse-scored before deciding whether to delete it.

## 2.4 Regularized Partial Correlation Psychological Network (`psych_network`)

The network approach treats symptoms or items as interacting nodes rather than passive indicators of the same latent factor (Borsboom & Cramer, 2013). The platform estimates a Gaussian graphical model (GGM), in which each edge in the network is the partial correlation between two nodes after controlling for all other nodes. Partial correlations come from the precision matrix, that is, the inverse of the covariance matrix: the corresponding element is negated and then standardized by the diagonal elements of the two nodes, yielding a partial correlation between −1 and 1.

When there are many items and the sample is limited, direct inversion yields numerous small edges caused by sampling error, making the network too dense to interpret. The graphical LASSO fits the data as closely as possible while penalizing the sum of absolute edge weights, forcing tiny partial correlations to be compressed to 0 and leaving a sparse, readable network (Friedman et al., 2008). The larger the penalty strength λ, the more edges are removed; typically the EBIC criterion is used to automatically choose between parsimony and fit (Epskamp et al., 2018).

For centrality, strength (S) is the sum of absolute edge weights of a node, measuring how tightly it is connected to the whole network without distinguishing positive from negative. Expected influence (EI) directly sums edge weights with their signs, is suitable for networks containing negative edges, and is closer to the meaning of "activating this node pushes other nodes in which direction" (Robinaugh et al., 2016).

In the teaching case, a network was estimated for 8 items (A1 to A5, C1 to C3, N = 500). A2 had the highest strength (0.911), EI = +0.352; A3 had strength 0.883, EI = +0.820; C2 had both strength and EI of 0.807; A5 had strength 0.792, EI = +0.703. Each of the four nodes had 3 edges with |r_p| ≥ .10.

![Figure 4-4 Regularized partial correlation network (A) and strength centrality (B)](../../../psychai_outputs/figures/psychometrics/network_part3_graph.png)

Reading guide. In Panel A, nodes are arranged in a circle, and their positions have no statistical meaning. Blue edges are positive partial correlations and red edges negative partial correlations; thicker lines indicate larger absolute values. At the top, A3, A4, A5, and A2 form an agreeableness cluster, with the two thick edges A3—A5 and A3—A2 being most prominent; at the bottom, C1, C2, and C3 form a conscientiousness cluster; the two clusters are connected only by two thin edges, A4—C2 and A2—C3. A1 is isolated on the right, with only one red edge to A2 drawn in the figure. Panel B is a bar chart of strength centrality, with A2 highest and A1 lowest.

Comparing strength with EI reveals more information. By definition, positive edges contribute equally to both indices, whereas negative edges count as positive in strength and negative in EI; therefore, strength minus EI equals exactly twice the sum of absolute values of all negative edges of that node. For A2, the difference is 0.911 − 0.352 = 0.559, meaning the sum of absolute values of its negative edges is about 0.28, corresponding to the red A1—A2 edge in the figure. C2's strength equals its EI, indicating that all its edges are positive. A2 ranks first in strength, a considerable portion of which comes from its negative connection with A1. If A1 is a reverse-scored item that has not been recoded, then after reverse scoring this edge would become positive, A2's EI would rise substantially, and its strength would remain unchanged. In terms of "ability to activate other nodes," the highest EI belongs to A3 (+0.820).

> A regularized partial correlation network (graphical LASSO with EBIC selection) of 8 items (N = 500) identified A2 as the node with the highest strength (0.911; EI = +0.352), whereas A3 showed the highest expected influence (EI = +0.820).

Pitfall-avoidance points: High centrality does not imply being causally upstream; cross-sectional networks describe only conditional dependence relationships. The strengths of A2 and A3 differ by only 0.028; whether the ranking is stable must be tested with bootstrap tests of strength differences, and CS coefficients should be reported. Overlapping node content (e.g., two similarly worded items) can create spurious strong edges; item redundancy should be checked first. The EBIC hyperparameter γ must be set in advance and reported.

---

## Chapter Summary

The ten tools in Chapter 1 fall into three categories—cleaning, dimensionality reduction, and feature engineering—and share one discipline: any step that estimates parameters from data must be completed within the training folds of cross-validation. The four measurement models in this chapter answer four questions respectively: whether ratings are reliable, how many constructs the items reflect, in which trait range each item measures accurately, and how items are interrelated. In the teaching case, A1 repeatedly shows anomalies across the three analyses, indicating that different measurement models should corroborate one another.

## References

Borsboom, D., & Cramer, A. O. J. (2013). Network analysis: An integrative approach to the structure of psychopathology. *Annual Review of Clinical Psychology, 9*, 91–121. https://doi.org/10.1146/annurev-clinpsy-050212-185608

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324

Embretson, S. E., & Reise, S. P. (2000). *Item response theory for psychologists*. Lawrence Erlbaum Associates.

Enders, C. K. (2010). *Applied missing data analysis*. Guilford Press.

Epskamp, S., Borsboom, D., & Fried, E. I. (2018). Estimating psychological networks and their accuracy: A tutorial paper. *Behavior Research Methods, 50*(1), 195–212. https://doi.org/10.3758/s13428-017-0862-1

Fabrigar, L. R., Wegener, D. T., MacCallum, R. C., & Strahan, E. J. (1999). Evaluating the use of exploratory factor analysis in psychological research. *Psychological Methods, 4*(3), 272–299. https://doi.org/10.1037/1082-989X.4.3.272

Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics, 7*(2), 179–188. https://doi.org/10.1111/j.1469-1809.1936.tb02137.x

Friedman, J., Hastie, T., & Tibshirani, R. (2008). Sparse inverse covariance estimation with the graphical lasso. *Biostatistics, 9*(3), 432–441. https://doi.org/10.1093/biostatistics/kxm045

Horn, J. L. (1965). A rationale and test for the number of factors in factor analysis. *Psychometrika, 30*(2), 179–185. https://doi.org/10.1007/BF02289447

Kaiser, H. F. (1974). An index of factorial simplicity. *Psychometrika, 39*(1), 31–36. https://doi.org/10.1007/BF02291575

Koo, T. K., & Li, M. Y. (2016). A guideline of selecting and reporting intraclass correlation coefficients for reliability research. *Journal of Chiropractic Medicine, 15*(2), 155–163. https://doi.org/10.1016/j.jcm.2016.02.012

McGraw, K. O., & Wong, S. P. (1996). Forming inferences about some intraclass correlation coefficients. *Psychological Methods, 1*(1), 30–46. https://doi.org/10.1037/1082-989X.1.1.30

McNeish, D. (2018). Thanks coefficient alpha, we'll take it from here. *Psychological Methods, 23*(3), 412–433. https://doi.org/10.1037/met0000144

Robinaugh, D. J., Millner, A. J., & McNally, R. J. (2016). Identifying highly influential nodes in the complicated grief network. *Journal of Abnormal Psychology, 125*(6), 747–757. https://doi.org/10.1037/abn0000181

Rubin, D. B. (1976). Inference and missing data. *Biometrika, 63*(3), 581–592. https://doi.org/10.1093/biomet/63.3.581

Simmons, J. P., Nelson, L. D., & Simonsohn, U. (2011). False-positive psychology: Undisclosed flexibility in data collection and analysis allows presenting anything as significant. *Psychological Science, 22*(11), 1359–1366. https://doi.org/10.1177/0956797611417632

Strobl, C., Boulesteix, A.-L., Zeileis, A., & Hothorn, T. (2007). Bias in random forest variable importance measures: Illustrations, sources and a solution. *BMC Bioinformatics, 8*, 25. https://doi.org/10.1186/1471-2105-8-25

van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning Research, 9*, 2579–2605.

Wattenberg, M., Viégas, F., & Johnson, I. (2016). How to use t-SNE effectively. *Distill*. https://doi.org/10.23915/distill.00002

---

[← Previous: Chapter 1](./01_Ch01_Data_Preprocessing_and_Feature_Engineering.md) | [Table of Contents](./00_Table_of_Contents.md) | [Next: Chapter 3 →](./03_Ch03_Traditional_Statistics_and_Robustness.md)
