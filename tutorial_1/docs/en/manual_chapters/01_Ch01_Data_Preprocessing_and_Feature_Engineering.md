> **Part I: Core Analysis Toolboxes — Algorithm Principles & Usage Reference (Stage 4.1, 9 Toolboxes / 74 Modules)** | [Back to Table of Contents](./00_Table_of_Contents.md)

# Chapter 1 Data Preprocessing and Feature Engineering Toolbox: A Manual of Principles for 10 Tools

## 1.1 Missing-Value Diagnostics and KNN Imputation (`missing_impute`)

Before handling missing data, one must first understand why the data are missing. Rubin (1976) classified missingness mechanisms into three types. Missing completely at random (MCAR) means that missingness is unrelated to any variable. Missing at random (MAR) means that missingness depends only on observed variables—for example, older participants more often skip internet-use items. Missing not at random (MNAR) means that missingness depends on the unobserved values themselves—for example, the most depressed individuals are the most likely not to complete the depression scale.

The problem with mean imputation is that it distorts covariances. Suppose a variable X has some values missing under MCAR, and the researcher fills the blanks with the observed mean. Every imputed value equals the mean, so its contribution to both variance and covariance is zero. Consequently, after imputation, the variance of X and the covariance between X and another variable Y are both reduced in proportion to the "observed proportion" (1 minus the missing proportion), while the correlation coefficient is approximately multiplied by the square root of that observed proportion. With 20% missingness, the observed proportion is 0.8 and its square root is about 0.89, so the correlation is attenuated by roughly 11%. Regression, factor analysis, and network analysis all rest on the covariance structure, so this distortion propagates into all subsequent analyses.

KNN imputation estimates missing values using the k most similar participants. When computing the similarity between two participants, only variables answered by both are used, and the squared differences on those variables are summed. Because different pairs share different numbers of answered variables, the platform multiplies this sum by "total number of variables ÷ number of jointly observed variables" before taking the square root, preventing pairs with many missing responses from appearing unusually similar simply because they were compared on fewer items. After identifying the k nearest neighbors, the missing value is taken as the weighted average of those neighbors on that variable, with more similar neighbors receiving greater weight. KNN preserves local relationships among variables and performs well under MCAR and MAR. Under MNAR, however, no imputation that relies solely on observed data can recover the true values.

In terms of card operation, the first section presents the missingness audit figure (`missing_part1_audit.png`), listing the number and proportion of missing cells for each variable; the second section records the imputation method, the number of neighbors k, and the number of missing values before and after imputation; the third section presents the post-imputation distribution figure and a reporting sentence. The core parameter is k: too small yields high noise, while too large drives imputed values toward the mean.

In the teaching case, the trait dataset's 5 variables contained 0 missing cells, remained at 0 after processing, and the final sample was N = 231. The tool ran, but no values were imputed. In this situation the report should honestly state "no missing data" rather than "missing values were handled using KNN imputation."

> Missing-value diagnostics (N = 231, 5 variables) detected no missing cells; therefore no imputation was applied, and all 231 participants were retained.

There are four common pitfalls. First, imputing on the full sample before cross-validation allows information from the test fold to enter the training fold through neighbors, causing information leakage. Second, failing to report variable-by-variable missingness rates. Third, using the results of single KNN imputation directly for inferential statistics. Single imputation underestimates standard errors, and inferential analyses should preferentially use multiple imputation or full-information maximum likelihood (Enders, 2010). Fourth, failing to conduct sensitivity analyses for variables that may be MNAR.

## 1.2 Outlier Screening and Gentle IQR Winsorization (`outlier_winsorize`)

Most extreme values in psychometrics are not data-entry errors but genuinely existing individuals—for example, the few participants with very high depression scores in a nonclinical sample. Deleting them outright loses sample size and statistical power and also changes the definition of the study population. More seriously, "which points to delete" is a decision with many degrees of freedom, and Simmons et al. (2011) have shown that such decisions can substantially inflate false-positive rates. Psychological research therefore generally favors winsorization: retaining participants and merely pulling extreme values back to the boundary.

The platform uses Tukey fences to define boundaries. First compute the first quartile Q1 and the third quartile Q3; their difference is the interquartile range (IQR). The lower bound is Q1 minus c times the IQR, and the upper bound is Q3 plus c times the IQR. Values below the lower bound are recoded to the lower bound, values above the upper bound are recoded to the upper bound, and values within the bounds remain unchanged.

The conventional value is c = 1.5. Because the IQR is based on quantiles, it is not pulled by the extreme values themselves and is more robust than "mean ± 3 standard deviations."

The first section of the card is a per-variable outlier count figure (`outlier_part1_counts.png`), the second section is a table of boundaries and counts, and the third section is a before-and-after boxplot. In the case, 26 extreme values were detected across the 5 variables of the trait dataset (N = 231, 0 missing); all were winsorized and no participants were excluded.

![Figure 3-1 Z-scale boxplots of five trait variables before and after winsorization (N = 231)](../../../psychai_outputs/figures/preprocess/outlier_part3_box.png)

Reading guide. The left panel shows the data before winsorization and the right panel after winsorization; the vertical axis is the Z score in both, and the five boxes correspond, in order, to bfneur, bfext, bfcon, bdi, and traitanx. The upper and lower edges of each box are Q1 and Q3, the orange line is the median, the whiskers extend to the most distant observations within the fences, and the circles are points outside the fences.

First examine the distributional shape in the left panel. The median of bdi sits noticeably toward the lower edge of its box, with a string of circles stacked above and none below; this is a classic right skew, consistent with the pattern in nonclinical samples whereby depression scores cluster at the low end. The circles for bfext cluster below, suggesting that a few participants have extremely low extraversion.

Now examine the right panel. All circles for bdi, traitanx, and bfext have disappeared, while the box positions and medians are almost unchanged, indicating that winsorization altered only the tails and did not change the body of the distribution.

Finally, note that bfcon still has one circle immediately adjacent to the whisker at both the top and the bottom in the right panel. The whiskers are recomputed on the winsorized data, so the winsorization boundaries and the recomputed whisker endpoints need not coincide exactly. Such whisker-adjacent points should not be treated as new extreme values and winsorized again; otherwise one falls into a loop in which winsorization generates ever more points to winsorize.

> Outlier screening using the IQR criterion across 5 trait variables (N = 231) identified 26 extreme values, which were winsorized to the boundary thresholds; no participants were excluded.

Key points for reviewer-proofing are as follows. The multiplier c and the handling method should be fixed in the preregistration. Report the number of winsorized values per variable and conduct sensitivity analyses using both "winsorized" and "untreated" results. Univariate IQR screening cannot catch multivariate outliers—for example, participants who are unremarkable on extraversion and neuroticism separately but rare in combination—which requires multivariate methods such as Mahalanobis distance as a supplement. In machine-learning pipelines, boundaries must be estimated only from the training fold.

## 1.3 Z-Score Standardization of Continuous Variables and Skewness Transformation (`scaling_transform`)

Different scales differ greatly in units: raw scores on BFI subscales exceed one hundred, whereas EPI lie-scale scores are single digits. Regularized regression, KNN, PCA, and t-SNE are all sensitive to scale. Without standardization, variables with large numerical values dominate distances and penalty terms.

The Z-score transformation subtracts the sample mean from each raw score and then divides by the sample standard deviation, giving all variables a mean of 0 and a standard deviation of 1. Distributional shape is measured by the sample skewness g₁: the average of the cubed deviations from the mean, divided by the cube of the standard deviation. A longer right tail yields positive g₁, a longer left tail yields negative g₁, and a symmetric distribution is close to 0.

Skewness has a key property: it is invariant under any linear transformation of the form "multiply by a positive constant and add a constant." Z scores change only location and scale, not shape. Correcting skewness therefore requires a nonlinear transformation, such as the Box-Cox transformation. It includes a power parameter λ estimated from the data. When λ ≠ 0, one raises the raw score to the power λ, subtracts 1, and divides by λ; when λ = 0, one takes the natural logarithm instead. When λ < 1, larger values are compressed, thereby reducing right skew. Box-Cox requires all values to be strictly greater than 0; when zeros or negative values are present, the Yeo-Johnson transformation is used instead.

The first section of the card is a bar chart of skewness by variable (`scaling_part1_skew.png`), the second section records the transformation method and the mean, standard deviation, and skewness before and after transformation, and the third section is the post-transformation distribution figure (`scaling_part3_dist.png`). In the teaching case, Z-score transformation was applied to 5 continuous variables, and mean absolute skewness changed from 0.50 to 0.50. This "no change" result precisely verifies the property described above. If a researcher wants a right-skewed variable such as bdi to be closer to normal, Box-Cox or Yeo-Johnson should be chosen rather than Z scores.

> All 5 continuous variables (N = 231) were z-standardized; as expected for a linear transformation, mean absolute skewness was unchanged (0.50 before and after).

There are three pitfalls. First, computing means and standard deviations on the full sample before splitting for cross-validation lets distributional information from the test fold enter the training process; the platform's modeling card refits standardization parameters within each fold. Second, nonlinear transformations change the interpretive units of variables—for example, regression coefficients after a log transformation should be interpreted as proportional changes—and this must be stated explicitly in the report. Third, in repeated-measures data, within-person standardization erases between-person differences; if the goal is to compare "who is more tense," this approach must not be used.

## 1.4 Class Imbalance Diagnostics and One-Hot Encoding (`encode_balance`)

In classification problems, class proportions directly determine the baseline performance of "learning nothing." The platform describes the degree of imbalance with two metrics. The imbalance ratio (IR) is the number of samples in the largest class divided by the number in the smallest class; 1:1 indicates perfect balance. Normalized Shannon entropy H_norm measures how evenly the class proportions are distributed: first compute the Shannon entropy from the class proportions, then divide by the maximum entropy attainable when K classes are perfectly equal, yielding a value between 0 and 1. H_norm = 1 indicates perfect balance, and values closer to 0 indicate greater imbalance.

Categorical variables must be one-hot encoded before entering a model: K levels generate K 0/1 columns. When entering a linear model with an intercept, one column must be dropped as the reference to avoid perfect collinearity (the dummy variable trap).

In the teaching case, the arousal grouping variable (K = 2, N = 120) had an imbalance ratio of 2.00:1—that is, 80 high-arousal and 40 low-arousal cases—with H_norm = 0.92. After one-hot encoding of 5 categorical covariates, the data table had 47 columns in total. The class distribution figure in the first section of the card (`encode_part1_balance.png`) directly depicts the difference in bar heights between the two groups.

The practical significance of this diagnostic becomes very concrete in the subsequent modeling chapters. A 2:1 ratio means that classifying all samples as high arousal yields an accuracy of 80/120 = 0.667. In the teaching case, the random forest's out-of-fold accuracy was 0.600 and naive Bayes was 0.633, both below this majority-class baseline, while naive Bayes had Cohen's κ = −0.031. Readers who look only at accuracy would mistakenly believe the model "learned something," which is precisely why the platform requires reporting Macro-F1 and κ alongside accuracy.

> The arousal grouping variable (N = 120) showed an imbalance ratio of 2.00:1 (normalized Shannon entropy = 0.92); performance was therefore evaluated with Macro-F1 and Cohen's κ in addition to accuracy.

Key points for reviewer-proofing are as follows. Oversampling (such as SMOTE) may be performed only within the training fold; oversampling on the full sample first would place "close relatives" of synthetic samples in the test fold. High-cardinality identifier variables such as participant IDs must never be one-hot encoded and entered into a model, or the model will memorize "who this is." Raw class frequencies should be reported.

## 1.5 Principal Component Analysis Dimensionality Reduction (`pca_dr`)

When multiple indicators are highly correlated, PCA summarizes their shared variance with a few mutually orthogonal linear combinations. Specifically, it performs an eigendecomposition of the correlation matrix of the standardized data, yielding a set of mutually perpendicular directions (loading vectors) and the variance along each direction (eigenvalue λ). A participant's projection onto a direction is that component's score. After standardization each variable has variance 1, so the total variance of p variables is exactly p; hence a component's proportion of variance explained (PVE) is its eigenvalue divided by the number of variables p.

Three criteria are commonly used to decide how many components to retain: the Kaiser criterion of eigenvalues greater than 1, the elbow in the scree plot, and a cumulative explained-variance threshold. These three often disagree, and a more robust approach is parallel analysis (Horn, 1965).

In the teaching case, PCA was applied to 7 standardized features (N = 231), retaining 3 components that jointly explained 75.6% of the variance: PC1 = 37.7%, PC2 = 26.9%, PC3 = 11.0%.

![Figure 3-2 PCA scree plot for the trait dataset (p = 7, 3 components retained)](../../../psychai_outputs/figures/preprocess/pca_dr_part1_scree.png)

Reading guide. The horizontal axis is the component index and the vertical axis is the percentage of variance explained. The purple bars show the variance explained by each component individually, the red line shows the cumulative proportion, and the gray dashed line marks the 80% reference. The three bars drop from 37.7% to 26.9% and then steeply to 11.0%. The largest drop is from PC2 to PC3, indicating that the first two components carry the main structure.

Multiplying the explained proportions by the number of variables, 7, recovers the eigenvalues: PC1 ≈ 2.64, PC2 ≈ 1.88, PC3 ≈ 0.77. By the Kaiser criterion only 2 components should be retained; retaining 3 components gives a cumulative proportion of 75.6%, still short of the 80% dashed line; and judging the elbow by the largest drop yields yet another answer. The three criteria thus give three different answers here. In addition, this figure plots only the 3 retained components, so the trajectory beyond PC4 is invisible and the elbow cannot be judged; the paper should include a full scree plot of all 7 components.

> A principal component analysis of 7 standardized trait indicators (N = 231) retained 3 components that jointly accounted for 75.6% of the variance (PC1 = 37.7%, PC2 = 26.9%, PC3 = 11.0%).

There are three pitfalls. Principal components are not latent constructs: PCA analyzes total variance, whereas factor analysis analyzes only common variance; to explain "how many psychological traits underlie these indicators," the EFA of Chapter 4 should be used. The signs of components can be flipped arbitrarily, so loading directions must be examined before interpretation. For prediction, PCA must be fitted within the training fold.

## 1.6 Nonlinear t-SNE Manifold Embedding (`tsne_dr`)

PCA can capture only linear structure. t-SNE (van der Maaten & Hinton, 2008) converts neighbor relationships in high-dimensional space into probabilities and then searches for a layout in a two-dimensional plane that preserves those probabilities.

In high-dimensional space, t-SNE places a bell-shaped Gaussian kernel centered on each participant: the closer a participant is, the higher the probability of being selected as a neighbor. Averaging the conditional probabilities in both directions yields a symmetric high-dimensional similarity. In the two-dimensional plane, similarity is instead computed with a heavier-tailed t distribution (1 degree of freedom). This allows points at moderate distances in high dimensions to be pushed farther apart in two dimensions, alleviating the "crowding problem" in which all points pile together. The algorithm iteratively adjusts the two-dimensional coordinates to minimize the KL divergence between the two sets of similarities. The smaller the KL divergence, the more faithfully the two-dimensional layout preserves the high-dimensional neighbor structure.

The width of each Gaussian kernel is determined by the perplexity. Perplexity can be understood as the "effective number of neighbors" for each point: larger values make the algorithm focus more on global structure, while smaller values make it focus more on local detail.

In the teaching case, 7 standardized features (N = 231) were embedded in two dimensions with perplexity = 30, yielding KL divergence = 0.645.

![Figure 3-3 Two-dimensional t-SNE embedding of the trait dataset (perplexity = 30, colored by EPI lie-scale score)](../../../psychai_outputs/figures/preprocess/tsne_dr_part3_2d.png)

Reading guide. Neither axis has units or substantive meaning; they indicate only relative positions after embedding. Each point is a participant, and color represents the EPI lie-scale score (epilie, 0 to 7). The key thing to look for is whether points of the same color form clusters. In the figure, the colors are intermingled, with no clusters separated by lie-scale score, indicating that in the space defined by the 7 trait indicators, participants with high versus low lying tendencies do not form a distinguishable local structure. Distances between clusters, cluster sizes, and point densities have no reliable meaning (Wattenberg et al., 2016). KL = 0.645 can be compared only across runs with the same perplexity, not across different perplexities.

> A t-SNE embedding (perplexity = 30, KL divergence = 0.645) of 7 standardized trait indicators (N = 231) showed no visible separation by lie-scale scores.

The pitfalls are as follows. Perplexity should be less than one-third of the sample size, and the consistency of results across multiple values should be reported. The random seed must be fixed. t-SNE coordinates cannot be used as variables in subsequent inferential statistics, nor can "it looks like several clusters" be taken as evidence that subtypes exist.

## 1.7 Supervised Linear Discriminant Analysis Dimensionality Reduction (`lda_dr`)

PCA and t-SNE do not use labels, whereas LDA specifically seeks projection directions that best separate known classes. The idea behind Fisher's (1936) criterion is to find a projection direction that maximizes the ratio of "between-group dispersion" to "within-group dispersion" after projection. Between-group dispersion measures how far class means deviate from the grand mean, weighted by class sample sizes; within-group dispersion measures how far each sample deviates from its own class mean. The larger the ratio, the more widely separated the classes along that direction and the more compact each class.

The number of discriminant axes obtained is at most the smaller of "number of classes minus 1" and "number of features." The proportion of each discriminant axis's eigenvalue to the sum of all eigenvalues is the proportion of between-class variance it explains.

In the teaching case, 5 features were used to predict six emotion categories (N = 120, 20 per class), extracting 3 discriminant axes, with LD1 explaining 81.2% of the between-class variance. The projection figure in the third section of the card (`lda_dr_part3_proj.png`) plots the distribution of the six classes on LD1 and LD2.

> A linear discriminant analysis of 5 features predicting six emotion categories (N = 120) extracted 3 discriminant functions; LD1 accounted for 81.2% of the between-class variance.

This example conceals an issue worth a reviewer's scrutiny. Inspection of the output document reveals that among the 5 input features, `dv_intensity` and `rater_multimodal_intensity` are identical across all 120 rows, leaving only 4 genuinely independent features; the within-group dispersion matrix is therefore singular and cannot be inverted directly. The solver can work around the singularity, but the paper should not describe the model as using "5 features."

There are two other pitfalls. LDA projections use labels, so class separation plotted after fitting on the full sample is necessarily optimistic; classification performance must be evaluated with cross-validation. LDA also assumes equal covariance matrices across classes, an assumption that is difficult to test when within-class sample sizes are small.

## 1.8 Second-Order Polynomial and Pairwise Interaction Feature Engineering (`poly_interaction`)

Many psychological hypotheses are inherently about nonlinearity or moderation—for example, "the effect of neuroticism on depression varies with extraversion." A degree-2 expansion retains the original p variables and adds one squared term for each variable and one product term (interaction term) for each pair of variables. There are p squared terms, and the number of interaction terms equals the number of ways to choose 2 of p variables; the total number of added features is half the product of p and p + 1. When p = 3, there are 3 squared terms plus 3 interaction terms, exactly 6.

In the teaching case, 6 new features were generated from 3 predictors, and the feature most strongly correlated with the target variable was `bfneur × bfext`, with |r| = 0.180. The bar chart in the third section of the card (`poly_part3_top.png`) ranks candidate features by |r|.

> Degree-2 polynomial expansion of 3 trait predictors generated 6 additional features; the neuroticism × extraversion product showed the strongest marginal association with the outcome (|r| = .180).

Interpretation requires great caution. The marginal correlation of a product term with the outcome is not a moderation effect. Without centering, the product term is highly correlated with the two original variables themselves, so |r| = 0.180 may largely reflect main effects. Testing moderation requires examining the interaction coefficient in a regression that simultaneously includes both main effects, and product terms should be centered beforehand to remove nonessential collinearity. Moreover, selecting the single most correlated feature from many candidates is itself a multiple-comparison problem.

## 1.9 Multi-Criterion Composite Feature Selection (`feature_selection`)

Each single criterion for feature selection has blind spots. Correlation captures only linear relationships; random-forest importance favors continuous variables with many distinct values (Strobl et al., 2007); and neither addresses collinearity. The platform therefore combines three criteria.

Mutual information measures dependence of any form: it compares how much the actual joint distribution of two variables differs from the distribution expected if they were independent. When the two are independent, mutual information is 0; the stronger the dependence, the larger the value, and the relationship need not be linear or monotonic. Random-forest importance is the total decrease in impurity contributed by a feature across all trees (Breiman, 2001). The variance inflation factor (VIF) is computed by regressing one feature on all the remaining features to obtain the coefficient of determination R²; VIF equals 1 divided by (1 − R²). The closer R² is to 1, the more nearly the feature can be linearly reproduced from the others, and the VIF rises sharply. The platform uses VIF < 10 as the collinearity safeguard.

In the teaching case, with BDI as the target, 6 of 8 candidate variables were retained: traitanx, epiNeur, bfneur, bfopen, bfcon, and epiE.

![Figure 3-4 Composite importance ranking (A) and VIF collinearity audit (B)](../../../psychai_outputs/figures/preprocess/featsel_part3_rank.png)

Reading guide. In panel A, the horizontal axis is the composite score formed by normalizing and combining mutual information and random-forest importance, with the highest value set to 1. Green bars are retained variables and gray bars (bfext, bfagree) are eliminated variables. traitanx leads by a wide margin, epiNeur is about half of it, and the scores of the remaining variables fall off rapidly. In panel B, the horizontal axis is VIF, the orange dashed line marks 5, and the red dashed line marks 10. The VIFs of all 8 variables are far below 5, indicating that elimination at this step was determined entirely by importance and that the collinearity safeguard played no role.

> A multi-criterion feature selection procedure combining mutual information, random-forest importance, and VIF screening (VIF < 10) retained 6 of 8 candidate predictors of depressive symptoms.

Reviewers will raise two questions. First, trait anxiety and BDI partially overlap in item content (e.g., worry, tension, and other negative-emotion items), so its top ranking may reflect overlapping measurement content rather than a substantive predictive relationship—a construct contamination issue. Second, performing feature selection on the full sample before cross-validation inflates out-of-fold performance. The platform's modeling card reselects features within each fold, and self-built pipelines must do the same.

## 1.10 Construct-Level Aggregation and Ratio Feature Synthesis (`aggregate_ratio`)

Psychology often combines multiple indicators into a single construct score, or uses the ratio of two indicators to express a relative tendency. The platform provides four types of synthesis:

- Z-mean: the average of a participant's Z scores across m standardized indicators.
- Z-sum: the direct sum of those Z scores.
- Within-person standard deviation: the dispersion of a participant's m Z scores around their own mean (with m − 1 as the denominator).
- Ratio: the ratio of a participant's raw scores on two traits.

Z-mean and Z-sum combine indicators with different units at equal weight; within-person standard deviation and range measure the fluctuation of an individual's profile; and the ratio expresses the relative strength of two traits.

In the teaching case, 5 indicators were synthesized from 4 standardized variables: Z-mean, Z-sum, within-person SD, range, and the neuroticism-to-extraversion ratio `fe_ratio_bfneur_to_bfext`. Inspection of the output document shows that the ratio was computed on raw scores, which is the correct approach: Z scores can be zero or negative, and using them as denominators would make ratios explode or flip sign. The distribution figure in the third section of the card (`aggregate_part3_dist.png`) displays the distributions of the synthesized indicators.

> Four standardized trait indicators (N = 231) were aggregated into five construct-level features: a composite z-mean, a z-sum, within-person SD, range, and a neuroticism-to-extraversion ratio.

There are three pitfalls. Before aggregation, there must be evidence that the indicators measure the same construct (see the EFA and reliability analysis in Chapter 4). Within-person SD is correlated with the mean, and for participants whose scores lie near the scale's floor or ceiling, the SD is compressed. Ratio features are typically severely right-skewed, and a log transformation should be considered before entering a linear model.

---

[Table of Contents](./00_Table_of_Contents.md) | [Next: Chapter 2 →](./02_Ch02_Psychometrics_and_Reliability_Validity.md)
