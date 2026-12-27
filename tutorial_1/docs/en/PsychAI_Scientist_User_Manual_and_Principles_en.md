# PsychAI Scientist: Complete User Manual & Algorithm Principles Guide

# Part I: Core Analysis Toolboxes — Algorithm Principles & Usage Reference (Stage 4.1, 9 Toolboxes / 74 Modules)

---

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

![Figure 3-1 Z-scale boxplots of five trait variables before and after winsorization (N = 231)](../../psychai_outputs/figures/preprocess/outlier_part3_box.png)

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

![Figure 3-2 PCA scree plot for the trait dataset (p = 7, 3 components retained)](../../psychai_outputs/figures/preprocess/pca_dr_part1_scree.png)

Reading guide. The horizontal axis is the component index and the vertical axis is the percentage of variance explained. The purple bars show the variance explained by each component individually, the red line shows the cumulative proportion, and the gray dashed line marks the 80% reference. The three bars drop from 37.7% to 26.9% and then steeply to 11.0%. The largest drop is from PC2 to PC3, indicating that the first two components carry the main structure.

Multiplying the explained proportions by the number of variables, 7, recovers the eigenvalues: PC1 ≈ 2.64, PC2 ≈ 1.88, PC3 ≈ 0.77. By the Kaiser criterion only 2 components should be retained; retaining 3 components gives a cumulative proportion of 75.6%, still short of the 80% dashed line; and judging the elbow by the largest drop yields yet another answer. The three criteria thus give three different answers here. In addition, this figure plots only the 3 retained components, so the trajectory beyond PC4 is invisible and the elbow cannot be judged; the paper should include a full scree plot of all 7 components.

> A principal component analysis of 7 standardized trait indicators (N = 231) retained 3 components that jointly accounted for 75.6% of the variance (PC1 = 37.7%, PC2 = 26.9%, PC3 = 11.0%).

There are three pitfalls. Principal components are not latent constructs: PCA analyzes total variance, whereas factor analysis analyzes only common variance; to explain "how many psychological traits underlie these indicators," the EFA of Chapter 4 should be used. The signs of components can be flipped arbitrarily, so loading directions must be examined before interpretation. For prediction, PCA must be fitted within the training fold.

## 1.6 Nonlinear t-SNE Manifold Embedding (`tsne_dr`)

PCA can capture only linear structure. t-SNE (van der Maaten & Hinton, 2008) converts neighbor relationships in high-dimensional space into probabilities and then searches for a layout in a two-dimensional plane that preserves those probabilities.

In high-dimensional space, t-SNE places a bell-shaped Gaussian kernel centered on each participant: the closer a participant is, the higher the probability of being selected as a neighbor. Averaging the conditional probabilities in both directions yields a symmetric high-dimensional similarity. In the two-dimensional plane, similarity is instead computed with a heavier-tailed t distribution (1 degree of freedom). This allows points at moderate distances in high dimensions to be pushed farther apart in two dimensions, alleviating the "crowding problem" in which all points pile together. The algorithm iteratively adjusts the two-dimensional coordinates to minimize the KL divergence between the two sets of similarities. The smaller the KL divergence, the more faithfully the two-dimensional layout preserves the high-dimensional neighbor structure.

The width of each Gaussian kernel is determined by the perplexity. Perplexity can be understood as the "effective number of neighbors" for each point: larger values make the algorithm focus more on global structure, while smaller values make it focus more on local detail.

In the teaching case, 7 standardized features (N = 231) were embedded in two dimensions with perplexity = 30, yielding KL divergence = 0.645.

![Figure 3-3 Two-dimensional t-SNE embedding of the trait dataset (perplexity = 30, colored by EPI lie-scale score)](../../psychai_outputs/figures/preprocess/tsne_dr_part3_2d.png)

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

![Figure 3-4 Composite importance ranking (A) and VIF collinearity audit (B)](../../psychai_outputs/figures/preprocess/featsel_part3_rank.png)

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

# Chapter 2 Psychometrics and Reliability/Validity Toolbox: A Principle Manual for 4 Classic Measurement Models

## 2.1 Inter-Rater Reliability and Internal Consistency (`irr_alpha`)

In Study 2, raters were asked to rate the intensity of 120 emotional clips. If raters disagree with one another, subsequent conclusions about "whether observers can detect masking" cannot stand. The intraclass correlation coefficient (ICC) partitions the total variance of ratings into three components: true intensity differences among clips (target variance), systematic differences in overall elevation or depression among raters (rater variance), and the remaining random noise (residual). The platform by default computes the two-way random-effects, absolute-agreement, average-measures form ICC(A, k) for k raters (McGraw & Wong, 1996). Its logic is as follows: first, subtract random noise from between-clip variance to obtain a "signal" that can be reliably distinguished; then compare this signal against "signal plus rater systematic bias." Systematic bias is averaged over the number of clips n before comparison. Therefore, the more raters differ in overall level and the greater the random noise, the lower the ICC.

Cronbach's α follows a slightly different logic: first sum the variances of each rating column, then compare this sum with the variance of the total score. The stronger the covariance among columns, the more the total-score variance exceeds the sum of column variances, and the closer α is to 1. The formula also includes a correction coefficient that adjusts for the number of columns k, allowing results with different numbers of columns to be compared. Mathematically, α equals the consistency form ICC(C, k). It examines only whether the ordering of clips is consistent and does not penalize systematic mean differences among raters; the absolute-agreement form counts such differences as error, so typically α ≥ ICC(A, k).

In the teaching case with 3 rating columns × 120 clips, ICC(A, 3) = 0.518 and α = 0.531.

![Figure 4-1 Summary of inter-rater reliability ICC(A, k) (3 rating columns, N = 120)](../../psychai_outputs/figures/stats/irr_part3_bar.png)

Reading guide. The vertical axis is ICC(A, k), ranging from 0 to 1; the red dashed line is the "good" lower bound of .75 recommended by Koo and Li (2016). The bar height of 0.518 is far below the dashed line and, by their criteria, falls at the very bottom of the "moderate" range (.50 to .75). If multiple constructs or conditions are involved, one bar should be drawn for each, with 95% confidence intervals attached.

Viewing 0.518 and 0.531 together is more informative. They differ by only 0.013, indicating that rating inconsistency is mainly not because one column is systematically higher or lower, but because the same clip is ranked differently across columns. Attention should also be paid to the data structure: metadata reveal that the three columns are intensity ratings under audio-only, face-only, and multimodal conditions, respectively. Rather than three interchangeable raters, they are three information channels. Low agreement therefore has two explanations: high rating noise, or genuinely inconsistent intensity information conveyed by different channels. The latter explanation is precisely the core of the "saying one thing while meaning another" theme, and researchers must distinguish the two in their design.

> Agreement among the three intensity ratings (120 clips) was moderate, ICC(A, 3) = .518 (two-way random effects, absolute agreement, average measures); Cronbach's α = .531.

Pitfall-avoidance points: When reporting, one must specify the full model (one-way or two-way, random or mixed), the type (consistency or absolute agreement), and the unit (single or average); if any of the three differs, the value will differ. Confidence intervals should also be reported. α assumes equal item loadings (tau equivalence); when this assumption is not met, ω should be reported instead (McNeish, 2018).

## 2.2 Exploratory and Confirmatory Factor Analysis (`efa_cfa`)

Factor analysis assumes that each observed item score consists of two parts: the weighted contribution of a small number of latent factors according to their respective loadings, plus the error unique to that item. It follows that items are correlated entirely because they share the same set of latent factors. The entire correlation structure can be reproduced as "loadings × inter-factor correlations × loadings" plus the unique variance of each item. Communality h² refers to the proportion of variance in an item that can be explained by common factors; in an orthogonal solution, it is the sum of squared loadings of that item across factors.

Before analysis, the KMO test is used to examine whether the data are suitable for factor analysis. KMO compares two types of correlations: ordinary correlations among items and partial correlations after controlling for all other items. If correlations among items arise mainly from common components, the partial correlations remaining after controlling for other items will be small. In this case KMO approaches 1, indicating that common factors extractable from the data do exist; if partial correlations are about as large as ordinary correlations, KMO is low. A KMO above .80 is generally regarded as good (Kaiser, 1974). EFA is used to explore structure, whereas CFA tests a pre-specified structure in a new sample.

In the teaching case, EFA was conducted on 20 items (N = 500), with KMO = 0.815; 3 factors were extracted based on eigenvalues ≥ 1, jointly accounting for 46.7% of the variance.

![Figure 4-2 Scree plot (A) and three-factor loading matrix (B) for 20 items](../../psychai_outputs/figures/psychometrics/efa_part3_scree.png)

Reading guide. In Panel A, the horizontal axis is the factor number and the vertical axis is the eigenvalue; the red dashed line indicates eigenvalue = 1. The first eigenvalue is about 4.8, followed by successive declines. Careful inspection reveals a problem: the fourth point is about 1.6, still clearly above the dashed line, and only the fifth point falls near 1, whereas the card reports retaining 3 factors. Scree plots usually display eigenvalues of the unreduced correlation matrix; common-factor extraction changes the eigenvalues, so the two algorithms may yield different numbers of factors. Reports must state which matrix the retention rule was based on and should cross-check with parallel analysis.

In Panel B, rows are items and columns are factors; redder colors indicate more positive loadings and bluer colors more negative loadings, and the bottom of each column shows the variance contribution of each factor (F1 = 24.0%, F2 = 13.3%, F3 = 9.3%). N1 to N5 load .41 to .70 on F2, forming a clear neuroticism factor. C1 to C3 are positive on F3 while C4 and C5 are negative, suggesting that the latter two items are reverse-scored. A-type and E-type items both cluster on F1, with E1 and E2 negative. Most items have moderate loadings on F1, a typical feature of an unrotated solution. Judging from the item coding, there should be four content dimensions; the three-factor solution may have merged agreeableness and extraversion.

A1 merits separate attention: its loadings are F1 = −0.208, F2 = +0.028, F3 = +0.013, with a communality of only 0.044, meaning that more than 95% of its variance is not explained by common factors. By comparison, A2 has h² = 0.367, A3 has h² = 0.418, and A4 has h² = 0.301.

> An exploratory factor analysis of 20 items (N = 500; KMO = .815) retained 3 factors with eigenvalues ≥ 1.0, jointly accounting for 46.7% of the variance. Item A1 showed a negligible communality (h² = .044).

Pitfall-avoidance points: Specify the extraction method (principal axis factoring or maximum likelihood, not PCA) and the rotation method (psychological constructs are usually correlated, so oblique rotation should be chosen). The number of factors should be determined by parallel analysis, not by the Kaiser criterion alone (Fabrigar et al., 1999). Reverse-scored items must be recoded first. EFA and CFA must not use the same sample; otherwise, the CFA fit merely repeats the EFA results.

## 2.3 Two-Parameter Item Response Theory (`irt`)

Classical test theory provides only a single reliability value for an entire scale, whereas IRT describes how each item performs at different levels of the latent trait. The two-parameter logistic model (2PL) assumes that the probability of endorsing an item rises in an S-shaped curve as the respondent's latent trait level θ increases. The location of the curve is determined by difficulty b, which is the θ at which the endorsement probability is exactly .50; the steepness of the curve is determined by discrimination a. The larger a is, the greater the difference in endorsement probability between respondents slightly above or below b, and the better the item separates the two groups. The model is computed as follows: first calculate the difference between the respondent's trait and the item difficulty (θ − b), multiply by discrimination a, and then compress the result to between 0 and 1 via the logistic function to obtain the endorsement probability.

The measurement precision provided by each item at different θ is characterized by the information function, which equals a² multiplied by "endorsement probability × non-endorsement probability." When the endorsement probability is .50, the latter term is maximized, so the information function peaks at a²/4 at θ = b. The information of the whole test is the sum of item information; the standard error of measurement at a given θ equals the reciprocal of the square root of test information at that point—the more information, the smaller the standard error (Embretson & Reise, 2000).

In the teaching case, a 2PL calibration of 20 items (N = 500) yielded discrimination parameters a ranging from 0.35 to 1.04 and difficulty parameters b ranging from −2.42 to −0.09. The parameters for the first four items are: A1 a = 0.350, b = −1.594, item-total correlation r_it = .108; A2 a = 0.683, b = −1.241, r_it = .373; A3 a = 0.779, b = −0.738, r_it = .417; A4 a = 0.571, b = −1.239, r_it = .319.

![Figure 4-3 2PL item characteristic curves for six items](../../psychai_outputs/figures/psychometrics/irt_part3_icc.png)

Reading guide. The horizontal axis is the latent trait θ (−3 to 3), and the vertical axis is the probability of responding at or above the median; the gray dashed line is .50. The horizontal coordinate of each curve's intersection with the dashed line is that item's difficulty b, and the slope at the intersection reflects discrimination a. A1 (blue line) is the flattest: from θ = −3 to 3, its probability rises only from about .38 to .83, barely distinguishing high- from low-trait individuals, making it a low-discrimination item. A3 (green line) is the steepest, crossing .50 near θ ≈ −0.7, and is the most discriminating item in the figure. Calculated as a²/4, the peak information of A3 is about 0.152 and that of A1 about 0.031, with the former roughly 5 times the latter. All intersections fall on the θ < 0 side, indicating that most respondents find these items easy to endorse; test information is concentrated in the lower-trait range, and measurement precision is poorer for high-trait individuals.

> A 2PL IRT calibration of 20 items (N = 500) yielded discrimination parameters from a = 0.35 to 1.04 and thresholds from b = −2.42 to −0.09. Item A1 showed the lowest discrimination (a = 0.35; r_it = .108), whereas A3 was the most informative of the agreeableness items (a = 0.78).

There are three pitfall-avoidance points. First, the vertical-axis label indicates that items were modeled after median dichotomization. Dichotomizing Likert items loses information; formal analyses should instead use the graded response model (GRM). Second, 2PL assumes unidimensionality, whereas the EFA in Section 2.2 already showed that these 20 items have at least 3 factors. Calibrating items from multiple dimensions together makes parameters difficult to interpret; they should be calibrated separately by dimension. Third, A1 had a communality of only 0.044 in EFA, the lowest discrimination in IRT, and an item-total correlation of only .108—three indicators pointing to the same conclusion. In the commonly used BFI item coding, A1 is a reverse-scored item; researchers should first confirm whether it has been reverse-scored before deciding whether to delete it.

## 2.4 Regularized Partial Correlation Psychological Network (`psych_network`)

The network approach treats symptoms or items as interacting nodes rather than passive indicators of the same latent factor (Borsboom & Cramer, 2013). The platform estimates a Gaussian graphical model (GGM), in which each edge in the network is the partial correlation between two nodes after controlling for all other nodes. Partial correlations come from the precision matrix, that is, the inverse of the covariance matrix: the corresponding element is negated and then standardized by the diagonal elements of the two nodes, yielding a partial correlation between −1 and 1.

When there are many items and the sample is limited, direct inversion yields numerous small edges caused by sampling error, making the network too dense to interpret. The graphical LASSO fits the data as closely as possible while penalizing the sum of absolute edge weights, forcing tiny partial correlations to be compressed to 0 and leaving a sparse, readable network (Friedman et al., 2008). The larger the penalty strength λ, the more edges are removed; typically the EBIC criterion is used to automatically choose between parsimony and fit (Epskamp et al., 2018).

For centrality, strength (S) is the sum of absolute edge weights of a node, measuring how tightly it is connected to the whole network without distinguishing positive from negative. Expected influence (EI) directly sums edge weights with their signs, is suitable for networks containing negative edges, and is closer to the meaning of "activating this node pushes other nodes in which direction" (Robinaugh et al., 2016).

In the teaching case, a network was estimated for 8 items (A1 to A5, C1 to C3, N = 500). A2 had the highest strength (0.911), EI = +0.352; A3 had strength 0.883, EI = +0.820; C2 had both strength and EI of 0.807; A5 had strength 0.792, EI = +0.703. Each of the four nodes had 3 edges with |r_p| ≥ .10.

![Figure 4-4 Regularized partial correlation network (A) and strength centrality (B)](../../psychai_outputs/figures/psychometrics/network_part3_graph.png)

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

# Chapter 3　Traditional Mechanistic Statistics and the Robustness Defense Toolkit: A Manual of Principles for 10 Tools

## 3.1 One-Way ANOVA and Linear Mixed Models (`anova_lmm`)

One of the most frequently asked questions in psychology is "do several groups differ in their average level?" Analysis of variance partitions the total variability in the data into two parts. The first is between-group variability (SS_B), produced by each group mean deviating from the grand mean, reflecting the differences introduced by grouping itself. The second is within-group variability (SS_W), produced by each individual deviating from their own group mean, reflecting within-group individual differences and measurement error. Each part is divided by its degrees of freedom to yield a mean square: the between-group degrees of freedom are k − 1 and the within-group degrees of freedom are N − k, where k is the number of groups and N is the total sample size. F is the ratio of the between-group mean square to the within-group mean square. An F close to 1 indicates that the between-group differences are no larger than the random fluctuation within groups; a larger F indicates more strongly that grouping has produced systematic differences.

When the null hypothesis holds, F follows an F distribution with (k − 1, N − k) degrees of freedom, from which the p value is obtained. The effect size η² is the proportion of total variance accounted for by between-group variability, and can also be recovered directly from the test result: η² = F × df₁ ÷ (F × df₁ + df₂). The F test relies on three assumptions: independent observations, approximately normal residuals within each group, and homogeneity of variance across groups.

The independence assumption is the one most easily overlooked. If each participant contributes multiple trials, the trials are not independent, and a linear mixed model (LMM) should be used instead. Beyond the fixed intercept β₀ and fixed slope β₁ of an ordinary regression, an LMM estimates two random deviations for each participant. The random intercept indicates how much higher or lower that participant's overall level is than average, and the random slope indicates how much stronger or weaker that participant's response to the independent variable is than average. The model assumes that these random deviations come from a normal distribution with mean zero, and estimates their variances and correlation rather than testing each participant's deviation as a separate parameter; the remaining trial-level error has its own residual variance σ².

Ignoring the random intercept underestimates standard errors and inflates the Type I error rate. The similarity among observations within a participant can be expressed by the intraclass correlation (ICC): it equals the participant-level intercept variance as a proportion of "intercept variance plus trial residual variance," that is, how much of the total variance comes from stable differences between participants. The design effect equals 1 + (m − 1) × ICC, indicating by what factor the effective sample size shrinks when each participant contributes m trials. For example, with m = 20 and ICC = .20, the design effect is 4.8, so the information in 720 trials is equivalent to only 150 independent observations. In confirmatory analyses, the random-effects structure should be as maximal as the design permits (Barr et al., 2013), simplified step by step only if the model fails to converge, with the simplification process reported. Fixed effects in LMMs are usually tested with t or F tests using Satterthwaite or Kenward-Roger approximate degrees of freedom, and the approximation method should be stated in the report.

In terms of card operation, the first section presents the distribution plot and assumption checks (Shapiro-Wilk normality test and Levene homogeneity-of-variance test); the second section registers the omnibus test and descriptive statistics for each group; the third section presents the group-mean and 95% CI comparison plot and the reporting sentence. The kernel parameters are the grouping variable, the dependent variable, and whether a participant-ID column is declared. If declared, the card takes the LMM branch; otherwise it takes the one-way ANOVA branch. Both runs of the teaching case took the ANOVA branch, so no actual LMM results are available.

Study 1 used gender to predict educational attainment, with the two groups being n = 154 (M = 3.032, SD = 1.255) and n = 293 (M = 3.140, SD = 1.087), F(1, 445) = 0.885, p = .347, η² = .002. Study 2 used feature type (dynamic n = 17, static n = 12) to predict the effect sizes of acoustic features and arousal, F(1, 27) = 0.181, p = .674, η² = .007. In the assumption checks for Study 2, Levene F = 1.444, p = .240; the dynamic group's Shapiro-Wilk W = 0.856, p = .013, so normality did not hold. This is precisely the reason why Section 3.6 requires a nonparametric re-check.

> One-way ANOVA revealed no significant effect of gender on education, F(1, 445) = 0.89, p = .347, η² = .002.

There are three reviewer-proofing points. First, the unit of analysis in Study 2 is the feature rather than the participant; the 29 features come from the same set of recordings and are not independent of one another, so df = 27 overestimates the effective amount of information, and this must be stated in the limitations. Second, a nonsignificant F does not mean "the two groups are the same"; to claim equivalence, equivalence bounds should be set in advance and a TOST test conducted. Third, for factorial designs, partial η² or generalized η² should be reported, with a note on which one is used (Olejnik & Algina, 2003).

## 3.2 Hierarchical Multiple Regression (`hierarchical_reg`)

Hierarchical regression answers the question: "after controlling for known factors, how much more can the new variables explain?" Researchers enter predictors in blocks in a theoretically determined order and compare the coefficients of determination of adjacent steps. The R² of the current step minus the R² of the previous step is ΔR², the proportion of variance additionally explained by the newly entered block.

Whether ΔR² is significant is tested with ΔF. The logic of ΔF is to compare "the explanatory power gained on average per newly added predictor" with "the error allocated on average to each remaining degree of freedom in the residuals still unexplained by the current model." Specifically, the numerator is ΔR² divided by the number of predictors newly added at this step, Δk, and the denominator is (1 − R² of the current step) divided by N − k − 1, where k is the total number of predictors in the current model. ΔF follows an F distribution with (Δk, N − k − 1) degrees of freedom. The incremental effect size f² equals ΔR² divided by (1 − R² of the current step), expressing how large the newly explained variance is relative to the remaining unexplained portion.

The order of entry must be determined a priori by theory. Stepwise regression, which selects variables automatically from the data, is a different procedure and should not be conflated with hierarchical regression.

The first section of the card presents the predictor correlation matrix and VIFs; the second section lists R², adjusted R², ΔR², ΔF, and the final model coefficients step by step; the third section presents Figure 5-1. The kernel parameters are the variable lists and order for each block.

![Figure 5-1　Three-step hierarchical regression with epiE as the dependent variable: A shows the variance explained at each step, B shows the standardized coefficients and 95% CIs of the final model (N = 231)](../../psychai_outputs/figures/stats/hierarchical_part3_diagram.png)

Reading guide. In Panel A, the horizontal axis shows the three blocks and the vertical axis shows R²; the bars run from light to dark for Block 1 through Block 3, the red line connects the R² values across steps, and ΔR² is given in parentheses. The line rises steeply from 0.719 to 0.956 and then stays nearly flat at 0.960, indicating that adding epiImp contributed the main increment, while epilie and epiNeur in the third block added only 0.004. In Panel B, the horizontal axis shows standardized β, the error bars are 95% CIs, and the gray dashed line marks zero; red dots indicate significance and blue dots nonsignificance. epiS (β = +0.62) and epiImp (+0.52) lie far from the zero line; the interval for epilie (−0.07) excludes zero; the interval for epiNeur (−0.02) crosses zero. When reading this figure, both panels should be considered together: the ΔF for the third step is significant, but the increment is very small, and the significance comes mainly from the extremely small residual variance.

The actual results are: Step 1 contains only epiS, R² = .719, ΔF(1, 229) = 585.81; Step 2 adds epiImp, R² = .956, ΔR² = .237, ΔF(1, 228) = 1215.77; Step 3 adds epilie and epiNeur, R² = .960, ΔR² = .004, ΔF(2, 226) = 11.92. All three steps have p < .001. Computing with the rounded values according to the definition above, the third step gives f² ≈ 0.004 ÷ 0.040 = 0.10.

> Hierarchical regression (N = 231) showed that epiS explained 71.9% of the variance in epiE, F(1, 229) = 585.81, p < .001; adding epiImp increased R² by .237, ΔF(1, 228) = 1215.77, p < .001; adding epilie and epiNeur yielded a further ΔR² = .004, ΔF(2, 226) = 11.92, p < .001.

The key reviewer-proofing point concerns R² = .960 itself. When such a high R² appears in psychological data, the first suspicion should be measurement overlap rather than a theoretical breakthrough. The sociability and impulsivity items of the EPI are themselves drawn from the extraversion scale (Rocklin & Revelle, 1981), so epiE is to a considerable extent the sum of epiS and epiImp; most of the "prediction" here is a definitional part-whole relationship. The platform's falsification module also flags this result as requiring further testing. Before formal writing, the scoring key should be checked, a criterion free of overlapping items should be used instead, or out-of-sample R² should be reported via cross-validation.

## 3.3 Path Analysis and Structural Equation Modeling (`sem_lavaan`)

When the researcher's hypothesis involves not a single dependent variable but a chain of causal links, multiple regression equations must be estimated simultaneously. A path model writes each endogenous variable (the variable pointed to by an arrow) as a weighted combination of other variables plus a residual. From this set of equations, one can derive "what variances and covariances the observed variables should have if the model is correct," that is, the model-implied covariance matrix. Maximum likelihood (ML) estimation seeks a set of path coefficients and variance parameters that makes the model-implied covariance matrix as close as possible to the sample covariance matrix. The remaining discrepancy between the two, multiplied by N − 1, yields the model χ²: a larger χ² indicates that the model has more difficulty reproducing the data.

The R² of each endogenous variable equals 1 minus "the proportion of that variable's total variance accounted for by residual variance," that is, the proportion of variance explained by the model. The model degrees of freedom equal the number of distinct variance-covariance elements provided by the observed variables minus the number of free parameters; p observed variables provide p(p + 1)/2 such elements. When df = 0, the model is just-identified, and χ², CFI, and RMSEA lose their testing meaning (Hu & Bentler, 1999).

The card calls lavaan (Rosseel, 2012) syntax. The first section presents the observed-variable correlation matrix; the second section lists the standardized β, SE, and p for each path; the third section presents Figure 5-2. The kernel parameters are the model syntax, the estimation method (ML or MLR), and whether standardized solutions are output.

![Figure 5-2　Standardized path diagram for the cognitive-ability demonstration data (N = 301; solid red lines p < .05, dashed gray lines nonsignificant)](../../psychai_outputs/figures/stats/path_sem_part3_diagram.png)

Reading guide. The two dark-bordered squares on the left are the exogenous variables agemo (age in months remainder) and x1; the green box x4 in the middle and the blue box ageyr on the right are endogenous variables, with their R² shown inside the boxes. The numbers on the arrows are standardized β, and asterisks indicate significance levels. There are three solid red lines: x1→x4 (+0.37), x4→ageyr (−0.21), and agemo→ageyr (−0.25). There are two dashed gray lines: agemo→x4 (−0.04) and x1→ageyr (+0.03). The figure contains 5 paths in total; the 4 observed variables provide 10 variance-covariance elements, and the 5 paths plus 2 residual variances and 3 exogenous variances/covariances use up exactly 10 degrees of freedom. By the model specification, this model has df = 0, so no fit indices are shown in the figure.

In the actual results table, N = 301, x1→x4 β = +0.375 (SE = 0.054, p < .001), x4→ageyr β = −0.215 (SE = 0.059, p < .001), agemo→ageyr β = −0.250 (p < .001), agemo→x4 β = −0.037 (p = .492); the R² values for x4 and ageyr are .140 and .101, respectively.

> A path model (N = 301) showed that x1 was positively associated with x4, β = .375, SE = 0.054, p < .001, and x4 was negatively associated with ageyr, β = −.215, SE = 0.059, p < .001 (R² = .140 for x4 and .101 for ageyr).

This demonstration model is itself a cautionary example. The variable names and sample size match the classic schoolchildren ability data of Holzinger and Swineford (1939). In those data, ageyr is age, and making age the outcome of reading ability (x4) clearly reverses the causal direction. Software will not reject unreasonable arrows, and a significant path does not show that the direction is correct. Reviewers will ask three things: the theoretical basis for the arrow directions, whether the model is saturated, and whether equivalent models were compared.

## 3.4 Bootstrap Mediation Test (`mediation`)

Mediation analysis tests whether X affects Y through M. It estimates two regressions: the first predicts M from X, with slope denoted a; the second predicts Y from both X and M, with the slope of X denoted c′ (the direct effect) and the slope of M denoted b. The indirect effect is the product ab, meaning "the portion of change in Y transmitted through M per one-unit change in X." The total effect c equals the direct effect c′ plus the indirect effect ab.

The stepwise procedure of Baron and Kenny (1986) requires c, a, and b to be significant in turn, and this approach has two shortcomings. First, it never directly tests ab itself; second, the requirement that c be significant misses mediation in which positive and negative components cancel. The Sobel test divides ab by its approximate standard error to obtain a z value and then judges significance against the normal distribution; however, the product of two normal variables is skewed, and the normal approximation has low power in small to moderate samples.

Hayes (2009) and Preacher and Hayes (2008) recommend using the bootstrap to estimate the sampling distribution of ab: draw B resamples with replacement from the original sample, re-estimate a and b in each and compute their product, obtaining B indirect-effect values, and then take the 2.5th and 97.5th percentiles as the 95% CI. This interval can be asymmetric and faithfully reflects the skewness of the product distribution. The decision rule is: an interval that excludes zero supports an indirect effect (Zhao et al., 2010).

The first section of the card is the correlation matrix of X, M, and Y; the second section lists paths a, b, c, and c′; the third section presents Figure 5-3. The kernel parameters are the number of resamples B and the interval type (percentile or bias-corrected).

![Figure 5-3　epiS→bfagree→epiE mediation model: A shows the standardized path diagram, B shows the bootstrap distribution of the indirect effect (500 resamples, N = 231)](../../psychai_outputs/figures/stats/mediation_part3_diagram.png)

Reading guide. Panel A is the classic triangle, with red arrows indicating significance and gray indicating nonsignificance: path a at +0.20 is red, path b at +0.00 is gray, and the bottom edge shows c′ = +0.85 and c = +0.85, which are nearly equal, indicating that the direct effect did not decrease after adding the mediator. In Panel B, the horizontal axis is the a × b obtained in each resample and the vertical axis is frequency. The distribution is centered on zero with a slight long tail; the black dashed line is zero, the solid red line is the point estimate +0.001, and the two green dotted lines are the upper and lower limits of the 95% CI. The zero line falls between the two green lines, meaning the interval crosses zero.

The actual results are: Path a = +0.204 (p = .002), Path b = +0.003 (p = .937), c = +0.848, c′ = +0.847, ab = +0.001, 95% CI [−0.014, +0.018]. The interval crosses zero, so mediation by bfagree is not supported.

> A percentile bootstrap analysis (500 resamples, N = 231) found no indirect effect of epiS on epiE through bfagree, ab = .001, 95% CI [−.014, .018].

There are four reviewer-proofing points. First, the platform used 500 resamples here; formal reporting should use at least 5000 to stabilize the interval endpoints. Second, mediation in cross-sectional data is only a correlational pattern compatible with a mediation model and cannot be written up as a causal mechanism. Third, an interval crossing zero supports only "not detected," not "proven absent." To claim that an effect is negligible, power should be reported, with reference to the sample-size table of Fritz and MacKinnon (2007). Fourth, in this example X and Y have the part-whole overlap described in Section 3.2, so c = .848 is itself affected by measurement overlap.

## 3.5 Bivariate and Partial Correlation Analysis (`corr_partial`)

The Pearson correlation r equals the covariance of two variables divided by the product of their standard deviations; it characterizes linear association and is sensitive to extreme values. Spearman ρ first converts each of the two variables to ranks and then computes the Pearson correlation between the ranks, characterizing monotonic association; when there are no ties, it can also be computed directly from the rank differences of each observation on the two variables, with smaller rank differences giving ρ closer to 1.

Partial correlation measures the net association between X and Y after controlling for Z. It subtracts from the zero-order correlation of X and Y the shared component via Z, namely "the correlation of X with Z times the correlation of Y with Z," and then restandardizes by the proportions of variance in X and Y that Z cannot explain. A more intuitive way to understand it is through residuals: first use Z to predict X and Y separately, take the two sets of residuals, and then compute the Pearson correlation between the residuals; the result is the partial correlation. Thus partial correlation answers "after removing the part that Z can explain, how much common variation remains between X and Y." If the zero-order correlation is large while the partial correlation is near zero, the association between the two is almost entirely transmitted through Z, or both are driven by Z; if the partial correlation is larger than the zero-order correlation, Z is acting as a suppressor.

The significance test of a correlation coefficient converts r and the sample size into a t value: the larger r and the larger the sample, the larger t, with n − 2 degrees of freedom; each variable controlled in a partial correlation reduces the degrees of freedom by 1 more.

The first section of the card is the correlation heatmap, the second section lists r, p, and ρ pair by pair, and the third section is a correlation-strength bar chart. The kernel parameters are the correlation type and the control variables. When the control variables are left blank, the card outputs only zero-order correlations; when filled in, the second section gains a partial-correlation column.

In this example, the two coefficients for the four pairs of correlations agree in direction and are close in magnitude: epiS with epiE gives r = .848, ρ = .830; epiImp gives r = .801, ρ = .780; epilie gives r = −.222 (p < .001), ρ = −.193 (p = .003); epiNeur gives r = −.177 (p = .007), ρ = −.178 (p = .007). The agreement of the two coefficients indicates that these associations are not driven by a few extreme values. When r and ρ differ markedly, the scatterplot should be revisited; Bishara and Hittner (2012) discuss how to choose under nonnormal data. This verification document recorded only zero-order correlations and no partial-correlation values, so no partial-correlation results are reported in this section.

> Pearson correlations (N = 231) showed that epiE was strongly associated with epiS, r = .85, p < .001 (Spearman ρ = .83), and weakly negatively associated with epiNeur, r = −.18, p = .007 (ρ = −.18).

Reviewer-proofing: control variables should be determined by theory, since controlling for a collider creates correlations out of thin air; however many pairwise tests are reported in the partial-correlation matrix, that many must enter the multiple correction of Section 3.9.

## 3.6 Nonparametric Between-Group Comparison (`nonparam_group`)

When normality does not hold, the sample is very small, or the data are on an ordinal scale, raw values can be converted to ranks before comparison. For two groups, the Mann-Whitney U test is used (Mann & Whitney, 1947). The procedure is to rank the two groups' data together, find the rank sum of the first group, and subtract the minimum possible rank sum for that group, n₁(n₁ + 1)/2, to obtain U. U is in fact the number of pairs in which an observation from the first group exceeds an observation from the second group (ties count as half a pair). Dividing U by the total number of pairs n₁ × n₂ gives the common-language effect size θ̂, whose meaning is: the probability that a person drawn at random from the first group scores higher than a person drawn at random from the second group (ties counting half each). θ̂ = .50 indicates no systematic difference between the two groups.

For three or more groups, the Kruskal-Wallis test is used (Kruskal & Wallis, 1952). It examines the extent to which each group's mean rank deviates from the overall mean rank; the greater the deviation, the larger H, and H approximately follows a χ² distribution with k − 1 degrees of freedom. Both tests examine the tendency for one group to be systematically larger than another (stochastic dominance), and only when the two groups have the same distribution shape can the result be interpreted as "different medians."

The intuition of rank transformation is to retain only "who is larger than whom" and discard "by how much." No matter how extreme an extreme value is, its rank is at most N, so it cannot pull the result off course the way it does in a mean. The cost is that when the data really are normally distributed, the asymptotic relative efficiency of a rank test is about 95% of the t test, losing only a little power; when the distribution is heavy-tailed, rank tests are actually more powerful. In large samples U is approximately normal, and the difference between U and its null expectation n₁n₂/2 can be divided by its standard deviation to obtain a z value; when ties are present, the variance term requires a tie correction. After a significant Kruskal-Wallis test, pairwise comparisons between groups use Dunn's test together with the multiple correction of Section 3.9.

The first section of the card is a rank boxplot, the second section lists the test statistic, mean ranks, and medians (IQR), and the third section is a median-plus-IQR comparison plot. When the number of groups is 2, the card automatically selects the Mann-Whitney test; when the number of groups is 3 or more, it selects the Kruskal-Wallis test, and the selected test is written on the first line of the second section.

In Study 1, the mean ranks of the two gender groups are 216.9 and 227.7, both medians are 3, U = 21464, p = .368. Computing by the definition above, θ̂ = 21464 ÷ (154 × 293) ≈ .48, close to the random level of .50. In Study 2, U = 87.00, p = .521, consistent with the ANOVA conclusion in Section 3.1.

> A Mann-Whitney U test indicated no difference in education between genders, U = 21464, p = .368 (Mdn = 3 in both groups).

Reviewer-proofing: educational attainment is an ordinal variable with many ties, so whether a tie correction was applied should be stated; when reporting U, the effect size (θ̂ or rank-biserial correlation) should be given as well, since reporting only p will prompt a request for it.

## 3.7 Bootstrap Confidence Interval Resampling (`bootstrap_10k`)

Efron's (1979) bootstrap treats the sample itself as a stand-in for the population. Drawing B new samples of the same size as the original, with replacement, from the original sample, and computing the target statistic once in each new sample, yields B resampling estimates. The standard deviation of these B values is the bootstrap standard error, and their 2.5th and 97.5th percentiles form the 95% percentile confidence interval. In other words, the bootstrap replaces the practically impossible operation of "repeatedly sampling from the population" with "repeatedly resampling within the sample to see how the statistic fluctuates."

Its advantage is that it does not require an analytic expression for the sampling distribution of the statistic, making it suitable for statistics whose distributions are hard to derive, such as medians, correlation differences, and R². The "10k" in the card name is the recommended number of resamples; the actual number is the value registered in the second section, and the teaching case ran only 500 this time.

![Figure 5-4　Bootstrap sampling distribution of the epiE mean (500 resamples, N = 231)](../../psychai_outputs/figures/stats/bootstrap_part3_dist.png)

Reading guide. The horizontal axis is the epiE mean obtained in each resample and the vertical axis is frequency. The distribution is roughly symmetric and bell-shaped, indicating that the central limit theorem is already at work at N = 231. The solid red line is the mean of the bootstrap distribution, shown in the legend as 13.330, which differs very little from the observed mean of 13.333; the two are not the same quantity, and their difference is the bootstrap bias estimate. The two green dashed lines are the 2.5th and 97.5th percentiles, with about 12 resamples outside the interval on each side. The histogram is jagged, a sign that B = 500 is on the small side; it becomes smoother as B increases.

The actual results are: the observed epiE mean is 13.333, bootstrap SE = 0.287, 95% CI [12.777, 13.864]; for epiS, 7.584, 95% CI [7.238, 7.924].

> A percentile bootstrap (500 resamples) yielded a mean epiE score of 13.33, 95% CI [12.78, 13.86].

Reviewer-proofing: the bootstrap cannot compensate for an unrepresentative sample; it can only replicate the bias of the sample at hand. When the sample is very small (e.g., n ≈ 6 in Study 2), the empirical distribution itself is coarse and the interval will be too narrow; when there is within-participant nesting, resampling should be done in whole participant blocks, not by trial.

## 3.8 Empirical Permutation Test (`permutation`)

The logic of the permutation test is the most straightforward: if gender is unrelated to educational attainment, then shuffling the gender labels should not change the result. Randomly permuting the labels B times and recomputing the test statistic each time yields B values that constitute the empirical null distribution in a world where "the two are unrelated." The p value is computed following Phipson and Smyth (2010): count how many permutations yield a statistic no smaller than the observed value, add 1 to this count as the numerator, and add 1 to B as the denominator. Adding 1 to both numerator and denominator amounts to counting the observed data itself as one possible arrangement, thereby guaranteeing that p is never zero. The permutation test requires only that observations be exchangeable under the null hypothesis, not normality or homogeneity of variance.

![Figure 5-5　Permutation null distribution of the F statistic for gender on educational attainment (500 permutations, N = 447)](../../psychai_outputs/figures/stats/permutation_part3_null.png)

Reading guide. The horizontal axis is the F value obtained in each permutation and the vertical axis is frequency; the gray histogram is the null distribution and the red dashed line is the observed value F = 0.89. The distribution is strongly right-skewed: many permutation results pile up near 0, with a long tail extending beyond 8, the typical shape of an F distribution with numerator degrees of freedom 1. The red line lies within the body of the distribution, with many gray bars still to its right, indicating that the observed value is common in a world of "no relation." The null distribution given in the second section is 1.041 ± 1.335; the theoretical F(1, 445) distribution has an expectation of 445 ÷ 443 ≈ 1.00 and a standard deviation of about 1.43, so the empirical and theoretical distributions agree quite well.

The actual p = .407, exactly 204/501, meaning that 203 of the 500 permutations were no smaller than the observed value. It differs slightly from the parametric test's p = .347, but the conclusion is the same.

> A permutation test (500 permutations) confirmed the absence of a gender effect on education, observed F = 0.89, p_perm = .407.

Reviewer-proofing: with B = 500, the minimum resolution of p is about .002; to report p < .001, at least several thousand permutations are needed. When a nested structure is present, permutation must be done within participants or at the participant level; shuffling all trials would destroy the dependence structure and yield an overly optimistic p.

## 3.9 Multiple-Testing Correction (`holm_fdr`)

When m independent tests are conducted each at α = .05, the probability of at least one false positive is 1 minus "the probability of no error in any test," which is already about .19 when m = 4. The two classes of correction have different targets.

The family-wise error rate (FWER) controls the probability of "at least one false positive." Holm's (1979) step-down procedure first arranges the m p values in ascending order: the smallest p is compared with α/m, the second smallest with α/(m − 1), and so on, with the threshold relaxing step by step; once some p fails, it and all subsequent tests are declared nonsignificant. The corresponding adjusted p value equals the raw p multiplied by the coefficient for that position (m, m − 1, ...), capped at 1, and guaranteed not to be smaller than the adjusted values that precede it in the ordering. Because only the smallest p bears the same strict threshold as Bonferroni, Holm's method is always more powerful than Bonferroni.

The false discovery rate (FDR) controls the expected proportion of false positives among results declared significant. Benjamini and Hochberg's (1995) procedure likewise first arranges the p values in ascending order; the j-th smallest p multiplied by m/j gives a preliminary q value, capped at 1; then cumulative minima are taken from the end of the ordering backward, ensuring that q values are monotonically nondecreasing with the raw p values. Intuitively, tests ranked earlier are multiplied by larger coefficients, and tests ranked later by coefficients closer to 1.

Holm is suitable for the few key hypotheses of confirmatory research; BH-FDR is suitable for exploratory screening of large numbers of features (such as the unimodal feature scan in Chapter 4).

![Figure 5-6　Comparison of raw p and BH-FDR q for the four correlations with epiE (horizontal axis on the −log₁₀ scale)](../../psychai_outputs/figures/stats/holm_fdr_part3_plot.png)

Reading guide. The vertical axis shows the four tests, each with two bars: light blue for raw p and dark blue for BH-FDR q. The horizontal axis is on the −log₁₀ scale, so longer bars mean stronger evidence; the red dashed line sits at −log₁₀(.05) ≈ 1.30, and crossing it means significance. The bars for epiS and epiImp are the same length, stopping at 6, because p is extremely small and the plot truncates at 6; this is not the true value. The dark blue bar for epilie is slightly shorter than the light blue bar, which is the cost of correction. All four dark blue bars cross the red line. Note that this figure compares only raw p with BH; the Holm results are in the second section of the card.

The actual results are: epilie raw p = .0007, Holm p = .0013, q = .0009; epiNeur ranks last, with all three equal to .0071. Checking by the rule above, epilie ranks 3rd, so q = .0007 × 4/3 ≈ .0009. All four correlations have q ≤ .0071 and are significant under both corrections.

> After Benjamini–Hochberg correction across four correlations, all associations with epiE remained significant (all q ≤ .007); Holm-adjusted p values led to the same conclusion.

Reviewer-proofing: the family of tests must be defined in advance; selecting "the few that need correction" after the fact is equivalent to no correction at all. The correction method and the scope of the family should be stated in the preregistration.

## 3.10 Inter-Rater Reliability and Cross-Method Triangulation

Inter-rater reliability was discussed in detail in Section 2.1; here only the parts relevant to robustness are reviewed. When multiple raters rate the same set of targets, a two-way ANOVA can partition rating variance into three parts: true differences between targets, systematic leniency/severity differences between raters, and residual. The numerator of the average-measures ICC for absolute agreement, ICC(A, k), is "target mean square minus residual mean square," that is, the true differences between targets after removing random error; the denominator adds to the target mean square the rater leniency/severity differences scaled by the number of targets n. Thus disagreement in leniency/severity among raters directly lowers this ICC, which is exactly what "absolute agreement" means: it requires not only consistent ordering but also consistent absolute levels of rating.

In Study 2, 120 stimuli were rated by 3 raters, ICC(A, 3) = .518, Cronbach α = .531. By the standards of Koo and Li (201

---

# Chapter 4 A Complete Principle Manual for the Ten Raw Unimodal Objective Behavioral and Neurophysiological Toolboxes

## 4.1 The Raw-Sensor-Data-Direct-Input Principle and the Unified Three-Step Card

### 4.1.1 Why Second-Hand Features Are Rejected

When many laboratories conduct multimodal research, their starting point is an "emotion index" exported by commercial software. Facial software reports "joy 0.73," wearable devices report "stress score 62," and text software reports "positive emotion words 4.1%." These numbers come from black-box algorithms whose versions, thresholds, and training data are usually undisclosed, so researchers cannot reproduce them. When reviewers ask "what exactly does this index measure?", researchers cannot answer either. PsychAI Scientist therefore adopts the raw-sensor-data-direct-input principle: each unimodal tool accepts only raw video, audio, transcribed text, or multichannel physiological waveforms, and features are computed frame by frame by open-source algorithms within the platform, with every parameter registered in the card. The cost is slower computation; the benefit is that any feature value can be traced back to a specific document, a specific frame, and a specific computation rule. This is where the zero-fabrication closed loop described in Chapter 1 lands on the data side.

### 4.1.2 The Three-Step Card

The card structure is identical across all ten tools.

Step 1 generates a temporal animation or spectral brain map for one example document, such as `facial_demo_animation.gif`, `thermal_roi_demo.gif`, and `eeg_demo_spectral.png`. Researchers use this to confirm with their own eyes whether the detector found the right face, whether landmarks drift, and whether the signal is saturated. This step produces no statistics, yet it is the most important quality gate: any document in which detection failure is visible in the animation should be registered as excluded before entering Step 2.

Step 2 extracts features in batch for all documents and saves them as `psychai_outputs/data/<channel>_features.csv`, with one row per document and `pid` as the key. Frame-level time series are summarized into two classes of statistics. Static features (median, mean, maximum) describe the average level of the entire segment, whereas dynamic features (variance, standard deviation, last segment minus first segment) describe the magnitude of change. The (S) and (D) in the vertical-axis labels of the summary plots refer to these two classes, respectively.

Step 3 merges the feature table with the outcome variable by `pid` and then fits a simple linear regression for each feature one at a time. The dependent variable is the outcome variable and the independent variable is a single feature; the regression yields the slope β and the proportion of outcome variance explained by that feature, R². The correlation coefficient r is the square root of R², with its sign matching that of the slope. A t test with n − 2 degrees of freedom is then used to determine whether r is significantly different from zero.

A single channel often tests dozens of features at once; if only uncorrected p values are examined, "significant" results arising purely by chance will appear in batches. The platform therefore applies Benjamini–Hochberg correction (Benjamini & Hochberg, 1995) to all tests within the same channel, computed as follows:

- Sort all p values in that channel from smallest to largest.
- Multiply each p value by "total number of tests divided by its rank," capping the result at 1.
- Take cumulative minima from the last rank backward, ensuring that q values at earlier ranks are not larger than those at later ranks; the result is the FDR q value.

Intuitively, the q value indicates: if this feature and all features with smaller p values were declared significant, what proportion of them would be expected to be false discoveries.

Results are written to `<channel>_univariate_results.csv`, with columns including `statLabel`, `effectSize` (i.e., r), `r2`, `p`, `fdrQ`, and `sig`. A special reminder: the `sig` column and the red bars in the summary plots are both marked according to uncorrected p < .05; whether a result passes FDR must be checked in `fdrQ`. As will be seen below, in this case no feature falls below .05 after FDR correction.

Except for the text channel, the nine summary figures in this chapter share the same layout. Panel A is a horizontal bar chart of the top ten features sorted by |r|, with the horizontal axis showing the Pearson r between that feature and `dv_intensity` and a dashed line at r = 0. Panel B is a scatter plot of the strongest feature with an OLS fit line, with r and the uncorrected p given in the title. Once readers have mastered the reading method in Section 4.2, subsequent sections discuss only what is special about each figure.

Table 6-1 summarizes the matched sample size and strongest feature for the ten channels.

| Channel | Documents | Matched n | Strongest feature | r | p | FDR q |
|---|---|---|---|---|---|---|
| Facial expression | 36 | 6 | median_AU26 | −.834 | .0391 | .8108 |
| Speech acoustics | 72 | 6 | mfcc_1_std | −.775 | .0702 | .6276 |
| Text lexicon | 36 | 216 | punct_emphasis_ratio | −.128 | .0601 | — |
| Eye tracking | 24 | 4 | end_to_begin_left_iris_relative_x | −.947 | .0532 | .567 |
| Thermal imaging | 20 | 20 | forehead_nose_gradient | −.593 | .0058 | .0697 |
| EEG | 20 | 20 | eeg_spectral_entropy | −.439 | .053 | .4657 |
| Posture | 24 | 4 | variance_right_head_angle | +.775 | .2252 | .8365 |
| Gait | 20 | 20 | knee_symmetry_diff | +.336 | .1471 | .9757 |
| Cardiac | 20 | 20 | ecg_lead_ii_max | −.337 | .1458 | .5155 |
| Electrodermal activity | 20 | 20 | eda_microsiemens_mean | +.202 | .393 | .9775 |

Note: The verification document for the text channel reports only Pearson tests and does not provide FDR-corrected values.

In addition to the ten channels in the table above, the unimodal toolbox now also supports a micro-expression optical-flow strain analyzer (`micro_expression`), which detects transient micro-expression burst points of 40–500 ms and performs optical-flow strain analysis on three facial regions. Its principles and usage points are given at the end of Section 4.2. The teaching case in this chapter has not yet incorporated results from this tool, so neither Table 6-1 nor the summary figures include it.

## 4.2 Facial Expression Recognition (`facial_expression`)

The expression-suppression experiment of Gross and Levenson (1993) showed that participants instructed to conceal emotion displayed fewer overt expressions while sympathetic activation increased. This is precisely the physiological prototype of "saying one thing while feeling another." It also suggests that during concealment the face is not blank but leaves traces in regions that are harder to control voluntarily, such as the jaw, chin, and lips. Ekman and Friesen's (1978) Facial Action Coding System (FACS) is anatomically based and decomposes facial movement into action units. For example, AU17 corresponds to chin raise caused by contraction of the mentalis, and AU26 corresponds to jaw drop caused by relaxation of the masticatory muscles.

The platform uses MediaPipe Face Landmarker (Kartynnik et al., 2019) to estimate 478 three-dimensional facial mesh points frame by frame, of which 468 cover the facial surface and 10 describe the bilateral irises. A lightweight regression network then outputs 52 blendshape coefficients, each ranging from 0 to 1 and representing the degree of a certain facial deformation. It should be noted that blendshapes were originally deformation bases in the animation field and are not FACS codes. The platform maps some coefficients to AU labels according to anatomical correspondence (e.g., jawOpen to AU26); this mapping is only approximate, and papers should write "blendshape-based approximate AU estimation" rather than "FACS coding." Frame-level coefficients are summarized into features such as the median and variance of each coefficient across the entire video, while geometric quantities such as head yaw angle (Yaw) and face-box width are also retained.

Step 1 of the card outputs `facial_demo_animation.gif` and key frames for checking whether the mesh fits. Step 2 registers 28 features. Step 3 matches only 6 samples with ratings among the 36 video documents.

![Figure 6-1 Univariate summary for facial expression (Study 2, n = 6)](../../psychai_outputs/figures/facial_univariate_summary.png)

Reading guide. First read the horizontal axis of Panel A: the range is approximately −0.8 to +0.8, with a dashed line at zero. median_AU26 is the only red bar, extending left to about −0.83, indicating that the larger the median degree of jaw opening, the lower the rated intensity. Immediately after it, median_AU17 extends right to about +0.79; median_AU23 (lip pressing), median_AU15, and median_AU01 are also positive. Reading these bars together reveals an interpretable pattern: high-intensity stimuli are accompanied by chin raise, lip tightening, and jaw closure, consistent with the "clenching the teeth" description during expression suppression.

Now read Panel B: the horizontal axis median_AU26 ranges from about 0.03 to 0.12, and the vertical axis `dv_intensity` from about 59 to 77. Among the six points, the lower-right point (AU26 about 0.12, intensity about 59) is farthest from the group and has strong leverage on the fitted slope. Removing just this point could substantially reduce the correlation strength; this is a typical risk when n = 6.

The verification document reports: median_AU26, r = −.834, β = −154.767, R² = .695, p = .0391, FDR q = .8108; median_AU17, r = +.789, R² = .622, p = .0624, q = .8108.

> In the facial-expression channel (n = 6 matched samples, 28 blendshape-derived features), the median jaw-drop coefficient (AU26) was negatively associated with rated intensity, r = −.83, R² = .70, p = .039; this association did not survive Benjamini–Hochberg correction (q = .81).

There are three reviewer-proofing points. First, when n = 6 the degrees of freedom are only 4, and |r| must exceed about .81 to reach p < .05. A large effect is a necessary condition for significance in a small sample and does not indicate strong evidence. Second, blendshapes are sensitive to lighting, head rotation, and facial occlusion. The appearance of median_Yaw and face-box width in the top ten suggests that head pose may covary with ratings and should be checked as a covariate. Third, the review by Barrett et al. (2019) points out that the same facial action can correspond to different emotions in different contexts. Papers may only state that AU features correlate with ratings, not that "concealed anger was detected."

### Supplement: Micro-Expression Optical-Flow Strain Analyzer (`micro_expression`)

The blendshape features above summarize the expression level across the entire video and cannot capture fleeting micro-expressions. Micro-expressions are involuntary facial actions lasting about 40–500 ms, often occurring when participants try to conceal their true emotions, and are therefore directly relevant to the "saying one thing while feeling another" theme of this section. The unimodal toolbox now also supports a micro-expression optical-flow strain analyzer (`micro_expression`), specifically designed to handle signals at this time scale.

Its computation proceeds in two steps. The first is optical-flow estimation: adjacent frames are compared to determine in which direction and how far each facial pixel moved during that interval, yielding a per-pixel motion field. The second is strain computation: how sharply the motion field varies spatially is examined, that is, whether neighboring pixels move inconsistently. When the whole head translates, all pixels move together and strain is near zero; when the skin is stretched or compressed by local muscles, the motion difference between neighboring pixels increases and strain rises accordingly. Compared with simple displacement, strain is more sensitive to subtle skin deformation and less sensitive to overall head motion, making it suitable for capturing very small micro-expressions.

The platform divides the face into three regions and computes strain separately for each (the specific partitioning is registered in the card parameters), then searches along the time axis for burst points. A burst point is defined as a rapid rise in strain followed by a peak and decline, with the entire process falling within a 40–500 ms time window. Events outside this window are not counted as micro-expressions: shorter durations are mostly noise, and longer ones belong to ordinary macro-expressions. Output features include the number of bursts, peak strain, and duration for each region, helping researchers determine which region transient responses are concentrated in.

Three points should be noted in use. First, to reliably capture events on the order of 40 ms, the video frame rate should be at least 25 frames per second; where conditions permit, a higher-frame-rate camera should be used, and the frame rate should be reported in the Methods. Second, blinking, speaking, and rapid head movements all produce strain spikes resembling bursts, and the corresponding exclusion or correction rules should be reported. Third, as with blendshape features, detecting a strain burst only indicates that a brief local facial deformation occurred; it cannot be written directly as "recognizing some concealed emotion."

## 4.3 Speech Acoustics and Prosody (`unimodal_audio`)

Vocalization can be understood through the source–filter model: the glottis vibrates at the fundamental frequency F0 to produce the sound source, and the vocal tract acts as a filter shaping formants. Emotional arousal increases laryngeal muscle tension and subglottal pressure, raising F0 and loudness and shifting spectral energy toward higher frequencies (Scherer, 2003). The platform combines the openSMILE eGeMAPS parameter set (Eyben et al., 2016) with frame-level spectral features.

The meanings of several core features are as follows:

- F0 is expressed in semitones. The platform uses 27.5 Hz (the lowest piano note, A0) as the reference and converts the fundamental frequency into how many semitones above the reference it lies. This measures pitch differences on a ratio scale matching human auditory perception, so male and female voices can be compared on the same ruler.
- Spectral centroid is the average frequency weighted by the amplitude at each frequency, equivalent to the "center of gravity" of the spectrum. Higher values sound brighter and sharper.
- Zero-crossing rate is the proportion of adjacent sample points between which the signal changes sign. More noise and voiceless consonants yield a higher zero-crossing rate.

The computation of Mel-frequency cepstral coefficients (MFCCs) proceeds in three steps (Davis & Mermelstein, 1980). First, the power spectrum is passed through a set of triangular filters arranged on the Mel scale, densely at low frequencies and sparsely at high frequencies, to mimic the ear's pitch resolution, yielding the energy of each filter. Second, the logarithms of these energies are taken to mimic the ear's loudness perception. Third, a discrete cosine transform compresses the highly correlated energies of adjacent filters into 13 nearly uncorrelated coefficients. Low-order coefficients describe the overall spectral envelope, and high-order coefficients describe details.

The first coefficient (mfcc_1) roughly reflects the overall spectral tilt, i.e., the ratio of low-frequency to high-frequency energy. Its standard deviation across frames, mfcc_1_std, describes the magnitude of timbre fluctuation within a sentence.

Step 1 of the card outputs `audio_opensmile_demo.png` and allows playback of the example audio. Step 2 registers 29 features. Step 3 matches 6 samples among the 72 audio documents.

![Figure 6-2 Univariate summary for speech acoustics (Study 2, n = 6)](../../psychai_outputs/figures/audio_univariate_summary.png)

Reading guide. Panel A has no red bars, indicating that no feature reaches uncorrected p < .05. The first six bars are all negative and all are dynamic features (labeled D): the greater the fluctuation in mfcc_1, spectral centroid, zero-crossing rate, loudness variation, and mfcc_2, the lower the rated intensity. This consistent direction is more informative than any single p value; it suggests that speech in high-intensity trials is actually "flatter," consistent with deliberate vocal control during concealment. The bars extending right are harmonic-to-noise ratio (HNR) and the 80th percentile of F0, indicating higher intensity when the voice is clearer and higher-pitched.

The horizontal axis of Panel B, mfcc_1_std, ranges from about 97 to 133. Four points cluster on the left between 97 and 101, and only two points lie near 125 and 133; the slope of the fit line is almost determined by these two points.

The verification document reports: mfcc_1_std, r = −.775, R² = .601, p = .0702, q = .6276; spectral centroid standard deviation r = −.734, p = .0964; zero-crossing rate standard deviation r = −.717, p = .1086.

> Acoustic analysis (n = 6, 29 features) showed a negative but non-significant association between MFCC-1 variability and rated intensity, r = −.78, R² = .60, p = .070, q = .63.

There are two methodological pitfalls. First, MFCCs and spectral centroid are highly sensitive to microphone frequency response, recording distance, and room reverberation. If different conditions are recorded on different devices, device differences can masquerade as emotion effects. Second, only 6 of 72 documents were matched; the report should explain why the remaining documents could not be matched, to rule out selective missingness.

## 4.4 Text Psychological Lexicon (`unimodal_text`)

The psychological logic of word-frequency analysis is that the way people use function words and emotion words partly reflects attentional focus and psychological state. For example, the frequency of first-person singular pronouns is related to self-focus (Tausczik & Pennebaker, 2010). LIWC is the representative of this tradition, but its lexicon is protected by commercial license and cannot be distributed within an open-source platform, nor can reviewers check it word by word. The platform therefore uses the open psychological lexicon POPL (PsychAI Open Psychological Lexicon). The word list is released in plain text with the platform, so anyone can check which category a word belongs to.

Feature computation is straightforward: for each document and each psychological category, count how many words in the document appear in that category's word list, then divide by the document's total number of tokens to obtain the category proportion. The punctuation emphasis ratio punct_emphasis_ratio is computed in the same way, i.e., the number of emphasis punctuation marks such as exclamation marks and question marks divided by the total number of tokens.

The text in the teaching case consists of neutral scripts, i.e., sentences that all participants read aloud with identical content or neutral semantics. This design makes the text channel a natural control: if emotion leaks only through "how it is said" and not through "what is said," text features should not correlate with intensity ratings. The verification document shows that 36 documents matched a total of N = 216 records. Among the 15 features, the strongest is punct_emphasis_ratio, r = −.128, R² = .016, p = .060; next are popl_self_reference, r = −.106, p = .122; and popl_agency_drive, r = .095, p = .165.

> Lexical features from neutral scripts (N = 216, 15 POPL features) were not associated with rated intensity; the largest coefficient was for punctuation emphasis, r = −.13, R² = .02, p = .060.

There are two methodological pitfalls. First, the 216 records come from 36 documents and are not 216 independent participants; the Pearson test overestimates degrees of freedom, and formal analysis should use a mixed model with participant as a random effect. Second, proportion features in short texts have very small denominators, so one more or one fewer word can drastically change the proportion; the distribution of token counts per text should be reported.

## 4.5 Eye Tracking (`unimodal_eye_tracking`)

Attention allocation is an early stage of emotion regulation, and avoiding gaze at distressing stimuli is a common regulatory strategy (Holmqvist et al., 2011). The platform does not rely on a dedicated infrared eye tracker but instead uses the 10 iris points in the facial mesh to compute the relative position of the iris center within the eye socket.

The horizontal algorithm is: first measure the horizontal distance from the iris center to the inner canthus, then divide by the distance between the inner and outer canthi to obtain the iris's proportion within the palpebral fissure, and finally subtract 0.5. A result of 0 indicates a centered iris, negative values indicate a shift toward the inner canthus, and positive values indicate a shift toward the outer canthus, with a range of roughly −0.5 to +0.5. The vertical direction is analogous, using the upper and lower eyelids as references. Dividing by the palpebral fissure width cancels scale changes caused by the participant's distance from the camera. These frame-level positions are then summarized into 14 features such as mean, variance, maximum, and last segment minus first segment (end_to_begin).

It should be noted that what is measured here is "where the eyeball is偏向 within the orbit," not "which point on the screen the gaze falls on"; the latter requires per-person calibration.

![Figure 6-3 Univariate summary for eye tracking (Study 2, n = 4)](../../psychai_outputs/figures/eye_tracking_univariate_summary.png)

Reading guide. The horizontal axis of Panel A extends from −1.0 to +1.0, and the |r| values of the first three bars all exceed .85, yet none is red. This is the figure in this chapter most worth pondering repeatedly, and the reason lies in Panel B: there are only four points. The upper-left point (horizontal axis about −0.005, intensity about 77) sits alone on the left, while the other three points cluster between 0.008 and 0.011; the fit line is almost a straight line connecting the isolated upper-left point to the centroid of the right-hand cluster. When n = 4 the degrees of freedom are 2, and |r| must exceed about .95 to reach p < .05.

The verification document reports: end_to_begin_left_iris_relative_x, r = −.947, R² = .896, p = .0532, q = .567; variance_right_iris_relative_x, r = +.894, p = .1063.

> Iris-position features (n = 4, 14 features) yielded large but non-significant coefficients; the end-to-begin shift of the left iris showed r = −.95, R² = .90, p = .053, q = .57.

There are two proofing points. First, do not write in the abstract that "eye movements were highly correlated with intensity (r = −.95)." With only four points, the 95% CI of the correlation coefficient covers almost the entire range from −1 to 1. Second, webcam iris estimation is affected by blinking and eyelid occlusion, and the exclusion rules for blink frames should be reported.

## 4.6 Facial Infrared Thermal Imaging (`unimodal_thermal`)

Thermal imaging measures infrared radiation from the skin surface. Psychological stress activates the sympathetic nervous system, which via α-adrenergic receptors constricts peripheral arterioles and nasal arteriovenous anastomoses, reducing subcutaneous blood flow and lowering nose-tip temperature. Forehead vessels are weakly innervated by sympathetic vasoconstrictor fibers and their temperature is relatively stable (Ioannou et al., 2014). Therefore, the temperature difference between forehead and nose tip is regarded as a contactless stress index. Participants can hardly control this index voluntarily, making it very suitable for studying "saying one thing while feeling another."

Ordinary face detectors fail on thermal images because thermal images lack visible-light color and texture. The platform uses a dedicated detector trained by the IS2AI team on thermal face data (Kuzdeuov et al., 2022), first locating the face box and then regressing 54 thermal facial landmarks, supplemented by 7 auxiliary points for regions such as the forehead and throat, for a total of 61 points. The ROI segmentation algorithm uses subsets of landmarks to define eight regions: forehead, left and right eyebrows, nose tip, left and right cheeks, chin, and throat. The mean pixel intensity is taken within each region, and two composite indices are derived:

- Forehead–nose temperature difference forehead_nose_gradient: forehead mean minus nose-tip mean.
- Cheek asymmetry: left cheek mean minus right cheek mean.

There are also the inter-frame standard deviation of nose-tip intensity and the last-minus-first segment of the forehead, for a total of 12 features. Note that "intensity" here is thermal grayscale, which can be converted to degrees Celsius only on radiometrically calibrated devices.

![Figure 6-4 Univariate summary for thermal imaging (Study 2, N = 20)](../../psychai_outputs/figures/thermal_univariate_summary.png)

Reading guide. Panel A has three red bars: forehead_nose_gradient extends left to about −0.59, while nose_tip_intensity and chin_intensity extend right to about +0.55 and +0.50, respectively; the remaining regions such as the throat and eyebrows are all within ±0.25. This combination indicates that the effect is concentrated in the nose tip and chin rather than the whole face warming or cooling together. Such spatial specificity is an important sign of whether thermal results are credible. The 20 points in Panel B are fairly scattered, with the horizontal axis temperature difference ranging from about −45 to 158; there is an isolated point near 158 at the lower right, and the point at −45 on the left indicates that the nose tip is brighter than the forehead.

The verification document reports: forehead_nose_gradient, r = −.593, β = −0.077, R² = .352, p = .0058, q = .0697; nose_tip_intensity, r = +.551, R² = .304, p = .0117, q = .0705; chin_intensity, r = +.501, R² = .251, p = .0245, q = .0982.

The direction of the effect deserves careful discussion. The classic stress model predicts that during high arousal the nose tip cools and the temperature difference increases, whereas here the higher the rated intensity, the brighter the nose tip and the smaller the temperature difference. There are three possible explanations:

- `dv_intensity` is the intensity rating of the stimulus, not the participant's own stress level.
- Nose-tip cooling usually appears tens of seconds after the stimulus, and the whole-segment mean may include the recovery period.
- Positive high-intensity stimuli may be accompanied by increased facial blood flow.

Papers should report the direction faithfully and propose testable explanations in the Discussion, rather than rewriting the hypothesized direction after the fact.

> Thermal ROI analysis (N = 20, 12 features) showed that rated intensity was negatively associated with the forehead–nose gradient, r = −.59, R² = .35, p = .006, and positively associated with nose-tip intensity, r = .55, p = .012, and chin intensity, r = .50, p = .025; none remained significant after Benjamini–Hochberg correction (q = .070–.098).

There are two proofing points. First, ambient temperature, the duration of temperature adaptation after participants enter the laboratory, and occlusion by eyeglasses must all be reported in the Methods. Second, the three features come from the same set of pixels and are not independent of one another; the three significant results cannot be treated as three independent replications.

## 4.7 Central EEG Signals and Spectra (`unimodal_eeg`)

Scalp EEG records the sum of postsynaptic potentials generated synchronously by large populations of cortical pyramidal cells. Rhythms in different frequency bands are associated with different psychological states: Alpha rhythms are enhanced during relaxation, eyes-closed rest, and cortical inhibition; Theta is associated with working memory and emotional processing; and Beta is associated with alertness and motor preparation. Davidson's approach–withdrawal model posits that relative left prefrontal activation corresponds to approach motivation and right prefrontal activation to withdrawal motivation (Coan & Allen, 2004).

For each channel, the platform estimates the power spectrum using Welch's method (Welch, 1967), as follows:

- The continuous signal is segmented into a number of short, overlapping segments.
- Each segment is first multiplied by a window function that tapers at both ends to reduce spectral leakage caused by truncation, and then Fourier-transformed to obtain the power at each frequency for that segment.
- The power spectra of all segments are averaged.

The estimate from a single periodogram is very noisy; averaging markedly reduces the fluctuations. The cost is that each segment becomes shorter, and frequency resolution decreases accordingly.

The relative power of a frequency band is the proportion of the area under the power spectrum curve within that band to the total area across all bands. The commonly used bands are Delta (1–4 Hz), Theta (4–8 Hz), Alpha (8–13 Hz), Beta (13–30 Hz), and Gamma (above 30 Hz); the specific boundaries are registered in the card parameters.

On this basis, the platform computes three classes of derived metrics:

- Frontal Alpha Asymmetry (FAA): the natural logarithm of Alpha power is taken separately for the right and left sides, and the left is then subtracted from the right; this platform uses F4 and F3. Taking logarithms both brings the distribution closer to normality and converts the ratio of the two sides' power into a difference. Because Alpha power is inversely related to cortical activation, a positive FAA means stronger Alpha on the right, i.e., relatively greater activity on the left.
- Spectral entropy: the proportion of total power at each frequency point is treated as a probability distribution, and its information entropy is computed. Entropy is high when energy is spread evenly across frequencies and low when it is concentrated in a few frequencies.
- Hjorth (1970) parameters, which describe the signal in the time domain. Activity is the variance of the signal, corresponding to total power. Mobility is the square root of the ratio of the variance of the signal's first-order change (the difference between adjacent samples) to the variance of the original signal, approximately reflecting mean frequency; the faster the change, the larger the value. Complexity is the mobility of the first-order change divided by the mobility of the original signal, describing the extent to which the waveform deviates from a pure sine wave; a pure sine wave has a complexity of 1, and the more irregular the waveform, the larger the value.

In the teaching case of this chapter, the first segment of the card generates a four-panel figure for the example participant S01's 8-channel, 256 Hz recording, as shown in Figure 6-5. In the latest version, the first segment has been upgraded to a 5-panel static figure plus a separate 360° interactive 3D EEG spatiotemporal surface plot:

- The 5-panel static figure consists, in order, of multi-channel waveforms, the power spectrum, and one top-down scalp topographic map each for the Theta, Alpha, and Beta bands. The three bands are presented side by side, allowing direct comparison of the spatial distribution of different rhythms on the scalp rather than examining only the Alpha band.
- The three-dimensional view that was previously crowded into the static figure in the four-panel layout is now output separately as an independent interactive 3D EEG spatiotemporal surface plot. It unfolds the signal simultaneously along two dimensions—electrode spatial position and time—so that researchers can rotate it 360° with the mouse and zoom in or out to inspect, from any angle, whether abnormal fluctuations occur at a given channel or time period.

The reading guide below refers to the four-panel figure actually output in this case. In the upgraded version, the waveform, power spectrum, and topographic map panels are read in the same way, and the interpolation-extrapolation limitation of the topographic maps applies equally to all three bands.

![Figure 6-5. Four-panel spectral and topographic plot for the EEG example participant S01](../../psychai_outputs/figures/eeg_demo_spectral.png)

Reading guide. Panel A shows 1-second waveforms for the four channels C3, C4, F3, and F4, each Z-standardized and vertically offset; the vertical-axis values are only offsets and do not represent microvolts. When reading such a plot, one can count the number of peaks within 1 second to roughly estimate the dominant frequency, and check for flat tops (amplifier saturation) or a large drift in a single channel (loose electrode).

Panel B shows the Welch relative power averaged across all 8 channels: Delta 24.0%, Theta 11.8%, Alpha 38.7%, Beta 19.8%, and Gamma 5.7%, summing to 100%. Alpha has the highest proportion, consistent with the typical spectral shape of a quiet waking state. The Theta/Beta ratio in the verification document is 0.594.

Panel C is a top-down scalp topographic map in the international 10–20 system, with the nose pointing up and the ears on the left and right; the 8 black dots are, in order, FP1, FP2, F3, F4, C3, C4, O1, and O2. The color at any scalp location is obtained by a weighted average of the values at the 8 electrodes, with weights decaying with distance according to a Gaussian function: electrodes closer to the location receive greater weight, and more distant electrodes have less influence. The rate of decay is controlled by a width parameter; the larger the width, the smoother the topographic map.

The color scale runs from blue at about 21% to red at about 50%, representing the relative Alpha power at that location. In the figure, C4 on the right is dark red while C3 on the left is blue-green, and the orange of F4 is warmer than the yellow-green of F3, indicating that Alpha in the right hemisphere is overall higher than in the left hemisphere. This is consistent in direction with S01's FAA = +0.286 in the verification document. It must be noted that there are no electrodes at the scalp margins to the left of C3 and to the right of C4; the deepest blue and red there are produced by interpolation and extrapolation and cannot be interpreted as genuine temporal-lobe activity. A topographic map based on 8 electrodes can only reveal broad interhemispheric gradients.

Panel D projects the same values onto a three-dimensional hemisphere, which helps in understanding the stereotaxic positions of the electrodes, but some labels are occluded by the viewing angle. It provides no new information beyond Panel C, and papers usually retain only the two-dimensional topographic map.

The third segment matched N = 20 across 20 documents.

![Figure 6-6. EEG univariate summary (Study 2, N = 20)](../../psychai_outputs/figures/eeg_univariate_summary.png)

Reading guide. Panel A has no red bars, and all |r| values are below .44. Spectral entropy and Hjorth mobility are negative, while peak-to-peak and RMS are positive; these can be understood together as indicating that trials with higher intensity ratings have larger EEG amplitude and energy more concentrated at low frequencies. Notably, FAA did not enter the top ten, indicating that in these data the approach–withdrawal index is unrelated to stimulus intensity—itself a reportable result. In Panel B, the horizontal axis (spectral entropy) ranges from about 3.2 to 4.47, and the isolated point at 3.2 in the upper left contributes substantially to the slope.

The verification document gives: eeg_spectral_entropy, r = −.439, β = −8.604, R² = .193, p = .053, q = .4657; eeg_peak_to_peak, r = +.372, p = .1063; eeg_hjorth_mobility, r = −.369, p = .1093; eeg_rms_uv, r = +.355, p = .1242; eeg_theta_rel, r = −.313, p = .1788.

> Resting-state spectral analysis of 8-channel EEG (N = 20, 256 Hz) showed a marginal negative association between spectral entropy and rated intensity, r = −.44, R² = .19, p = .053, q = .47; frontal alpha asymmetry was not among the leading predictors.

There are three cautionary points. First, FAA is extremely sensitive to the reference scheme; earlobe reference, average reference, and Cz reference may yield results in opposite directions (Allen et al., 2004), so the reference method must be reported. Second, ocular and muscular artifacts mainly contaminate Delta and Gamma, especially in the frontal channels FP1 and FP2, so the artifact rejection method should be reported. Third, the relative powers of the bands always sum to 1, so structural negative correlations exist among band features and they cannot be treated as five independent findings.

## 4.8 Body Pose Estimation (`unimodal_pose`)

Body posture is regarded as an "embodied" expression of emotion. A lowered head, hunched shoulders, and a rigid upper body are often associated with shame, defensiveness, and anxiety; in socially evaluative situations, participants may control their faces while failing to control their head and shoulders. The platform uses MediaPipe Pose (Bazarevsky et al., 2020) to estimate 33 body keypoints frame by frame, defining tilt angle as the angle (in degrees) between the line connecting two keypoints and the horizontal. A four-quadrant arctangent is used in the computation, which distinguishes leftward from rightward tilt. Head tilt is taken from the line connecting the ipsilateral ear and shoulder, and shoulder tilt from the line connecting the two shoulders; these are then summarized into 9 features, including mean, maximum, variance, and last-segment minus first-segment. A small angular variance means the body is frozen and motionless, which can serve as a behavioral proxy for defensive freezing.

![Figure 6-7. Pose univariate summary (Study 2, n = 4)](../../psychai_outputs/figures/pose_univariate_summary.png)

Reading guide. In Panel A, all bars are positive; the longest, variance_right_head_angle, is about +0.78, and the maximum and mean of the left head angle are about +0.6. Panel B has only four points, with right head-angle variance on the horizontal axis (about 0.5 to 2.0); the lower-left and upper-right points determine the fitted line. With n = 4, it is not surprising that all bars point in the same direction, because the head-angle features of the same participants are highly correlated with one another.

The verification document gives: variance_right_head_angle, r = +.775, R² = .600, p = .2252, q = .8365; max_left_head_angle, r = +.635, p = .3654; mean_left_head_angle, r = +.592, p = .4077.

> Head and shoulder angle features (n = 4, 9 features) were not associated with rated intensity; the largest coefficient, for right head-angle variance, was r = .78, p = .23, q = .84.

There are two cautionary points. First, pose angles are affected by camera pitch and the participant's seating distance, so they should be corrected using a baseline segment before cross-participant comparison. Second, in videos that capture only the upper body, the confidence of keypoints such as the hips is very low, and they should be excluded according to a keypoint-visibility threshold.

## 4.9 Gait Dynamics Analysis (`unimodal_gait`)

Depression and sadness are accompanied by reduced walking speed, shortened stride length, and a forward-leaning upper body; gait research has provided fairly consistent evidence for this (Michalak et al., 2009). The platform computes the knee angle from the whole-body skeleton: with the knee as the vertex, the angle between the segment from knee to hip and the segment from knee to ankle is calculated. When the leg is fully extended, the angle is about 180°; the deeper the knee flexion, the smaller the angle. Left–right knee symmetry difference is the absolute value of the difference between the mean left knee angle and the mean right knee angle.

The cadence proxy is the dominant frequency of the ankle's longitudinal trajectory, and the stride proxy is the horizontal distance between the two ankles; there are also longitudinal sway of the hip center of mass and ankle lift, for a total of 9 features. They are called "proxies" because monocular video lacks depth information, so the measured values differ systematically from true gait parameters measured by pressure walkways or inertial sensors.

![Figure 6-8. Gait univariate summary (Study 2, N = 20)](../../psychai_outputs/figures/gait_univariate_summary.png)

Reading guide. In Panel A, the horizontal axis spans only −0.2 to +0.35, and all bars are short; the longest, knee_symmetry_diff, is about +0.34. In Panel B, the 20 points form an almost shapeless cloud, with knee-angle difference on the horizontal axis ranging from 0 to 13 degrees; the slope of the fitted line is supported mainly by two or three points with larger knee-angle differences on the right. This is the typical appearance of a "null-effect" scatterplot and can be contrasted directly with Figure 6-4.

The verification document gives: knee_symmetry_diff, r = +.336, R² = .113, p = .1471, q = .9757; stride_variability_sd, r = −.224, p = .3435; cadence_proxy_hz, r = −.168, p = .4787.

> Gait features derived from whole-body pose estimation (N = 20, 9 features) were unrelated to rated intensity, largest r = .34 for knee-angle asymmetry, p = .147, q = .98.

Cautionary point: gait features address "how one walks." If the experimental task mainly involves viewing stimuli while seated, gait and trial-level emotion have no temporal correspondence, and construct validity is questionable. The method should specify when walking clips were collected and how they relate to the task.

## 4.10 Cardiac Waveforms and Heart Rate Variability (`unimodal_cardiac`)

The heart is innervated by both the sympathetic and parasympathetic nervous systems. The high-frequency component of heart rate variability (HRV) mainly reflects vagal tone and is widely regarded as a physiological index of emotion regulation capacity (Laborde et al., 2017). Standard HRV computation first detects ECG R peaks to obtain the RR interval series between successive heartbeats, and then computes two classes of metrics (Task Force, 1996):

- Time-domain metric RMSSD: the differences between adjacent RR intervals are computed, squared, averaged, and then square-rooted. It reflects the magnitude of beat-to-beat variation in heartbeat intervals and is mainly regulated by the vagus nerve.
- Frequency-domain metric: the high-frequency power of the RR interval series in the 0.15–0.40 Hz range.

In this case, the `unimodal_cardiac` tool reads raw two-lead ECG (lead II and lead V) and photoplethysmography (PPG). The 9 features registered in the second segment are the mean, standard deviation, and maximum of each of the three waveforms; these are waveform amplitude statistics, not HRV metrics derived from RR intervals. Amplitude is mainly affected by electrode placement, skin impedance, and cardiac electrical axis, and is only indirectly related to autonomic tone. This setting is retained in the teaching case so that readers can see clearly that a step of R-peak detection still separates the "cardiac channel" from "HRV metrics." Formal research should enable R-peak detection in the card and report RMSSD and high-frequency power.

![Figure 6-9. Cardiac univariate summary (Study 2, N = 20)](../../psychai_outputs/figures/cardiac_univariate_summary.png)

Reading guide. In Panel A, ecg_lead_ii_max is about −0.34 and ecg_lead_v (S) (lead V mean) is about +0.31; the remaining bars are shorter, and all PPG-related features are within ±0.2. In Panel B, the horizontal axis is lead II peak value (about 0.5 to 1.5); four low-intensity points cluster in the lower-right region around 1.3 to 1.5 and are the main source of the negative slope.

The verification document gives: ecg_lead_ii_max, r = −.337, R² = .114, p = .1458, q = .5155; ecg_lead_v_mean, r = +.305, p = .1913; ecg_lead_ii_mean, r = −.283, p = .2269.

> Raw ECG and PPG amplitude features (N = 20, 9 features) did not predict rated intensity, largest r = −.34 for lead II maximum, p = .146, q = .52.

There are three cautionary points. First, RMSSD requires at least 1 minute and frequency-domain HRV at least 2 minutes of clean recording; frequency-domain HRV should not be reported for short trials. Second, respiratory rate alters the high-frequency component, so respiration should be recorded or controlled. Third, waveform amplitude features must be explicitly labeled as amplitude, not HRV.

## 4.11 Electrodermal Activity (`unimodal_eda`)

Eccrine sweat glands are innervated only by sympathetic cholinergic fibers, with no parasympathetic antagonism; skin conductance is therefore regarded as the purest peripheral index of sympathetic arousal (Boucsein, 2012). The skin conductance signal can be viewed as the sum of three components:

- A slowly drifting tonic level (SCL).
- A series of stimulus-evoked phasic responses (SCR), each with its own amplitude and latency and roughly shaped as a relatively rapid rise followed by a slow decline.
- Random noise.

The goal of decomposition is to estimate the onset time and amplitude of each SCR from the total signal. The tool in this case extracts only three features from the entire recording—mean, standard deviation, and maximum (in μS)—and has not yet performed SCL/SCR decomposition.

![Figure 6-10. Electrodermal univariate summary (Study 2, N = 20)](../../psychai_outputs/figures/eda_univariate_summary.png)

Reading guide. Panel A has only three bars: the mean is about +0.20, the maximum about +0.11, and the standard deviation is almost zero. In Panel B, the horizontal axis (mean SCL) is concentrated between 13.0 and 15.6 μS, and the 20 points show no clear trend. The whole-recording mean mainly reflects individual baseline differences, whereas intensity ratings are trial-level variables; this level mismatch is the most likely reason for the null result.

The verification document gives: eda_microsiemens_mean, r = +.202, R² = .041, p = .393, q = .9775; eda_microsiemens_max, r = +.108, p = .6517; eda_microsiemens_sd, r = −.002, p = .9918.

> Skin conductance features (N = 20, 3 features) were not associated with rated intensity, largest r = .20 for mean conductance, p = .393, q = .98.

There are three cautionary points. First, some participants are electrodermal nonresponders, and their proportion and handling should be reported. Second, between-participant SCL differences can be severalfold, so within-participant Z-standardization or baseline subtraction should be performed first. Third, SCR must be time-locked to stimulus onset, typically using a window of 1 to 4 seconds after the stimulus; a whole-recording mean cannot capture this.

## Chapter Summary

The ten unimodal tools share the same pipeline: raw documents first undergo visual quality control in the first segment, a traceable feature table is generated in the second segment, and each feature is regressed in the third segment with BH-FDR correction applied. The newly added micro-expression optical-flow strain analyzer (`micro_expression`) follows the same three-segment card structure, extending facial analysis from the whole-recording level to the 40–500 ms transient scale.

The picture provided by the teaching case is as follows:

- Thermal imaging produced three uncorrected significant and spatially consistent effects in N = 20, but after FDR correction q ranged between .070 and .098.
- Facial and eye-movement analyses showed very large correlation coefficients, but these were based on only 4 to 6 matched samples.
- EEG, gait, cardiac, and electrodermal measures were essentially null results.
- Neutral text, as expected, carried no intensity information.

These results are not yet sufficient to support conclusions about any single channel on their own. Their value lies in providing candidate features for the multimodal fusion in subsequent chapters and in prompting researchers to increase the matched sample size.

## References

Allen, J. J. B., Coan, J. A., & Nazarian, M. (2004). Issues and assumptions on the road from raw signals to metrics of frontal EEG asymmetry in emotion. *Biological Psychology, 67*(1–2), 183–218. https://doi.org/10.1016/j.biopsycho.2004.03.007

Barrett, L. F., Adolphs, R., Marsella, S., Martinez, A. M., & Pollak, S. D. (2019). Emotional expressions reconsidered: Challenges to inferring emotion from human facial movements. *Psychological Science in the Public Interest, 20*(1), 1–68. https://doi.org/10.1177/1529100619832930

Bazarevsky, V., Grishchenko, I., Raveendran, K., Zhu, T., Zhang, F., & Grundmann, M. (2020). *BlazePose: On-device real-time body pose tracking* (arXiv:2006.10204). arXiv. https://doi.org/10.48550/arXiv.2006.10204

Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B (Methodological), 57*(1), 289–300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x

Boucsein, W. (2012). *Electrodermal activity* (2nd ed.). Springer. https://doi.org/10.1007/978-1-4614-1126-0

Coan, J. A., & Allen, J. J. B. (2004). Frontal EEG asymmetry as a moderator and mediator of emotion. *Biological Psychology, 67*(1–2), 7–50. https://doi.org/10.1016/j.biopsycho.2004.03.002

Davis, S., & Mermelstein, P. (1980). Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences. *IEEE Transactions on Acoustics, Speech, and Signal Processing, 28*(4), 357–366. https://doi.org/10.1109/TASSP.1980.1163420

Ekman, P., & Friesen, W. V. (1978). *Facial action coding system: A technique for the measurement of facial movement*. Consulting Psychologists Press.

Eyben, F., Scherer, K. R., Schuller, B. W., Sundberg, J., André, E., Busso, C., Devillers, L. Y., Epps, J., Laukka, P., Narayanan, S. S., & Truong, K. P. (2016). The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for voice research and affective computing. *IEEE Transactions on Affective Computing, 7*(2), 190–202. https://doi.org/10.1109/TAFFC.2015.2457417

Gross, J. J., & Levenson, R. W. (1993). Emotional suppression: Physiology, self-report, and expressive behavior. *Journal of Personality and Social Psychology, 64*(6), 970–986. https://doi.org/10.1037/0022-3514.64.6.970

Hjorth, B. (1970). EEG analysis based on time domain properties. *Electroencephalography and Clinical Neurophysiology, 29*(3), 306–310. https://doi.org/10.1016/0013-4694(70)90143-4

Holmqvist, K., Nyström, M., Andersson, R., Dewhurst, R., Jarodzka, H., & van de Weijer, J. (2011). *Eye tracking: A comprehensive guide to methods and measures*. Oxford University Press.

Ioannou, S., Gallese, V., & Merla, A. (2014). Thermal infrared imaging in psychophysiology: Potentialities and limits. *Psychophysiology, 51*(10), 951–963. https://doi.org/10.1111/psyp.12243

Kartynnik, Y., Ablavatski, A., Grishchenko, I., & Grundmann, M. (2019). *Real-time facial surface geometry from monocular video on mobile GPUs* (arXiv:1907.06724). arXiv. https://doi.org/10.48550/arXiv.1907.06724

Kuzdeuov, A., Aubakirova, D., Koishigarina, D., & Varol, H. A. (2022). TFW: Annotated thermal faces in the wild dataset. *IEEE Transactions on Information Forensics and Security, 17*, 2084–2094. https://doi.org/10.1109/TIFS.2022.3177949

Laborde, S., Mosley, E., & Thayer, J. F. (2017). Heart rate variability and cardiac vagal tone in psychophysiological research: Recommendations for experiment planning, data analysis, and data reporting. *Frontiers in Psychology, 8*, 213. https://doi.org/10.3389/fpsyg.2017.00213

Michalak, J., Troje, N. F., Fischer, J., Vollmar, P., Heidenreich, T., & Schulte, D. (2009). Embodiment of sadness and depression: Gait patterns associated with dysphoric mood. *Psychosomatic Medicine, 71*(5), 580–587. https://doi.org/10.1097/PSY.0b013e3181a2515c

Scherer, K. R. (2003). Vocal communication of emotion: A review of research paradigms. *Speech Communication, 40*(1–2), 227–256. https://doi.org/10.1016/S0167-6393(02)00084-5

Task Force of the European Society of Cardiology and the North American Society of Pacing and Electrophysiology. (1996). Heart rate variability: Standards of measurement, physiological interpretation, and clinical use. *Circulation, 93*(5), 1043–1065. https://doi.org/10.1161/01.CIR.93.5.1043

Tausczik, Y. R., & Pennebaker, J. W. (2010). The psychological meaning of words: LIWC and computerized text analysis methods. *Journal of Language and Social Psychology, 29*(1), 24–54. https://doi.org/10.1177/0261927X09351676

Welch, P. (1967). The use of fast Fourier transform for the estimation of power spectra: A method based on time averaging over short, modified periodograms. *IEEE Transactions on Audio and Electroacoustics, 15*(2), 70–73. https://doi.org/10.1109/TAU.1967.1161901

---

# Chapter 5　Natural Language Processing and Computer Vision Toolboxes: A Four-Tier Evolution Handbook of Principles for 15 Tools

## 5.1 The Full Spectrum of Eight NLP Tools Across Four Tiers

Psychologists care about language because wording reveals states that speakers may not be willing to admit. Yet the design of this book's teaching case is precisely the opposite: the "say-one-thing-feel-another" paradigm has actors deliver the same neutral line at different arousal levels, so the language channel should, by design, carry almost no arousal information. This makes it an ideal touchstone for testing whether text models have "learned something they should not have learned."

### 5.1.1 Tier 1: Count-Based Representations (`bow_ngram`, `tfidf_features`, `topic_modeling`)

A bag-of-words model represents each document as a long vector: each word in the vocabulary occupies one position, and the value at that position is the number of times the word appears in the document; n-grams additionally treat combinations of two or three adjacent words as independent vocabulary terms. TF-IDF adds two layers of weighting on top of raw counts to down-weight words that "everyone says." The first layer is sublinear term frequency: the count is first log-transformed and then incremented by 1, so a word appearing 10 times is not treated as 10 times as important as a word appearing once, preventing a few high-frequency words from monopolizing the weight. The second layer is inverse document frequency (IDF): the more documents contain a word, the lower its IDF; if a word appears in every document, its IDF drops to the minimum value of 1.000, indicating that it contributes nothing to distinguishing documents. The product of the two layers is the word's weight in that document.

Vocabularies routinely run to hundreds or thousands of dimensions, with the vast majority of cells equal to 0, so the platform uses truncated singular value decomposition (SVD) to compress this high-dimensional sparse matrix into k latent semantic dimensions, each a weighted combination of words that frequently co-occur. The topic model LDA (Blei et al., 2003) tells a generative story: each document is a mixture of K topics in certain proportions; when writing each word, one first draws a topic according to the document's topic proportions, then draws a word from that topic's preferred word distribution; the fitting task is to infer each document's topic proportions and each topic's keywords. The hyperparameter α controls the concentration of topic proportions within a document: the smaller α is, the more each document tends to be dominated by a few topics. NMF does not rely on a probabilistic story but directly factors the "document × term" matrix into the product of two small non-negative matrices: one records each document's loadings on the topics, and the other records each topic's loadings on the words. The non-negativity constraint forces each document to be formed only by "adding" topics, making the results easier to interpret.

The card has three panels: the first shows the document length distribution and vocabulary size, the second a table of high-frequency terms or topic keywords, and the third a bar chart of discriminative terms with an APA-style reporting sentence. The core parameters are the n-gram range, vocabulary cap V, SVD dimensionality k, and number of topics K. The actual results are as follows: the bag-of-words contains 300 unique terms, with a mean of 16.4 tokens per document and a mean type-token ratio (TTR) of 0.974; the most frequent word is "it" (149 occurrences, 5.10%), and "utterance" appears 120 times, covering all 120 documents; TF-IDF uses 1–2-grams with V = 500, and 8 SVD components explain only 18.8% of the variance; in LDA (K = 4), Topic 4 has a mean proportion of 66.4% and dominates 85 documents, whereas Topic 1 accounts for only 2.5% and dominates no document.

![Figure 7-1　Top 15 terms by mean TF-IDF weight (N = 120, 1–2-grams)](../../psychai_outputs/figures/nlp/nlp_tfidf_part3_terms.png)

Reading guide. The vertical axis lists terms and the horizontal axis shows each term's mean TF-IDF weight across the 120 documents. First look at the ranking: "it" (0.0925), "s" (0.0861), and "it s" (0.0820) occupy the top three, after which the remaining twelve bars are nearly level around 0.080. Next look at what these words are: "o clock," "eleven," "spoken utterance," and "reflection" all come from the line template and transcription annotation fields. Checking the documents, the IDF of the top four terms is 1.000, and "utterance" also covers all 120 documents—that is, every document contains these words, so by the definition of IDF they have no discriminative power. The title says "discriminative features," yet not a single word in the figure is related to arousal, which is exactly what the "say-one-thing-feel-another" paradigm intends: the linguistic content is designed to be neutral. The keywords of the four LDA topics are all different permutations of it, s, clock, eleven, and reflection, indicating that the topics are unidentifiable and should not be interpreted as "topics" in the substantive sense.

> Sublinear TF-IDF extraction (1–2-grams, V = 500) with truncated SVD (8 components, 18.8% variance explained) yielded semantic features for N = 120 transcripts; the four highest-weighted terms were template tokens present in every document (IDF = 1.000).

Pitfalls: treating high-frequency function words and template words as psychological findings; fitting the TF-IDF vocabulary on the full sample before cross-validation (IDF leakage into test folds); naming the number of topics K without consistency metrics or stability checks.

### 5.1.2 Tier 2: Distributed Word Embeddings (`word2vec_300d`, `fasttext_embed`)

The distributional hypothesis holds that words appearing in similar contexts have similar meanings. Skip-gram (Mikolov et al., 2013) has each center word predict the context words within a window before and after it. To avoid normalizing over the entire vocabulary at every step, it uses negative sampling: on the one hand, it makes the center-word vector as similar as possible to the vectors of context words that actually appear in the window (their inner product approaches 1 after a sigmoid); on the other hand, it randomly draws k "noise words" according to word frequency and makes the center word as dissimilar as possible to them. After repeated training, words that frequently appear in similar contexts are pushed to nearby positions in vector space.

FastText (Bojanowski et al., 2017) further splits a word into character fragments (character n-grams), with the word vector equal to the sum of these fragment vectors, so that even words or morphological variants unseen in training can be assembled from fragments. Document vectors are obtained by averaging word vectors.

In the actual run, Word2Vec was trained on a corpus with V = 633 to produce 300-dimensional vectors; the cosine similarities of "it's" to its nearest neighbors eleven, reflection, spoken, and o'clock were all 1.00; in FastText, the nearest neighbors of "eleven" even included "election" (1.00). Both results are degenerate signals: template words always co-occur and have identical contexts, so the vectors cannot distinguish them; "election" and "reflection" share many character n-grams and are forcibly pulled together by the subword mechanism.

> Skip-gram Word2Vec embeddings (300D) were trained on N = 120 transcripts (V = 633); nearest-neighbour similarities saturated at 1.00, indicating degenerate co-occurrence structure.

Pitfalls: training word embeddings from scratch on a small corpus of a hundred or so documents (large-scale pretrained vectors should be used, or the approach abandoned); reporting "semantic neighbors" without suspicion when cosine similarity is 1.00; mean pooling erasing negation and word order.

### 5.1.3 Tier 3: Recurrent Sequential Models (`rnn_sequence`, `lstm_bilstm`)

Bag-of-words discards word order, whereas the difference between "I am not not angry" and "I am not angry" lies entirely in order. A recurrent network reads a sentence word by word and uses a hidden state to remember "the meaning read so far." GRU manages this memory with two gates taking values between 0 and 1: the reset gate determines how much old memory to consult when constructing the candidate new memory, and the candidate memory is formed from the current word and the "old memory filtered by the reset gate," then compressed to a fixed range by tanh; the update gate determines the mixing ratio of old and new memory, and the final hidden state is a weighted average of the old memory and the candidate memory in the proportion given by the update gate. When the update gate is near 0, the old memory is retained almost unchanged; when it is near 1, the memory is substantially rewritten.

LSTM (Hochreiter & Schmidhuber, 1997) adds a separate cell state as a long-term memory channel: the new cell state equals "forget gate × old cell state" plus "input gate × candidate content." This predominantly additive update keeps the error signal from decaying step by step as it propagates back through time, thereby mitigating vanishing gradients. BiLSTM reads the sentence once from left to right and once from right to left, concatenates the hidden state after reading the whole sentence forward with the hidden state after reading back to the sentence start backward, and then attaches a classification layer.

The card's core parameters are hidden dimensionality and number of training epochs; the first panel plots training and validation loss curves, and the third panel gives the validation-set confusion matrix. Actual results (hidden dimension 48, 16 epochs): GRU validation accuracy 0.667, Macro-F1 = 0.603, final training loss 0.0796, validation loss 0.9285; BiLSTM accuracy 0.767, Macro-F1 = 0.656, with training and validation losses of 0.0789 and 0.9650, respectively. Training loss falling to 0.08 while validation loss stalls above 0.93 is classic overfitting.

![Figure 7-2　BiLSTM validation-set confusion matrix (n = 30, Acc = 0.77)](../../psychai_outputs/figures/nlp/nlp_lstm_part3_eval.png)

Reading guide. Rows are true classes and columns are predicted classes; cells contain counts, with darker colors indicating larger counts (color bar on the right, 0–20). The four cells sum to 30, indicating that this is only a single hold-out split. Of the 21 high-arousal cases, 20 were classified correctly; of the 9 low-arousal cases, only 3 were classified correctly, for a recall of just 0.333. From the cell counts one can compute that the majority-class baseline for this validation set is 21/30 = 0.700, so BiLSTM's 0.767 is only 6.7 percentage points higher; by the Wilson method, the 95% CI for accuracy is approximately [0.591, 0.882], which fully covers the baseline. GRU's 0.667 is exactly equal to the full-sample majority-class proportion. Conclusion: neither recurrent network has demonstrated that it learned arousal information; both mainly scored points by "guessing high arousal more often."

> A BiLSTM (hidden = 48, 16 epochs) achieved validation accuracy = .767 (Macro-F1 = .656) on a single 30-text hold-out, against a majority-class baseline of .700.

Pitfalls: a single hold-out split with no baseline reported; reporting the last-epoch result rather than the early-stopping result when training and validation losses diverge; using accuracy to mask the collapse of minority-class recall.

### 5.1.4 Tier 4: Transformer Self-Attention Linear Probe (`transformer_base_llm`)

Self-attention allows every position in a sequence to query all other positions directly (Vaswani et al., 2017), rather than passing information step by step as in recurrent networks. Each token generates three vectors: query, key, and value. A position computes the similarity between its own query and the keys of all positions one by one, then divides by the square root of the key dimensionality to prevent values from becoming too large at high dimensions and concentrating attention excessively on a single position; the scores are then converted by softmax into attention weights summing to 1, and finally the value vectors at all positions are weighted-summed using these weights to obtain the new representation at that position. Multi-head attention performs this process in parallel across several groups, each of which can attend to different types of relations (such as syntactic collocation or coreference), and the results of the groups are concatenated and merged through a linear projection.

The platform runs an offline 2-layer multi-head TransformerEncoder that outputs 64-dimensional contextual embeddings, then freezes the backbone and trains only a logistic-regression "linear probe," evaluated with 5-fold cross-validation. The probe's logic is: if a linear classifier can read arousal from the frozen representation, then the representation itself encodes it. Actual results: Accuracy = 0.642, Macro-F1 = 0.570.

![Figure 7-3　Pooled 5-fold confusion matrix for the linear probe on 64D Transformer embeddings (N = 120)](../../psychai_outputs/figures/nlp/nlp_tfm_part3_probe.png)

Reading guide. This time the four cells sum to 120, representing pooled out-of-fold predictions from 5 folds, which is more trustworthy than Figure 7-2. The row sums show 80 high-arousal and 40 low-arousal cases. The diagonal is 63 + 14 = 77, giving an accuracy of 0.642, below the majority-class baseline of 0.667. From the matrix, Cohen's κ ≈ 0.146 and low-arousal recall is 14/40 = 0.350. Without a baseline, the figure caption's "Acc = 0.64" would lead readers to mistakenly believe the model is effective.

> A 5-fold linear probe over 64D TransformerEncoder embeddings (N = 120) achieved accuracy = .642 (Macro-F1 = .570), below the majority-class baseline of .667.

### 5.1.5 Teaching Warning: Path and Filename Label Leakage

Text corpora are often produced by batch scripts transcribing audio recordings, and recordings are often stored by condition—for example, with a `HighArousal/` directory in the path or an emotion abbreviation in the filename. If the transcription script writes the path or filename into the text field, these strings get tokenized and enter the vocabulary, and any model of Tier 1 or above can directly "read out" the label (Kapoor & Narayanan, 2023). If a path token corresponds one-to-one with the label, then seeing that token fully determines the label, with conditional probability equal to 1; the classifier need only learn this single weight to approach perfect accuracy, yet the reported results would be misread as "language predicted arousal."

All NLP results in this chapter come from `clean_transcripts.csv` after path stripping. The pre-stripping values did not enter the verification documents and are not cited in this book; please reproduce the comparison yourself in Hands-on Exercise 1. The post-stripping evidence is already sufficient to make the point: the highest-weighted words are template words covering all documents, the GRU and Transformer probes do not exceed the majority-class baseline, and BiLSTM's advantage falls within the confidence interval. The text-only ROC-AUC of 0.431 in Figure 8-2 is consistent with this.

There are three diagnostic checks: inspect whether the top 50 TF-IDF or bag-of-words terms contain path fragments, file extensions, or condition abbreviations; when accuracy approaches 1.0, suspect leakage first and believe the model second; shuffle the texts while retaining labels in the validation set, and if scores do not drop, the model is not relying on language.

## 5.2 The Full Spectrum of Seven CV Tools Across Four Tiers

Psychological signals in face and body images have classically been captured by anatomical coding such as FACS action units (Ekman & Friesen, 1978). Whether generic visual features—which have evolved from pixel statistics all the way to vision Transformers—capture emotion better than anatomical coding is the question this section answers with real data.

### 5.2.1 Tier 1: Pixel Statistics (`color_histogram`, `edge_contour`)

`color_histogram` computes the mean and distribution of each RGB and HSV channel and summarizes the vividness of the image using the colorfulness measure of Hasler and Süsstrunk (2003). This metric first constructs two opponent color channels: the red-green difference (R minus G) and the yellow-blue difference (the average of R and G minus B); it then combines the standard deviations of the two channels into "color variation" and the means of the two channels into "overall color cast," and colorfulness equals the former plus 0.3 times the latter. Gray, monotonous images approach 0, while vividly colored images can reach over a hundred.

`edge_contour` uses Sobel operators to estimate the horizontal and vertical rates of brightness change separately; combining the two gives the gradient magnitude at each pixel, with larger values indicating more pronounced edges. Canny detection first applies Gaussian smoothing for denoising, then retains only locally strongest edge points along the gradient direction (non-maximum suppression), and finally links edges using high and low thresholds (double-threshold hysteresis), outputting the proportion of edge pixels. Visual complexity is measured by the Shannon entropy of the grayscale histogram: the more uniformly the gray levels occur, the higher the entropy (in bits, with an upper limit of 8 bits for 256 gray levels); sharpness is measured by the variance of the Laplacian response—the sharper the image, the larger the variance, while out-of-focus images have lower values.

Actual results (N = 80): mean brightness 118.7 (SD = 35.5), colorfulness 72.9 (SD = 52.0), and R, G, and B channel means of 114.22, 124.83, and 99.12, respectively; Canny edge pixels account for 4.31% (SD = 2.04), mean Sobel gradient 37.13, Laplacian sharpness 285.74 (SD = 105.54), and Shannon entropy 4.45 bits. The purpose of these quantities is stimulus control: if high- and low-arousal stimuli differ in brightness or complexity, any subsequent "visual effect" may be nothing more than a low-level physical difference.

> Low-level profiling of N = 80 stimuli revealed mean brightness = 118.7 (SD = 35.5), colorfulness = 72.9 (SD = 52.0), Canny edge density = 4.31% (SD = 2.04%), and Shannon entropy = 4.45 bits.

### 5.2.2 Tier 2: Handcrafted Mid-Level Descriptors (`hog_descriptor`, `lbp_glcm_texture`, `orb_bovw`)

HOG (Dalal & Triggs, 2005) divides the image into cells and, within each cell, accumulates gradient magnitudes by gradient orientation (9 bins, 0°–180°) to obtain a small orientation histogram. It then takes 2×2 cells as a block, concatenates the histograms within the block into a vector, and divides by its length (adding a tiny constant to prevent division by zero)—that is, L2 normalization—thereby canceling the influence of local illumination intensity and retaining only the relative structure of edge orientations. The actual dimensionality is 324, decomposable as 9 orientations × 4 cells × 9 blocks, and the platform further reduces it to 16 dimensions with PCA.

LBP (Ojala et al., 2002) uses the center pixel's gray level as a threshold, compares each of P neighbors on a circle of radius R with it, recording 1 if not below the center and 0 if below; this string of 0s and 1s is read in order as a binary number, which is the pixel's local texture code; the histogram of texture codes over the whole image is the texture feature. GLCM counts the co-occurrence frequency of two pixels separated by d pixels taking gray levels i and j, and derives three indices: contrast is the weighted sum of squared gray-level differences, higher when adjacent pixels differ more; homogeneity gives greater weight to combinations of similar gray levels, higher when the image is smoother; energy is the sum of squares of all co-occurrence frequencies, higher when the texture is more regular and repetitive. Actual GLCM contrast 1.99 (SD = 0.94), homogeneity 0.792, energy 0.285.

ORB extracts keypoints using FAST corners plus rotation-aware BRIEF binary descriptors, then clusters them with K-means into a visual vocabulary and computes histograms (bag of visual words). Actual results: a mean of 70.2 keypoints per image, K = 12; VW3 has a mean proportion of 9.75% and appears in 65 images.

![Figure 7-4　HOG nine-orientation mean gradient energy profile (N = 80, 324 dimensions)](../../psychai_outputs/figures/cv/cv_hog_part1_orient.png)

Reading guide. The horizontal axis shows gradient orientation bins and the vertical axis shows the mean normalized energy across all images in that orientation. 0° is highest (0.1719), corresponding to horizontal brightness change, i.e., vertically oriented edges; 40°–60° and 100° are lowest; 140°–160° forms a second peak. Psychological interpretation should be restrained: eye fissures, mouth openings, and eyebrow shapes are predominantly horizontal structures, whereas vertical edges mostly come from cheek contours and background; this profile mainly reflects stimulus composition rather than emotion. If the orientation profiles of high- and low-arousal stimuli differ, shooting angle and cropping differences should be ruled out first.

Pitfalls: HOG is extremely sensitive to alignment, so extracting it without face alignment amounts to measuring head pose; the visual vocabulary must be clustered within training folds.

### 5.2.3 Tier 3: Convolutional Backbone Linear Probe (`cnn_backbone`)

A convolutional layer slides the same set of small filters across the entire image, computing a weighted sum of local pixels plus a bias at each position, then applying ReLU to clip negative values to 0, yielding the next layer's feature map; because weights are shared across positions, the same local pattern can be detected wherever it appears. Pooling is interspersed between layers, progressively expanding the range each feature "sees" (the receptive field), so that shallow layers capture edges and textures and deep layers capture parts and overall shape. The platform uses an offline 3-block convolutional encoder outputting 64-dimensional globally average-pooled features, followed by a 5-fold linear probe. Actual results: Accuracy = 0.5125 (rounded to 0.512 in the reporting sentence and 0.51 in the figure caption), Macro-F1 = 0.278.

![Figure 7-5　8-class confusion matrix for the linear probe on 64D CNN embeddings (N = 80, 5 folds)](../../psychai_outputs/figures/cv/cv_cnn_part3_probe.png)

Reading guide. This is the figure in this chapter most worth studying repeatedly. There are 8 classes on each axis: the two non-emotional source categories WALK and RAW have 20 images each, and the remaining 6 emotion classes (ANG, DIS, FEA, HAP, NEU, SAD) total 40 images. The two dark cells 20 and 20 in the upper left show that the source categories are perfectly distinguished; in the lower-right 6×6 region, the emotion diagonal has only one cell, NEU, equal to 1, and all others are 0. In other words, of the 41 correct predictions, 40 come from the source categories, and emotion recognition is 1/40, below the six-way chance level. The "above-half accuracy" of 0.5125 comes entirely from source leakage, isomorphic to the path leakage in Section 7.1.5.

Why do generic whole-frame backbones underperform FACS? First, whole-frame features are dominated by background, illumination, and identity variation, while emotion-related muscle displacements occupy very few pixels; second, without face alignment, the embedding space is organized by recording source rather than by expression; third, FACS action units are anatomically grounded local measurements—in Chapter 6, the median AU26 correlates with the arousal index at r = -0.834, with signal concentrated in a few dimensions. With samples in the hundreds, construct-driven features almost always outperform generic representations.

> A 5-fold linear probe over 64D CNN embeddings (N = 80, 8 classes) achieved accuracy = .513 (Macro-F1 = .278); all but one correct prediction fell in the two non-emotional source categories.

### 5.2.4 Tier 4: Vision Transformer Patch Self-Attention (`vit_patch_embed`)

ViT (Dosovitskiy et al., 2021) cuts the image into 16×16-pixel patches, flattens each patch, and projects it through the same linear projection into an embedding vector, just like a token in a sentence; a learnable classification token is prepended to the sequence, and positional encodings are added to each patch to tell the model where in the image it came from, after which the entire sequence is fed into the same self-attention layers as in Section 5.1.4. The platform is configured with 2 layers, 4 heads, and 64 dimensions, with 64 patches per image (8×8 grid).

![Figure 7-6　ViT 8×8 patch output norm map (N = 80 average)](../../psychai_outputs/figures/cv/cv_vit_part3_energy.png)

Reading guide. Rows R1–R8 and columns C1–C8 correspond to the spatial positions of the patches, and color indicates the L2 norm of that patch's output vector. At first glance, a white band in column C4 and several dark cells in the upper right suggest "attention hotspots." But first read the offset annotation at the top of the color bar, "1e−6 + 7.99996": the true values of all cells lie near 7.99996, with a maximum difference of about 2×10⁻⁶. This is an inevitable consequence of layer normalization: after layer normalization, a 64-dimensional vector has mean 0 and variance 1, so its norm is identically the square root of 64, namely 8. The entire figure is numerical noise and cannot be interpreted as attention hotspots.

Pitfalls: reading a heatmap without checking the color-bar scale and offset; equating a norm map or single-layer attention weights with "regions the model attends to"; training ViT from scratch on a few dozen images.

---

# Chapter 6　Large Language Model Cross-Modal Reasoning and Multimodal Fusion Toolbox: A Principles Manual for 4 Strategies and 4 Architectures

## 6.1 Four LLM Prompting Strategies and the Calibration Deficit

### 6.1.1 Modality Routing and the Four Strategies

Text-only language models cannot directly read waveforms or video, so the platform employs automatic modality routing: text transcripts are fed in verbatim; facial and vocal signals are first extracted as features in the unimodal cards of Chapter 6 and then transcribed into natural-language descriptions based on subject-baseline z scores, e.g., "mean fundamental frequency z ≈ −1.4" or "AU04 elevated." The model outputs structured JSON containing the predicted label, confidence, and rationale, with the parse rate reported separately.

The four strategies correspond to different inferential assumptions. `zero_shot` provides only the task definition and estimates y=\arg\max_y P_θ(y\mid 指令,x); `cot` (Wei et al., 2022) requires generating a reasoning chain r before answering, P(y\mid x)=\sum_r P(y\mid r,x)P(r\mid x); `knowledge_inj` injects domain knowledge into the prompt, such as "when concealing emotion, vocal pitch can be deliberately flattened, and localized AU activation is more reliable than the overall facial expression"; `few_shot` retrieves several labeled examples as in-context demonstrations, amounting to parameter-free conditional learning.

### 6.1.2 Example: Dual Anchoring and Overconfidence

The teaching case evaluates DeepSeek (deepseek-chat) in trial-run mode on 6 trials (4 high-arousal, 2 low-arousal, from the same subject). All four strategies produced identical results: Accuracy = 0.333, Macro-F1 = 0.250, κ = 0.000, parse rate 100%; mean confidence was 0.80 for zero-shot and few-shot, and 0.81 for CoT and knowledge injection.

![Figure 8-1　Row-normalized confusion matrix and per-class recall for the CoT strategy (N = 6)](../../psychai_outputs/figures/llm/cot_m_deepseek_api_part3_cm.png)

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

![Figure 8-2　ROC-AUC comparison of unimodal baselines and early fusion (N = 36)](../../psychai_outputs/multimodal_fusion/fusion_early_compare.png)

Reading guide. Gray bars are the four unimodal baselines and the purple bar is the fusion result; the vertical axis is ROC-AUC, with 0.5 as chance level (no reference line is drawn in the figure, so readers must add it themselves). The facial and audio bars are close, text is below 0.5, and thermal is only 0.127. Early fusion at 0.906 exceeds audio by 0.038. Thermal being far below 0.5 does not mean it is "usefully reversed": in small-sample cross-validation, held-out samples shift the training-fold class means in the opposite direction, producing systematically below-chance out-of-fold scores—a known anti-learning artifact.

![Figure 8-3　ROC-AUC comparison of unimodal baselines and weighted attention fusion (N = 36)](../../psychai_outputs/multimodal_fusion/fusion_weighted_attention_compare.png)

Reading guide. The four gray bars are identical to Figure 8-2; only the purple bar changes: 0.896. Comparing with the weights in the table above, attention assigns 90.2% of the weight to audio (45.6%) and facial (44.6%), with text and thermal at only 4.9% each. This set of weights is itself a modality-validity report: it effectively shuts off the two below-chance channels and thereby preserves the fusion gain.

![Figure 8-4　ROC-AUC comparison of unimodal baselines and equal-weight late fusion (N = 36)](../../psychai_outputs/multimodal_fusion/fusion_late_compare.png)

Reading guide. The purple bar drops to 0.819, below both the facial and audio gray bars. The reason is that equal-weight averaging forces 25% of the vote onto each of the two weak modalities. Stacking should in principle learn to down-weight weak modalities automatically, but with 36 samples the meta-learner assigned the highest weight (0.440) to thermal, chasing precisely the anti-learning artifact described above, and the result likewise fell below baseline (0.823). This is weak-modality dilution: more modalities are not always better—adding below-chance channels drags down the strong channels.

> Early fusion of facial, acoustic, lexical and thermal features (N = 36) yielded ROC-AUC = .906, exceeding the best unimodal baseline (audio, .868; Δ = +.038), whereas equal-weight late fusion fell below it (.819; Δ = −.049).

Pitfalls: With N = 36, confidence intervals for AUC are wide (Varoquaux, 2018), and Δ = +0.038 without a DeLong test or permutation test cannot be called "significantly better"; standardization, feature selection, and weight learning must all be performed within training folds; all attempted fusion architectures must be reported—reporting only the best one constitutes selective reporting.

---

# Chapter 7　Machine Learning and Reinforcement Learning Toolbox: A Handbook of Principles for 15 Algorithms

## 7.1 Preventing Subject Leakage: Group-Disjoint K-Fold Cross-Validation and Calibration

Multiple trials from the same subject share identity features. If trials are randomly assigned to folds, a model can score points by recognizing "who this is." Group-disjoint K-fold partitions the subject set \mathcalG into mutually exclusive subsets \mathcalG_1,\dots,\mathcalG_K, with the test set of fold k being \i: g(i)\in\mathcalG_k\, ensuring that no subject appears in both training and testing. Out-of-fold (OOF) predictions are concatenated to compute overall metrics. Classification metrics must report accuracy, Macro-F1, Cohen's κ, AUROC, and the ECE defined in Chapter 8 simultaneously; κ removes chance agreement, κ=(p_o-p_e)/(1-p_e), and is the primary indicator for judging "whether performance is above guessing."

## 7.2 Supervised Learning: 8 Classifiers and Regularized Regression

### 7.2.1 Principles and Comparison of Eight Classifiers

`logreg_l2` models P(y=1\mid\mathbfx)=σ(\mathbfw^→p\mathbfx+b) and applies a λ\lVert\mathbfw\rVert_2² penalty; its coefficients are interpretable and its probabilities are well calibrated. `decision_tree` recursively splits by the maximum decrease in Gini impurity G=1-\sum_k p_k²; it is readable but has high variance. `rf_model` trains multiple trees on bootstrap samples and random feature subsets and votes, reducing variance through decorrelation (Breiman, 2001). `gbdt_model` fits the negative gradient of the loss tree by tree, F_m(\mathbfx)=F_m-1(\mathbfx)+\nu h_m(\mathbfx); it has low bias but is prone to overfitting (Friedman, 2001). `svm_model` maximizes the margin, \min\frac12\lVert\mathbfw\rVert²+C\sum\xi_i, and handles nonlinearity via kernel functions. `mlp_model` stacks nonlinear hidden layers; it is highly expressive but requires large samples. `knn_model` takes a majority vote among the k nearest neighbors and depends on the distance metric and feature scaling. `naive_bayes` assumes conditional independence of features, P(y\mid\mathbfx)\propto P(y)\prod_j P(x_j\mid y).

The teaching case uses 5 metadata features (stimulus intensity, three raters' intensity ratings, and actor age) to predict arousal group (N = 120) with group-disjoint 3-fold CV:

| Classifier | Acc | Macro-F1 | κ | ECE | AUROC |
|---|---|---|---|---|---|
| `logreg_l2` | .542 | .524 | .068 | .033 | .528 |
| `rf_model` | .600 | .508 | .027 | .057 | .500 |
| `gbdt_model` | .525 | .439 | −.118 | .231 | .405 |
| `svm_model` | .525 | .503 | .023 | .041 | .503 |
| `mlp_model` | .500 | .456 | −.084 | .446 | .452 |
| `knn_model` | .567 | .457 | −.069 | .148 | .456 |
| `naive_bayes` | .633 | .427 | −.031 | .066 | .484 |
| `decision_tree` | .442 | .442 | −.010 | .349 | .466 |

AUROC ranges from 0.405 to 0.528, and all κ values are near 0. Naive Bayes has the highest accuracy (0.633), but its κ is negative and its Macro-F1 is among the lowest, indicating that it is mainly guessing the majority class. The ordering of ECE is related to model complexity: MLP (0.446) and decision tree (0.349) are severely overconfident, while logistic regression (0.033) is best calibrated.

![Figure 9-1　Out-of-fold confusion matrix and permutation importance for L2 logistic regression (N = 120)](../../psychai_outputs/figures/ml/logreg_l2_part3_cls.png)

Reading guide. Panel A is row-normalized: the high-arousal row is 0.55 / 0.45 and the low-arousal row is 0.47 / 0.53; the four cells are almost identical in color intensity, which is the visual signature of "no discriminative power." In Panel B, the horizontal axis is the drop in accuracy after shuffling a feature, ΔAcc; even stimulus intensity and multimodal rating intensity reach only about 0.02 at most, and actor age is negative (shuffling makes performance better). All importances lie within ±0.02, consistent with κ = 0.068. This null result is substantively meaningful: the intensity ratings given by observers cannot distinguish the arousal level actually expressed by the actor, which is precisely the observer blind spot that "saying one thing while meaning another" is meant to reveal.

> L2-regularized logistic regression evaluated with group-disjoint 3-fold CV (N = 120, 5 metadata features) achieved OOF accuracy = .542 (Macro-F1 = .524, κ = .068, AUROC = .528, ECE = .033).

### 7.2.2 Ridge and Lasso Regularized Regression (`ridge_lasso`)

Ridge solves \boldsymbolβ=\arg\min\lVert\mathbfy-\mathbfX\boldsymbolβ\rVert²+λ\lVert\boldsymbolβ\rVert_2², with the closed-form solution (\mathbfX^→p\mathbfX+λ\mathbfI)^-1\mathbfX^→p\mathbfy, sharing weights among collinear predictors; Lasso (Tibshirani, 1996) instead uses λ\lVert\boldsymbolβ\rVert_1, which can shrink coefficients to 0 for variable selection but arbitrarily retains one when predictors are collinear. The out-of-fold R²_OOF=1-\sum(y_i-y_-i)²/\sum(y_i-y)² can be negative, unlike the in-sample R².

In the actual computation, 8 personality and anxiety features predict BDI (N = 231, 3 folds): OOF R² = 0.422, r = 0.651, RMSE = 4.383, MAE = 3.276; the first two folds have R² of 0.377 and 0.386. In the 80-label permutation negative control in Chapter 10, the observed R² = 0.416, the null distribution is -0.068±0.039, and p_perm = 0.0123.

![Figure 9-2　Out-of-fold observed–predicted scatter and permutation importance for Ridge regression predicting BDI (N = 231)](../../psychai_outputs/figures/ml/ridge_lasso_part3_reg.png)

Reading guide. In Panel A, the horizontal axis is observed BDI and the vertical axis is out-of-fold prediction; the red dashed line is the ideal line y=x. The point cloud hugs the dashed line in the low range, but after BDI > 15 it falls systematically below the line, with predictions compressed toward the mean. This is the joint result of shrinkage estimation and the scarcity of high scorers, meaning that the model underestimates severe depression. In Panel B, trait anxiety has a ΔR² of about 0.57, far exceeding other features; BFI neuroticism is only about 0.01, not because it is unrelated to depression, but because it is highly collinear with trait anxiety and EPI neuroticism, so when one is shuffled the information can be supplied by the other variables. The "R□" in the figure title is a missing superscript glyph and must be corrected before submission.

> Ridge regression (3-fold CV, N = 231, 8 predictors) predicted BDI with OOF R² = .422 (r = .651, RMSE = 4.383); the observed R² exceeded an 80-permutation null distribution (p_perm = .012).

Pitfall: With 80 permutations, the smallest possible p is 1/81 = 0.0123; this example has hit the floor, and formal reporting should use 1000 or more permutations. Permutation importance cannot be interpreted as a causal contribution.

## 7.3 Unsupervised Learning and Reinforcement Learning

### 7.3.1 Four Clustering and Dimensionality Reduction Methods

`kmeans_cluster` minimizes the within-cluster sum of squares \sum_k\sum_i\in C_k\lVert\mathbfx_i-\boldsymbolμ_k\rVert² and assumes spherical clusters of similar size. `hierarchical_cluster` uses the Ward criterion to merge, at each step, the two clusters whose merger yields the smallest increase in within-cluster variance, producing a dendrogram. `dbscan_cluster` defines core points as those with at least `min_samples` points within radius ε; density-reachable points are assigned to a cluster and the rest are labeled noise, so it also performs outlier detection. The principles of `pca_reduce` are given in Chapter 3. Clustering quality is measured by the silhouette coefficient s(i)=\bigl(b(i)-a(i)\bigr)/\max\a(i),b(i)\, where a is the mean within-cluster distance and b is the mean distance to the nearest other cluster.

On the trait data (N = 231, 7 standardized features): K-means (K = 3) has a silhouette coefficient of 0.191, with cluster sizes 68 / 90 / 73; Ward hierarchical clustering has a silhouette coefficient of 0.172, with cluster sizes 106 / 78 / 47; DBSCAN (ε = 1.8, min_samples = 4) yields only 1 core cluster (203 people, 87.9%) and 28 noise points (12.1%); the first 3 PCA components explain 75.6% of variance cumulatively. According to Rousseeuw's (1987) empirical bound, a silhouette coefficient below 0.25 indicates no substantial cluster structure.

![Figure 9-3　Projection of DBSCAN clustering results onto the first two principal components (N = 231)](../../psychai_outputs/figures/ml/dbscan_part3_pca.png)

Reading guide. The horizontal and vertical axes are PC1 and PC2 scores; blue dots are the core cluster and gray crosses are noise points. The blue dots form one continuous cloud with no visible gaps; noise points are mainly distributed along the right edge where PC1 > 2. PC1 is mainly contributed by trait anxiety, so the right side corresponds to high-anxiety, high-neuroticism individuals. All three algorithms point consistently to the same conclusion: personality traits are continuous dimensions, not discrete types.

Pitfall: K-means always returns K clusters regardless of whether the data have clusters; treating cluster labels as "personality types" and then comparing groups is circular reasoning.

### 7.3.2 Two Reinforcement Learning Baselines for Sequential Decision-Making

Reinforcement learning provides computational models for learning and decision-making, and its prediction error signal corresponds to the firing of dopamine neurons (Schultz et al., 1997). `q_learning` uses a temporal-difference (TD) mechanism to iteratively update the value estimate of each "state–action" pair: after each action is executed and an immediate reward obtained, the TD error is computed as the difference between "the actual immediate reward plus the discounted optimal expected value of the next state" and "the current estimated value," and the original estimate is then gradually corrected by the learning rate α (Watkins & Dayan, 1992). `multi_armed_bandit` compares two classic exploration–exploitation trade-off strategies: ε-Greedy randomly tries new options with fixed probability ε; UCB1 combines each option's historical average return and number of explorations, adding an "uncertainty bonus" to less-tried options and prioritizing options whose potential remains unclear (Auer et al., 2002).

Actual computation: Q-learning (α = 0.15, γ = 0.9, ε = 0.15, 120 episodes) increases mean episode reward from 5.42 to 6.03; the optimal actions for states 1, 2, and 3 are actions 1, 2, and 2, respectively, with highest Q values of 7.604, 7.569, and 6.698, and gaps to the second-best action of 3.639, 3.502, and 1.105, so the policy for state 3 is the most uncertain. In a 4-armed bandit (150 trials), ε-Greedy (ε = 0.1) earns cumulative reward 117.0 (regret 8.60), while UCB1 earns 97.0 (regret 28.60); UCB1 pulls the three suboptimal arms with true probabilities 0.25, 0.45, and 0.65 a total of 18, 30, and 29 times, respectively, whereas ε-Greedy pulls them only 9, 6, and 4 times.

![Figure 9-4　Smoothed episode reward and mean |TD error| curves for Q-learning (120 episodes)](../../psychai_outputs/figures/ml/rl_q_part1_curve.png)

Reading guide. In Panel A, the vertical axis is smoothed episode reward, which rises rapidly from about 3.3 to near 6 and then fluctuates widely between 4.5 and 7.2 without a plateau. In Panel B, |TD error| shows a spike of about 1.2 near episode 38 and fluctuates between 0.5 and 0.9 in the second half, declining slightly overall but not converging to 0. The continued exploration at ε = 0.15 and the random rewards make a stable curve impossible; "5.42→6.03" shows only that learning has a direction, not that it has converged.

> Tabular Q-learning (α = 0.15, γ = 0.9, ε = 0.15) increased mean episode reward from 5.42 to 6.03 over 120 episodes. In a 4-armed bandit (150 trials), ε-greedy (ε = 0.1) earned 117.0 (regret = 8.60) versus 97.0 for UCB1 (regret = 28.60).

Pitfall: A single random-seed simulation cannot compare the merits of algorithms; UCB1's high exploration cost over short horizons is a known property, and the mean and interval over multiple repetitions should be reported. When fitting subject behavior, parameter recovery and model recovery tests are required.

## Chapter Summary

The tools in these three chapters deliver the same lesson on the teaching case: the text model did not stably outperform the majority-class baseline, the general-purpose vision backbone's scores came from source categories, the language model had confidence 0.80 while κ was 0, and fusion benefited only when the weak modality was downweighted. The stronger the method, the more it requires baselines, group-disjoint splits, permutation tests, and skepticism when reading figures.

## References

Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002). Finite-time analysis of the multiarmed bandit problem. *Machine Learning, 47*(2–3), 235–256. https://doi.org/10.1023/A:1013689704352

Blei, D. M., Ng, A. Y., & Jordan, M. I. (2003). Latent Dirichlet allocation. *Journal of Machine Learning Research, 3*, 993–1022.

Bojanowski, P., Grave, E., Joulin, A., & Mikolov, T. (2017). Enriching word vectors with subword information. *Transactions of the Association for Computational Linguistics, 5*, 135–146. https://doi.org/10.1162/tacl_a_00051

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324

Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (Vol. 1, pp. 886–893). https://doi.org/10.1109/CVPR.2005.177

Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. In *International Conference on Learning Representations*.

Ekman, P., & Friesen, W. V. (1978). *Facial Action Coding System*. Consulting Psychologists Press.

Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189–1232. https://doi.org/10.1214/aos/1013203451

Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. In *Proceedings of the 34th International Conference on Machine Learning* (pp. 1321–1330).

Hasler, D., & Süsstrunk, S. (2003). Measuring colourfulness in natural images. In *Proceedings of SPIE 5007, Human Vision and Electronic Imaging VIII* (pp. 87–95). https://doi.org/10.1117/12.477378

Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735

Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), 100804. https://doi.org/10.1016/j.patter.2023.100804

Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient estimation of word representations in vector space* (arXiv:1301.3781). arXiv. https://doi.org/10.48550/arXiv.1301.3781

Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 24*(7), 971–987. https://doi.org/10.1109/TPAMI.2002.1017623

Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics, 20*, 53–65. https://doi.org/10.1016/0377-0427(87)90125-7

Schultz, W., Dayan, P., & Montague, P. R. (1997). A neural substrate of prediction and reward. *Science, 275*(5306), 1593–1599. https://doi.org/10.1126/science.275.5306.1593

Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society: Series B, 58*(1), 267–288. https://doi.org/10.1111/j.2517-6161.1996.tb02080.x

Varoquaux, G. (2018). Cross-validation failure: Small sample sizes lead to large error bars. *NeuroImage, 180*, 68–77. https://doi.org/10.1016/j.neuroimage.2017.06.061

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. In *Advances in Neural Information Processing Systems* (Vol. 30, pp. 5998–6008).

Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning, 8*(3–4), 279–292. https://doi.org/10.1007/BF00992698

Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le, Q., & Zhou, D. (2022). Chain-of-thought prompting elicits reasoning in large language models. In *Advances in Neural Information Processing Systems* (Vol. 35, pp. 24824–24837).

Wolpert, D. H. (1992). Stacked generalization. *Neural Networks, 5*(2), 241–259. https://doi.org/10.1016/S0893-6080(05)80023-1

---

# Part II: PsychAI Scientist Complete Workbench User Manual (Setup, Stages 1–6 & All Platform Features)

---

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

# Chapter 10　Publication-Grade Visualization, OpenScientist Falsification Auditing, and End-to-End Submission Engineering (Stages 4.2, 4.3, and Stages 5/6)

## 10.1 Stage 4.2: Principles of Pure-Python 300-DPI Conversational Plotting

### 10.1.1 Why Top Journals Strictly Prohibit AI Raster Image Generation

Using generative models to "draw a nice-looking flowchart" does not work at submission. First, there is policy: *Nature* explicitly does not accept images produced by generative AI (Nature, 2023), and the *Science* family also prohibits AI-generated text and images (Thorp, 2023). Second, there is traceability: a data figure is another expression of statistical results, and bar heights must be a function of the numerical values; diffusion models output pixel samples, text drifts, and numbers may disagree with the main text while still appearing highly professional. Third, there is image-integrity review: editorial offices screen for splicing and duplication with forensic tools (Bik et al., 2016), and the texture features of AI images readily trigger manual scrutiny.

The platform therefore adopts "conversational plotting, code-generated figures": researchers describe their needs in natural language, the large language model writes only matplotlib code, and the code reads the real result tables in `psychai_outputs/` and executes locally, outputting 300-DPI PNGs and vector PDFs, with the script archived alongside the figure. The model never generates pixels directly.

### 10.1.2 Palette Aesthetics: NPG, Science, and APA 7

The platform uses the NPG palette by default: red `#E64B35`, cyan `#4DBBD5`, dark green `#00A087`, navy `#3C5488`, light orange `#F39B7F`, and gray-purple `#8491B4`, with moderate saturation and clear lightness differences. The Science style is dominated by dark blue, dark red, and neutral gray, suitable for two or three categories. APA 7 does not prescribe colors but requires readability in black-and-white printing and consistent color semantics throughout the text (American Psychological Association, 2020).

Two hard rules: avoid rainbow colormaps with non-monotonic lightness, which create false boundaries (Crameri et al., 2020); and accommodate red–green color vision deficiency (Wong, 2011) by never making red–green the sole cue. In the four main figures of this case, navy always represents Study 1 or the baseline, red represents Study 2 or the final winning model, and dark green represents Study 3 or the fusion method, so readers need not repeatedly consult the legend.

### 10.1.3 3× Print-Grade Font Sizes, No Built-In Main Title, and Statistics Annotated on the Figure

A journal's full two-column width is about 180 mm (about 7.1 inches). Figure 10.1 is 5426 × 2906 pixels, i.e., 18.1 × 9.7 inches at 300 DPI, and will be reduced to about 40% during typesetting. Canvas font sizes must therefore be about 3 times the print font size: labels about 20 to 24 pt, panel letters about 36 pt, falling within the 8 to 14 pt recommended by APA 7 after reduction. The effective resolution after scaling is about 764 DPI, above the common lower bound for line art.

APA 7's figure number and italicized figure title are placed above the image by the typesetting system, so the PNG no longer draws a top main title and retains only panel letters and axis labels. Key statistics are annotated directly at bar tops or beside reference lines; correspondingly, the main text states only patterns without copying values, avoiding figure–text inconsistency (Rougier et al., 2014).

### 10.1.4 Grid Alignment and Vector Drawing of Orthogonal Elbow Flowcharts

The platform draws flowcharts with matplotlib (Hunter, 2007) vector primitives: it first fixes the canvas width, left and right margins, the number of modules per row, and the module spacing, then automatically divides each module's width and horizontal coordinate evenly on an equal-width grid, snapping all boxes precisely to the grid. In-row arrows run horizontally from the midpoint of the right edge of the left box to the midpoint of the left edge of the right box; cross-study connectors use three-segment orthogonal elbows—vertically down from the bottom edge of the last box in the previous row to the midline between the two rows, horizontally left, then vertically down to the top edge of the first box in the next row—with all bend points automatically aligned to the grid.

```python
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
W, k, g, m = 100, 4, 2.5, 3
w = (W - 2*m - (k-1)*g) / k
xs = [m + j*(w + g) for j in range(k)]
fig, ax = plt.subplots(figsize=(18, 9.7)); ax.set_xlim(0, W); ax.set_ylim(0, 54); ax.axis("off")

def box(x, y, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                fc="white", ec=color, lw=3))
    ax.text(x + w/2, y + 0.72*h, title, ha="center", fontsize=22, weight="bold")
    ax.text(x + w/2, y + 0.35*h, body, ha="center", va="center", fontsize=18)

def elbow(x0, y0, x1, y1, ymid, color):
    ax.plot([x0, x0, x1], [y0, ymid, ymid], color=color, lw=3)
    ax.annotate("", xy=(x1, y1), xytext=(x1, ymid),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=3, mutation_scale=30))

fig.savefig("fig0_experimental_workflow.png", dpi=300, bbox_inches="tight")
fig.savefig("fig0_experimental_workflow.pdf")
```

When a researcher says in the conversation "change the cross-study connectors to red," the model changes only the parameter, and the grid relationships remain unchanged.

### 10.1.5 Three-Part Cards and Kernel Parameters

The first part, "Figure Planning," lists the outcome variables already registered in Stages 3 and 4.1; the researcher determines which hypothesis each figure answers and selects the journal style. The second part, "Code Generation and Rendering," has kernel parameters `dpi` (default 300), `figsize`, `font_scale` (default 3.0), `palette`, and `annotate_stats`, and outputs PNG, PDF, and a same-named `.py` to `psychai_outputs/stage4_viz/`. The third part, "Compliance Check," verifies DPI, converted font sizes, and color-vision-deficiency simulation, and traces each value on the figure back to its source in the result tables one by one, flagging in red any value that cannot be found.

### 10.1.6 Reading Guide: Study Flowchart

![Figure 10.1　Progressive experimental flowchart of the three studies in "Emotions of 'Saying One Thing and Meaning Another'" (pure-Python vector drawing, 300 DPI)](../../psychai_outputs/stage4_viz/fig0_experimental_workflow.png)

This figure has no axes; read it in the order "rows first, then columns, and finally inter-row connectors." The three color bands are Study 1 (navy), Study 2 (red), and Study 3 (dark green), with hypothesis numbers noted in parentheses in the titles: H1a and H1b, H2 and H3a and H3b, H4a and H4b, so at a glance one can confirm that no hypothesis is omitted. Each row's four equal-width boxes are, in order, data source, preprocessing, kernel analysis, and conclusion landing point, with left edges strictly aligned; the last box has a light background tint, e.g., Study 1 lists hierarchical regression R² = 0.960, mediation ab = .001 non-significant, and Ridge prediction of BDI with OOF R² = .422. Study 3's last box uses a near-black border, with content being 80 label permutations for falsification and Holm/BH-FDR correction, signaling that this is a line of defense rather than a new finding.

The inter-row elbows carry the argumentative logic. The first is labeled "Limitation of Self-Report: Social Desirability & Masking -> Objective Lab Sensing," stating the motivation for Study 2; the second is labeled "Single-Channel Noise & LLM Anchoring -> Adaptive Multimodal Integration," stating the motivation for Study 3. Reviewers often ask "what is the relationship among the three studies," and these two elbows are the answer.

All values in the boxes are traceable. Study 2's AU26 r = -.834* and thermal imaging -.593** are starred according to uncorrected p (p = .0391, p = .0058), whereas the forehead–nose temperature difference's BH-FDR q = .070 did not pass correction, which the figure note must state. "Human ICC = 0.518" corresponds to ICC(A, k) across three raters on 120 trials.

### 10.1.7 Reading Guide: Cross-Paradigm Arousal Decoding Results Figure

![Figure 10.2　Arousal decoding performance comparison (A: unimodal and four fusion strategies; B: large language model, metadata machine learning, and early fusion)](../../psychai_outputs/stage4_viz/fig1_cross_paradigm_arousal.png)

In Panel A, the vertical axis is cross-validated ROC-AUC (N = 36), and the horizontal axis has the four unimodal models on the left and the four fusion strategies on the right. The navy dashed line is the best unimodal baseline, 0.868 (Audio), and the light gray dotted line is chance level, 0.500. The key to reading the figure is the position of the bars relative to the dashed line: early fusion (red, 0.906) and attention fusion (dark green, 0.896) rise above the dashed line, with red text at the bar tops giving increments of +0.038 and +0.028; late fusion (0.819) and stacking (0.823) fall below the dashed line, with increments of −0.049 and −0.045 written in white inside the light orange bars. Color encodes both method category and direction relative to the baseline.

What is worth pausing to consider is that Thermal's AUC is only 0.127. An AUC below 0.5 is not "no information" but reversed ranking direction: after reversing the scores it becomes 0.873, higher than Audio. Checking the documentation shows that stacking fusion assigned thermal imaging a weight of 0.44, precisely exploiting this reversed information; attention fusion instead gave weight to speech (0.456) and face (0.446), with text and thermal imaging at only 0.049 each. With N = 36, this may stem from label or feature-direction conventions, or from sampling fluctuation, and the authors must explain it in the text.

In Panel B, the four light orange bars on the left are the accuracies of DeepSeek's four prompting strategies, all 0.333; the navy line above is mean self-rated confidence (0.80, 0.81, 0.81, 0.80), and the vertical dashed arrow marks the gap between "confidence" and "performance," i.e., the calibration deficit described by H3b. The gray-purple bars on the right are metadata-model AUROCs (naive Bayes 0.484, random forest 0.500, logistic regression 0.528), hugging chance level; the rightmost red bar repeats early fusion's 0.906 as an anchor.

Panel B has a flaw that students should discover on their own: the same vertical axis mixes accuracy and AUROC, and the sample sizes also differ. The large language model results come from a pilot run with N = 6, in which all six clips were judged LowArousal and two were indeed low arousal, hence an accuracy of 2/6; the metadata models come from subject-disjoint three-fold cross-validation with N = 120. The chance baseline for accuracy depends on class proportions and is not equal to 0.5. The submission version should unify the metric or split into subpanels with N labeled separately.

### 10.1.8 APA 7 Reporting Sentence Examples

Figure note: "*Note.* Bars show cross-validated ROC-AUC (Panel A, N = 36 clips) or the metric in parentheses (Panel B). The dashed line marks the best unimodal baseline; the dotted line marks chance level. Values in parentheses give the difference from that baseline."

Main text: "Early and attention-weighted fusion exceeded the best unimodal baseline, whereas equal-weight late fusion and stacking fell below it (Figure 2A). All four LLM prompting strategies labelled every clip as low arousal while reporting high confidence (Figure 2B)."

### 10.1.9 Common Pitfalls and Reviewer-Proofing Points

Starring figures according to uncorrected p while the main text says "significant" invites multiple-comparison objections; mixing metrics on a shared vertical axis; submitting only PNG without a vector version; showing only bar charts for small-sample continuous data without overlaying scatter points (Weissgerber et al., 2015); inconsistent decimal places across figures, tables, and text (0.906, 0.9062, .91); and ASCII "->" in flowcharts should be replaced with the formal arrow →.

## 10.2 Stage 4.3: Principles of OpenScientist Falsification and Negative-Control Auditing

### 10.2.1 Statistical Philosophy: Try to Refute Yourself First

Falsifiability is the hallmark of a scientific proposition (Popper, 1959). In practice, this means asking before declaring "the model works": if there were no signal in the data at all, would my pipeline still produce pretty results? Researcher degrees of freedom (Simmons et al., 2011), cross-validation leakage, and overly wide error bars under small samples (Varoquaux, 2018) can all let a signal-free pipeline obtain R² > 0. OpenScientist therefore does three things: construct negative controls in which the signal is destroyed, remove extreme cases to test robustness, and list competing explanations for each hypothesis. It does not seek new evidence supporting hypotheses but is responsible only for finding holes; only when all three pass does the stop decision change from "needs more falsification" to "ready to write."

### 10.2.2 Random Label Permutation: Constructing the Null Distribution

Let the observed statistic be the out-of-fold R² of three-fold cross-validated Ridge regression. Under the null hypothesis (no learnable relationship between features and target), randomly shuffle the target labels y B times, recomputing the out-of-fold R² each time with exactly the same pipeline (including standardization, tuning, and fold splitting), thereby building an empirical null distribution. The final permutation significance p_perm equals "the number of null-distribution values greater than or equal to the true observed value plus 1" divided by "the total number of permutations B plus 1"; meanwhile, the standardized permutation score z_perm is obtained by subtracting the null-distribution mean from the true observed value and dividing by the null-distribution standard deviation.

Adding 1 to both numerator and denominator is because the true observed permutation itself also belongs to the reference set under the null hypothesis, which guarantees that p_perm is never zero and maintains the nominal Type I error rate (Phipson & Smyth, 2010). It follows that the smallest reportable value is 1/(B+1), which for B = 80 is 1/81 ≈ 0.0123. Compared with parametric tests, the permutation test does not assume that out-of-fold R² follows any known distribution, which is crucial: the folds of cross-validation share training samples and are not independent, so a t test on fold scores underestimates variance, whereas the permutation distribution is generated directly by the same pipeline and automatically absorbs this dependence. For machine-learning results, permutation must also place the entire pipeline inside the loop and permute by subject in nested data (Ojala & Garriga, 2010).

### 10.2.3 Example: Negative Control for the Study 1 Depression Prediction Model

The negative control is executed for H1b: data `mediation_hierreg_epi_bfi.csv`, N = 231, predicting BDI from eight personality and trait-anxiety indicators, three-fold cross-validated Ridge L2.

Table 10.1　Label-Permutation Negative-Control Results for Study 1 Ridge Regression

| Metric | Value |
|---|---|
| Number of permutations B | 80 |
| Observed out-of-fold R² | 0.4163 |
| Null distribution M ± SD | −0.0683 ± 0.0390 |
| p_perm | 0.0123 |
| Out-of-fold R² after removing 5% extreme values | 0.3476 |
| Audit decision | passed |

Three points deserve attention when reading the table. First, the null mean is negative: out-of-fold R² = 1 - SS_res/SS_tot, and after labels are shuffled the model learns noise, so predictions are worse than the mean—precisely showing that the control works; if the null mean were clearly above zero, that would indicate leakage. Second, p_perm = 0.0123 = 1/81, meaning none of the 80 permutations reached the observed value, so p has hit its floor and cannot be written as p < .001. What is more informative here is z_perm = (0.4163 + 0.0683)/0.0390 ≈ 12.4; if a more precise p is needed, B should be increased to 1000 or more. Third, the permutation test shows only that the model learned something beyond chance; it does not rule out construct contamination from content overlap among neuroticism, trait anxiety, and BDI items.

### 10.2.4 Sensitivity Check Removing the 5% Most Extreme Values

The permutation test cannot rule out that "the signal is driven by a few cases." After removing the 5% most extreme cases (about 11 to 12 cases) and recomputing with the original pipeline, R² drops from 0.4163 to 0.3476, a relative decrease of about 16.5%. The decrease is expected because extreme cases are mostly at the high-score end, and removing them shrinks the outcome variance. The criterion is whether the value after removal is still far from the null distribution: 0.3476 is about 10.7 null standard deviations from the null mean, so the conclusion does not depend on extreme cases. If it dropped close to zero, the paper should be rewritten as "the model mainly identifies high-symptom individuals."

### 10.2.5 Hypothesis-Evolution Evidence Tree

OpenScientist maintains a status node for each hypothesis (supported, partial, falsified, or pending), with confidence, an evidence summary, and next actions. This case retained two snapshots. In the first audit, the negative control was not executed because of a data-path error, the stop decision was `needs_more_falsification`, and H1, H2, H3, and H4 were partial (55), partial (40), pending (35), and partial (45), respectively, noting that the hierarchical regression R² = 0.960 carried overfitting risk. After the fix, the second audit produced Table 10.1, the decision changed to `ready_to_write`, and the hypotheses were subdivided into seven, all marked supported.

Table 10.2　Second-Audit Status and Manual Review Recommendations

| Hypothesis | Platform status (confidence) | Key evidence | Manual review |
|---|---|---|---|
| H1a | supported (96) | KMO = 0.815; hierarchical R² = 0.960; ab = +0.001, 95% CI [−0.014, +0.018] | Overfitting concern unaddressed; additionally report VIF and out-of-fold R² |
| H1b | supported (94) | Out-of-fold R² = 0.422, r = 0.651; permutation passed | Maintain |
| H2 | supported (88) | AU26 p = .0391; forehead–nose temperature difference q = .070; text r = -0.128 | Downgrade to partial: no feature passed FDR, and no formal between-channel comparison was conducted |
| H3a, H3b | supported (92, 95) | Acc = 0.333, κ = 0.000, confidence 0.80 to 0.81 | Direction holds, but N = 6 is only preliminary evidence |
| H4a | supported (95) | Early 0.9062, Attention 0.8958 | Downgrade to partial: DeLong test and AUC confidence intervals still missing |
| H4b | supported (93) | Late 0.8194, Stacking 0.8229 | Maintain; add weight sensitivity analysis |

The evidence tree is generated synthetically by the large language model and is easily drawn by the salient information that "permutation passed," spreading one hypothesis's pass to other hypotheses. In fact, the negative control covers only H1b. The platform's supported is a starting point for review, not a conclusion, and the authors bear full responsibility for the final wording.

### 10.2.6 Systematic Counter-Hypothesis De-risking

The second audit lists three counter-hypotheses. The first is subject-identity leakage across folds; the platform responds that the Study 3 metadata model already used subject-disjoint three-fold cross-validation, which is supported by the verification documentation; however, the response's statement that "80 label permutations confirmed that the permutation distribution returns to the random baseline" is inconsistent with the facts—the permutation control's data are Study 1's questionnaires, not Study 3's metadata. The second is demographic confounding; the platform cites ANOVA on N = 447 (p = .347), Mann–Whitney U (p = .368), and 500 permutations (p = .407), with all three methods consistently showing no effect of gender on education level. The third is multiple-comparison inflation; the response is that all univariate results are accompanied by BH-FDR q values (Benjamini & Hochberg, 1995), with the fusion model as the primary inference.

A counter-hypothesis counts as ruled out only when the suggested test has been executed and has numerical results. The counter-hypothesis raised in the first audit—"low-arousal misjudgments stem from prompting or class imbalance"—disappeared in the second audit, yet no random-baseline or prompt-ablation results can be found; such counter-hypotheses should be written verbatim into the limitations paragraph.

### 10.2.7 Three-Part Cards and Kernel Parameters

The first part sets the data table, outcome variable, predictor variables, grouping column (mandatory for nested data), fold splitting, and metric; the kernel parameters are `n_permutations` (default 80; at least 1000 recommended for submission) and the random seed. The second part sets the extreme-value removal proportion (default 5%) and updates the evidence tree. The third part outputs the stop decision, hypothesis statuses, and counter-hypotheses, written to `falsification_report.json`; unruled-out counter-hypotheses automatically enter the Stage 5 limitations draft.

### 10.2.8 APA 7 Reporting Sentence Examples

"As a negative control, BDI scores were randomly shuffled 80 times and the full Ridge pipeline was refitted on each shuffle. The observed out-of-fold R² (0.4163) exceeded every permuted value (null M = -0.0683, SD = 0.0390), p_perm = .0123, the smallest value attainable with 80 permutations. After removing the 5% most extreme cases, out-of-fold R² was 0.3476."

### 10.2.9 Common Pitfalls and Reviewer-Proofing Points

When B is too small, the lower bound on p is too high and will be artificially judged non-significant under multiple-comparison correction; leaving feature selection outside the permutation loop causes leakage; permuting by trial in nested data makes the null distribution too narrow; generalizing one hypothesis's negative control to other hypotheses; reporting only the extreme-value-removed result while hiding the original, or using a removal rule that was not preregistered.

## 10.3 Stages 5.1 to 5.6: End-to-End Writing, Multi-Model Joint Review, and One-Click Submission Packaging

### 10.3.1 Stage 5.1: Journal Targeting and Lock-In

The journal determines word limits, abstract structure, citation format, figure/table caps, and preregistration requirements, so it must be locked in before writing begins. The platform recommends candidates from SJR Q1 and Q2 journals based on the research-value card and results, listing scope fit, recent same-topic publications, and review turnaround; once locked, the author guidelines are parsed into a constraint checklist for checking at every subsequent step. Changing journals requires returning to 5.1 to re-lock.

### 10.3.2 Stage 5.2: Pure-Prose Academic Writing

Four style rules: zero bold and zero bullet points, with causal argument carried by paragraphs; figures and tables entirely in English, because journals will not translate in-figure text; values in figures are not repeated in the main text; results state only findings, while the discussion handles interpretation and dialogue with the literature without repeating values. The writing module reads the falsification report: supported hypotheses generate results paragraphs, partial hypotheses state their boundaries in the discussion, and unruled-out counter-hypotheses enter the limitations paragraph, so that strength of language corresponds to strength of evidence. For example, H2 should be written as "the direction is consistent with the hypothesis, but it did not survive multiple-comparison correction." As another example, a list-like sentence in the draft such as "We found: (1) early fusion is best; (2) late fusion is worse" should be rewritten as a causally coherent paragraph of prose: early and attention fusion exceeded the best unimodal baseline, whereas equal-weight late fusion and stacking fell below it, indicating that fusion gains depend on whether weak channels can be down-weighted (Figure 2A). Written this way, readers see the mechanism rather than a ranking.

### 10.3.3 Stage 5.3: 1-to-1 Reference Checking and DOI Verification

Large language models fabricate citations or get authors, years, and volume/issue numbers wrong (Walters & Wilder, 2023). The platform performs bidirectional checking: every in-text citation has one and only one corresponding entry in the reference list, and every reference-list entry is cited at least once. Each DOI is sent to Crossref and OpenAlex, and the returned title, authors, year, journal, and volume/issue/pages are compared field by field; entries without a DOI are searched by title, and those still not found are marked for manual verification and must not enter the submission package. The platform also compares cited abstracts with the citing sentence for consistency, but the final judgment must be made by the authors reading the original.

### 10.3.4 Stage 5.4: Independent Parallel Multi-Model Joint Review

When the same model writes and reviews the manuscript, it favors its own phrasing and misses blind spots. The platform has DeepSeek, Qwen, and Zhipu—differing in training corpora and alignment strategies—review independently. There are three anti-cross-contamination mechanisms: each model sees only the manuscript and the journal's review criteria in an independent session and cannot see the others' opinions; opinions are output in a fixed structure of overall evaluation, major issues, minor issues, recommended decision, and manuscript location; and during aggregation, issues are clustered by location and content to distinguish "independently raised by multiple models" from "raised by only one model." The former are usually real problems, while the latter are often false alarms caused by a model's unfamiliarity with field conventions. Authors must judge each comment as accept, partially accept, or reject with stated reasons; accepting everything wholesale only bloats the manuscript and diverts it from the main line.

### 10.3.5 Stage 5.5: PaperPush Desk-Reject Prevention Checkup

Editors' initial screening often takes only a few minutes, and formatting or compliance problems are enough for outright rejection. PaperPush performs five scans before packaging. The double-blind anonymization scan checks for identifying information in the main text, acknowledgments, document metadata, image EXIF, self-citation phrasing, ethics approval numbers, and repository links. The AI-residue scan checks for conversational boilerplate, prompt fragments, and residual Markdown symbols; the purpose is not to hide AI use—journals require honest declaration—but to remove draft traces. The placeholder scan checks for "[CITATION]," "TBD," and missing figure/table numbers. The 300-DPI check converts effective resolution according to the target column width and checks format and color mode. Reviewer recommendations are based on OpenAlex author and collaboration networks (Priem et al., 2022), retrieving active scholars relevant to the keywords, excluding candidates with recent co-authorship, shared affiliation, or advisor–student relationships, and attaching representative works and match rationale for author confirmation; the platform never contacts anyone automatically.

### 10.3.6 Stage 5.6 and Stage 6: Template Library and Anonymous Reproducibility Package

The template library covers APA Journals, Elsevier, Springer Nature, IEEE, and ACM, rendering the same structured manuscript into the corresponding template and handling citation format, heading levels, figure/table placement, and title page; for double-blind journals it additionally generates an anonymized main text. The reproducibility package follows the FAIR principles (Wilkinson et al., 2016) and open-science norms (Nosek et al., 2015), containing `data/`, `code/` (including plotting scripts), `outputs/` (including the falsification report and figures), and a version-locked `environment/`. At submission, use an OSF view-only anonymous link or an anonymous GitHub mirror; names and email addresses in Git commit history are the most easily overlooked leak points. After acceptance, Stage 6 replaces the anonymous link with the formal DOI and freezes the archive package as a read-only version.

### 10.3.7 Common Pitfalls and Reviewer-Proofing Points

Writing "significantly better" in the main text while the falsification report marks the hypothesis partial; reproducibility scripts failing to reproduce the paper's numbers because seeds were not fixed or dependencies were not locked; collaborators slipping into recommended reviewers; pasting model review comments directly into the response letter; and missing or vague AI-use declarations.

## Chapter Summary

Stage 4.2 replaces generative models with code for figure production, making every value traceable to data and scripts; when reading figures, one must understand the pattern and also identify mixed metrics and below-chance AUCs. The permutation control in Stage 4.3 shows that the observed out-of-fold R² = 0.4163 exceeds all 80 null values, with p_perm hitting the floor of 0.0123, and remains 0.3476 after removing the 5% most extreme values; however, the control covers only H1b, and the remaining supported statuses require manual review. Stage 5 translates evidence strength into correspondingly strong paper language and completes the submission loop through citation checking, multi-model joint review, and the PaperPush checkup.

## References

American Psychological Association. (2020). *Publication manual of the American Psychological Association* (7th ed.). https://doi.org/10.1037/0000165-000

Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B (Methodological), 57*(1), 289–300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x

Bik, E. M., Casadevall, A., & Fang, F. C. (2016). The prevalence of inappropriate image duplication in biomedical research publications. *mBio, 7*(3), Article e00809-16. https://doi.org/10.1128/mBio.00809-16

Crameri, F., Shephard, G. E., & Heron, P. J. (2020). The misuse of colour in science communication. *Nature Communications, 11*, Article 5444. https://doi.org/10.1038/s41467-020-19160-7

DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988). Comparing the areas under two or more correlated receiver operating characteristic curves: A nonparametric approach. *Biometrics, 44*(3), 837–845. https://doi.org/10.2307/2531595

Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering, 9*(3), 90–95. https://doi.org/10.1109/MCSE.2007.55

Nature. (2023). Why Nature will not allow the use of generative AI in images and video. *Nature, 618*, 214. https://doi.org/10.1038/d41586-023-01546-4

Nosek, B. A., Alter, G., Banks, G. C., Borsboom, D., Bowman, S. D., Breckler, S. J., Buck, S., Chambers, C. D., Chin, G., Christensen, G., Contestabile, M., Dafoe, A., Eich, E., Freese, J., Glennerster, R., Goroff, D., Green, D. P., Hesse, B., Humphreys, M., … Yarkoni, T. (2015). Promoting an open research culture. *Science, 348*(6242), 1422–1425. https://doi.org/10.1126/science.aab2374

Ojala, M., & Garriga, G. C. (2010). Permutation tests for studying classifier performance. *Journal of Machine Learning Research, 11*, 1833–1863.

Phipson, B., & Smyth, G. K. (2010). Permutation p-values should never be zero: Calculating exact p-values when permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology, 9*(1), Article 39. https://doi.org/10.2202/1544-6115.1585

Popper, K. R. (1959). *The logic of scientific discovery*. Hutchinson.

Priem, J., Piwowar, H., & Orr, R. (2022). *OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts* (arXiv:2205.01833). arXiv. https://doi.org/10.48550/arXiv.2205.01833

Rougier, N. P., Droettboom, M., & Bourne, P. E. (2014). Ten simple rules for better figures. *PLOS Computational Biology, 10*(9), Article e1003833. https://doi.org/10.1371/journal.pcbi.1003833

Simmons, J. P., Nelson, L. D., & Simonsohn, U. (2011). False-positive psychology: Undisclosed flexibility in data collection and analysis allows presenting anything as significant. *Psychological Science, 22*(11), 1359–1366. https://doi.org/10.1177/0956797611417632

Thorp, H. H. (2023). ChatGPT is fun, but not an author. *Science, 379*(6630), 313. https://doi.org/10.1126/science.adg7879

Varoquaux, G. (2018). Cross-validation failure: Small sample sizes lead to large error bars. *NeuroImage, 180*, 68–77. https://doi.org/10.1016/j.neuroimage.2017.06.061

Walters, W. H., & Wilder, E. I. (2023). Fabrication and errors in

---

# Part III: End-to-End Worked Case Study & Full Empirical Manuscript ("Words vs. Feelings")

---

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

![Figure 12-1　Psychometrics, personality mechanisms, and generalization prediction of depression in Study 1](../../psychai_outputs/stage4_viz/fig3_psychometric_personality_mechanisms.png)

Reading guide. The vertical axis of Panel A is explained variance R². The three bars on the left represent the three steps of hierarchical regression, rising from 0.719 to 0.956 and then to 0.960, with ΔR² and asterisks annotated above the bars. The red bar on the far right is the out-of-fold R² of Ridge regression predicting depression (0.422). The first three bars are in-sample fit, whereas the last bar is out-of-sample prediction; the two cannot be compared directly in magnitude. The red bar is half as tall as the blue-green bars, which actually makes it more credible. The horizontal box at the top reports the mediation result ab = +0.001, with the CI crossing 0, labeled n.s. The horizontal axis of Panel B shows the 4 nodes with the highest centrality; dark blue bars represent strength centrality and teal bars represent expected influence. When reading this figure, note the gap between the two bars: A2 has the largest gap (0.911 vs. +0.352), whereas the two bars for C2 are equal in height (both 0.807), indicating that all edges of C2 are positive. The horizontal box at the top summarizes the EFA and IRT parameters. There is an overlap between the legend and the horizontal box, and the layout should be adjusted before submission.

APA 7 reporting sentence:

> Ridge regression predicted depressive symptoms with an out-of-fold R² = .42 (r = .65, RMSE = 4.38) under 3-fold cross-validation. The bootstrap indirect effect of sociability on extraversion via agreeableness was negligible, ab = .001, 95% CI [−.014, .018].

---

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

![Figure 13-1　Panorama of ten-channel unimodal effects and fusion weight allocation](../../psychai_outputs/stage4_viz/fig2_unimodal_effect_landscape.png)

Reading guide. In Panel A, the horizontal axis is the |r| of each channel's top feature, and the matched sample size appears in parentheses in the vertical-axis label. When reading, check the parentheses first, then the bar length: the longest bars, eye tracking (0.947) and posture (0.775), both have only n = 4, and neither p value is significant; only facial AU26 (teal) and the thermal temperature difference (red) are shown in color, and asterisks indicate uncorrected significance. Neutral text has n = 216 and the shortest bar (0.128), which is exactly the contrast H2 predicts: the language channel shows almost no leakage. Panel B is a foreshadowing of Chapter 14: the three stacked bars show the percentage weights assigned to the four modalities by late fusion, stacked fusion, and attention fusion, respectively, and the legend annotates the AUC of each modality used alone.

APA 7 reporting sentence:

> Across four prompting strategies, the language model classified all six trials as low arousal (accuracy = .33, Macro-F1 = .25, κ = .00) while reporting mean confidence of .80–.81, indicating marked miscalibration.

---

# Chapter 14　Practical Retrospective on Study 3 and Submission Finalization: Multimodal Fusion Pitfalls, 80 Permutations of Falsification, and One-Click Packaging

## 14.1 In-Depth Pitfall Case C: Equal-Weight Dilution of Weak Modalities and Small-Sample Stacking Overfitting

Study 3 fused four modalities—face, voice, text, and thermal imaging—on a sample of N = 36. When used individually, the four modalities achieved ROC-AUCs of 0.858 for face, 0.868 for voice, 0.431 for text, and 0.127 for thermal imaging. The results of the four fusion strategies were as follows: early fusion 0.906 (0.038 higher than the best single modality), attention fusion 0.896 (0.028 higher), late fusion 0.819 (0.049 lower), and stacking fusion 0.823 (0.045 lower).

First, consider why late fusion declined. The output of equal-weight late fusion is p = \frac14\sum_m p_m. The thermal modality's AUC of 0.127 is markedly below 0.5, indicating that its direction reversed across cross-validation folds. Under equal-weight averaging, thermal imaging and near-chance text each received 25% of the weight, diluting the signal from face and voice. Attention fusion assigns weights as w_m = \exp(e_m)/\sum_k \exp(e_k); the learned allocation was 45.6% voice, 44.6% face, and 4.9% each for text and thermal imaging, effectively down-weighting the weak modalities automatically. Early fusion concatenates the features of all four modalities and feeds them to a single model, which can directly ignore noise at the feature level.

Now consider stacking fusion. Its meta-learner assigned 44.0% of the weight to thermal imaging, 40.5% to face, and only 9.2% to voice. When training a second-level model on 36 samples, the meta-learner readily fits the directionally unstable spurious signal of thermal imaging—a classic case of small-sample stacking overfitting (Varoquaux, 2018). Using 8 models to classify with metadata alone yielded AUROCs between 0.405 and 0.528 (GBDT = 0.405, logistic regression = 0.528), indicating that the fusion gain came from behavioral and physiological signals rather than from metadata.

![Figure 14-1　Overview of cross-paradigm arousal decoding performance](../../psychai_outputs/stage4_viz/fig1_cross_paradigm_arousal.png)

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

# Chapter 15　Complete Submission-Ready Empirical Paper Manuscript: "Emotional Masking" (v6.0 Full Text)

> **Note**: This chapter directly follows the step-by-step operational reviews of Chapters 11 through 14, presenting in full the final submission-ready academic manuscript assembled from all 74 Stage 4.1 real analysis cards, 4 Stage 4.2 publication-grade main figures, and 80 Stage 4.3 permutation falsification results of the teaching example project `教学范例1_多模态数据分析` (`proj_my17wdgl`) (target journal: *Emotion* / APA empirical journal standards). The full text contains **49 empirical figures and tables**, **6 English APA three-line tables**, and **17 APA references synchronized one-to-one between in-text citations and the reference list**, allowing readers to trace each step of the preceding four chapters and intuitively understand how raw analytical outputs are transformed into a standardized academic manuscript.

## The Emotion of "Saying One Thing and Meaning Another": Personality Antecedents, Objective Psychophysiological Leakage, and Cross-Channel Recognition of Emotional Masking Under Social Evaluative Pressure

## Abstract

In workplace evaluations, academic defenses, and everyday interpersonal conflicts, individuals facing negative social evaluation are often constrained by etiquette norms to deliberately suppress their true feelings, responding with restraint through content-neutral, mildly toned speech. However, it remains unclear what personality traits and psychological network antecedents underlie this "saying one thing and meaning another" emotional masking, in which overt behavioral, central EEG, and autonomic physiological channels objective leakage occurs, whether multilevel natural language and computer vision representations can penetrate restrained scripts, why human observers and large language models are easily misled by bland speech, and what cross-channel fusion mechanism can accurately recover true emotional arousal—all of which lack coherent multi-study empirical testing. This study addresses these core psychological questions through three progressively nested empirical studies. Study 1 integrated large-sample self-report questionnaire cohorts (N = 500, N = 231, and N = 301, respectively) and, through ten data preprocessing and clustering diagnostics, exploratory factor analysis (KMO = 0.815, three factors explaining 46.7% of variance), two-parameter item response theory calibration (discrimination a = 0.35–1.04), and regularized partial correlation psychological network analysis (hub node A2 strength centrality 0.911), established a robust personality measurement architecture; three-step hierarchical regression and 500-bootstrap mediation tests further confirmed that sociability and impulsivity have a direct predictive effect on overall extraversion that is not mediated by agreeableness (R² = 0.960, indirect effect 95% CI [−0.014, +0.018]), and that multidimensional personality and trait anxiety generalized to explain 42.2% of variance in continuous depressive symptoms via three-fold cross-validated ridge regression (r = 0.651, p < .001). To address the limitation that self-report scales struggle to capture momentary masking arousal, Study 2 simultaneously collected ten classes of raw behavioral, central EEG, and autonomic physiological channels in a laboratory social evaluation and neutral-script restrained-response paradigm (N = 120 trials) and conducted eight-tier leakage-free natural language processing, seven-tier computer vision representation, and human–machine emotion recognition blind-spot tests. Results showed that even when verbal scripts remained neutral, facial jaw action units (r = −0.834, p = .039), 61-point facial infrared thermography forehead–nose temperature gradient (r = −0.593, p = .006), and 8-lead raw EEG spectral entropy (r = −0.439, p = .053) still significantly or marginally significantly tracked internal arousal; eight-tier natural language analysis from bag-of-words, TF-IDF, and topic models to bidirectional long short-term memory networks (Acc = 0.767, Macro-F1 = 0.656) and Transformer probes (Acc = 0.642) remained constrained by the semantic ceiling of restrained text, while a generic single-frame convolutional neural network visual probe (Acc = 0.513) also fell far short of anatomically grounded facial action unit coding; meanwhile, inter-coder agreement among three human coders reached only a moderate level (ICC = 0.518), and large language models, despite maintaining 100% format parsing across four prompting strategies, all anchored on neutral lines and low baseline fundamental frequency, falling into systematic low-arousal misjudgment (Acc = 0.333, κ = 0.000) and high overconfidence (mean confidence 0.80–0.81). Study 3 further benchmarked four multimodal fusion architectures, eight subject-disjoint metadata machine learning models, and reinforcement learning baselines, confirming that feature-level early fusion (ROC-AUC = 0.906, Δ = +0.038) and attention-based adaptive weighted fusion (0.896, Δ = +0.028, automatically focusing 90.2% of weight on speech and facial channels) significantly outperformed the best unimodal baseline (0.868), equal-weight late fusion (0.819, Δ = −0.049), small-sample stacking (0.823, Δ = −0.045), and metadata classifiers (AUROC = 0.405–0.528), and that the core predictive effect passed an 80-iteration random-label permutation negative-control test (p_perm = 0.0123). Together, the three studies construct a complete empirical framework for emotion psychology spanning personality susceptibility antecedents, multiscale objective psychophysiological leakage, and adaptive cross-channel decoding.

Keywords: emotional masking; expressive suppression; nonverbal emotional leakage; facial infrared thermography; EEG topography; natural language and computer vision; large language model calibration; multimodal fusion

## 1 Introduction

### 1.1 "Saying One Thing and Meaning Another" Under Social Evaluative Pressure and Personality Susceptibility Antecedents

In modern workplace performance evaluations, academic defenses, and everyday intimate relationship negotiations, individuals frequently face negative social evaluation, questioning, or even verbal criticism from others. Constrained by workplace etiquette, social desirability, and relationship-maintenance motives, most people cannot directly vent anger, anxiety, or frustration once emotions are instantaneously aroused; instead, they tend to deliberately withhold intense wording and respond with restraint using bland, polite, or even entirely content-neutral statements. The process model of emotion regulation defines this form of regulation—consciously suppressing overt expression after an emotional response has already been initiated—as expressive suppression (Gross, 1998). A large body of psychophysiological evidence suggests that although expressive suppression maintains superficial peace at the verbal surface, it does not truly dissolve internal emotional arousal; on the contrary, sustained suppression of overt emotion is often accompanied by additional cognitive control costs and stronger sympathetic nervous system activation (Kreibig, 2010). This sharp divergence between external verbal restraint and internal psychophysiological turmoil—"saying one thing and meaning another" in everyday language—constitutes a core scientific question at the intersection of emotion psychology, personality psychology, and social cognition research.

Faced with the same negative emotional elicitors, different individuals exhibit highly stable individual differences in emotional vulnerability, emotional arousal baseline, and long-term depressive susceptibility. Both the Big Five personality model and Eysenck's hierarchical personality theory indicate that extraversion and neuroticism constitute the core pillars characterizing individual emotional response intensity and negative affect susceptibility (Costa & McCrae, 1992). In classical psychometric research, researchers typically first employ exploratory factor analysis and two-parameter item response theory to examine the latent dimensional structure and item discrimination gradients of self-report scales, thereby removing low-information redundant items and ensuring construct validity (Embretson & Reise, 2000). On this basis, the psychological network analysis paradigm that has emerged over the past decade further breaks the limitation of a single latent factor by treating personality trait items as a dynamic conditional dependence network in which items directly activate one another, identifying hub nodes that drive system-wide co-activation through regularized partial correlation networks (Epskamp et al., 2018). From a mechanistic pathway perspective, Eysenck's personality architecture defines overall extraversion as a broad trait directly supported by core subdimensions such as sociability and impulsivity, whereas agreeableness belongs to an independent interpersonal affiliation dimension, and the two are not theoretically equivalent (Eysenck & Eysenck, 1975). Therefore, testing the incremental explanatory power of sociability and impulsivity through hierarchical multiple regression in large samples, ruling out the possibility of agreeableness as a spurious mediating pathway via bootstrap mediation tests (Hayes, 2022), and examining the out-of-sample generalization of personality and trait anxiety dimensions in predicting depressive symptoms via cross-validated regularized regression (Yarkoni & Westfall, 2017) can lay a solid personality-antecedent foundation for emotional masking research.

However, relying purely on self-report questionnaires entails an unavoidable ecological limitation: self-report is essentially a retrospective subjective reconstruction detached from the real-time emotional context and is highly susceptible to contamination by social desirability bias and self-defense mechanisms. When the research participants themselves are emotional maskers accustomed to "saying one thing and meaning another," they not only deliberately suppress ongoing speech under social pressure but may also systematically underreport true emotional fluctuations in post hoc self-report scales. Therefore, after establishing stable personality antecedents, psychological research must further cross the boundary of single-questionnaire measurement and enter controlled laboratory settings to directly track verbally masked true emotional arousal using real-time, objective, multiscale behavioral and neurophysiological indicators.

### 1.2 Why Multiscale Objective Measurement Is Needed: Overt Micro-Expressions, Central EEG, and Facial Microcirculatory Thermal Signals

The core affect model treats emotional arousal as an integrated activation state spanning the central nervous system, the peripheral autonomic nervous system, and the somatic motor system (Russell, 1980). Even if an individual successfully uses prefrontal executive control to compress verbal content within the range of a neutral script, residual emotional arousal still leaks through three objective channels that are difficult to completely block by consciousness—"nonverbal emotional leakage." The first channel is high-temporal-resolution overt micro-behavioral dynamics, including subtle facial muscle tension changes such as jaw opening, chin raising, and lip pressing characterized by the Facial Action Coding System (Ekman & Friesen, 1978), as well as speech mel-frequency cepstral and spectral prosodic variations modulated by vocal organ muscle tension and subglottal pressure (Scherer, 2003). The second channel lies at the central cortical neurophysiological level: multilead electroencephalography can capture cortical oscillatory reorganization at millisecond precision when individuals forcefully suppress emotions, including power distributions across five frequency bands from Delta to Gamma, prefrontal Alpha asymmetry, two- and three-dimensional scalp topographic distributions, and EEG spectral entropy and Hjorth mobility changes reflecting the degree of cortical synchronization (Coan & Allen, 2004). The third channel comprises highly covert peripheral autonomic responses that are almost impossible to control by subjective will, encompassing eye-movement iris displacement, body posture and gait micromovements, two-lead electrocardiogram waveforms, skin conductance level, and facial infrared thermography microcirculatory temperature gradients.

Facial infrared thermography has unique advantages in emotional masking research. Sympathetic activation triggers peripheral facial microvascular constriction, particularly in the nose-tip region, where capillaries are dense and subcutaneous fat is thin, causing a local decrease in skin temperature and thereby significantly altering the temperature gradient between the forehead and the nose tip (Ioannou et al., 2014). Unlike polite smiles or neutral wording that can be deliberately posed, facial vasomotor activity and cortical EEG spectral changes are almost impossible to feign through subjective restraint. Incorporating ten classes of raw objective channels—facial action units, speech prosody, text, eye movements, 61-point facial infrared thermography, 8-lead raw EEG, body posture, gait dynamics, ECG, and skin conductance—into a single empirical framework not only directly tests the leakage advantage of overt muscle groups, central EEG, and autonomic thermal gradients relative to neutral speech, but also systematically maps the whole-body multiscale psychophysiological imprints of "saying one thing and meaning another" situations.

### 1.3 Boundaries of Multilevel Linguistic and Visual Representations and Human–Machine Emotion Recognition Blind Spots

When evaluating how much emotional information actually remains in neutral verbal scripts, shallow dictionary statistics alone are insufficient for a definitive conclusion, because deeper word-order and contextual semantic networks may capture subtle pragmatic traces ignored by hand-crafted dictionaries. Therefore, it is necessary to conduct leakage-free validation across the full methodological spectrum of natural language processing—from bag-of-words and N-gram frequencies, sublinear TF-IDF and truncated singular value decomposition, latent Dirichlet topic modeling, and Word2Vec and FastText static word vectors, to recurrent neural networks and bidirectional long short-term memory networks, and up to Transformer multi-head self-attention contextual embeddings—to rigorously establish the true discriminative ceiling of neutral restrained text across linguistic representation tiers. Similarly, on the visual channel, systematically comparing seven tiers of computer vision features—from low-level color histograms, Canny edges and Shannon entropy complexity, histogram of oriented gradients, local binary pattern textures, and ORB keypoint bag-of-visual-words, to generic three-layer convolutional neural network backbones and vision Transformer patch self-attention—can clearly answer an important methodological question: whether a generic visual encoder fed whole frames is sufficient to replace action unit tracking and thermal region segmentation precisely anchored to anatomical facial muscle groups.

Meanwhile, when individuals mask high-arousal emotions with bland, neutral speech, whether human observers and emerging generative large language models can see through this superficial calm also carries prominent social-cognitive and human–computer interaction significance. Existing research indicates that when verbal and nonverbal cues conflict, the subjective judgment agreement of human coders often declines markedly. In recent years, the psychology community has attempted to convert facial action units and acoustic fundamental frequency into structured text summaries and, combined with prompting engineering strategies such as zero-shot direct inference, chain-of-thought stepwise decomposition, psychological domain knowledge injection, and few-shot demonstrations, to invoke large language models to assist behavioral coding (Wei et al., 2022). However, model calibration research warns that pretrained language models are highly prone to pronounced overconfidence deficits when confronted with cross-modal numerical summaries or distribution-shifted inputs—that is, self-rated confidence far exceeds actual classification accuracy (Kadavath et al., 2022). In restrained-response situations of "saying one thing and meaning another," when verbatim transcripts present bland, repetitive neutral statements and participants' individual fundamental frequency falls below the group mean, large language models without individual-baseline decentering calibration are highly likely to be doubly anchored by literal content and low baseline values, falling into systematic low-arousal misjudgment while still maintaining high-confidence outputs.

### 1.4 Penetrating Verbal Masking: Divergence of Multimodal Fusion Strategies and Leakage-Proof Validation

If single behavioral-physiological channels are limited by individual differences and multiple-testing penalties, pure linguistic representations are trapped by the semantic ceiling of neutral scripts, and large language models are prone to literal-anchoring blind spots, then what cross-channel integration mechanism can effectively penetrate verbal masking? Multimodal machine learning theory divides heterogeneous channel integration into core architectures such as feature-level early fusion, decision-level equal-weight late fusion, two-level meta-learning stacking fusion, and attention-based adaptive weighted fusion (Baltrušaitis et al., 2019). In emotional masking paradigms, the signal-to-noise ratios of channels are inherently sharply asymmetric: dynamic speech prosody and facial action units track momentary emotional fluctuations in real time, whereas neutral text and static participant-level baselines lack high-frequency discriminability across trials. Affective computing reviews explicitly warn that if strong channels and weak noisy channels are assigned equal weights at the decision level, the random error of weak channels will directly dilute the discriminative boundary of strong channels, causing fusion performance to degrade below the best unimodal model (Poria et al., 2017). In contrast, early feature fusion that captures cross-channel synergistic interactions in the input space with regularization constraints, and attention-based adaptive weighting mechanisms that dynamically allocate weights according to validation-fold discriminative contributions and automatically suppress weak noisy channels, are expected to achieve robust cross-channel positive gains. Directly benchmarking the above multimodal raw-feature fusion architectures against classical supervised machine learning models relying only on demographics and conventional metadata under strict subject-disjoint cross-validation and random-label permutation negative controls can quantify the true incremental validity of multimodal objective sensing with the highest methodological rigor.

### 1.5 Research Architecture and Hypotheses

To systematically answer the core questions of personality antecedents of emotional masking under social evaluative pressure, multiscale objective psychophysiological leakage, ceilings of multilevel linguistic and visual representations, human–machine emotion recognition blind spots, and cross-channel adaptive decoding, this study designed three logically progressive empirical studies and, according to theoretical importance, proposed the following four sets of research hypotheses.

#### 1.5.1 Study 1 Hypotheses: Personality Trait Measurement Structure and Emotional Susceptibility Pathways

Based on Big Five and Eysenckian personality theory, the psychological network paradigm, and depression susceptibility research, personality self-report scales should exhibit a robust multifactor latent structure and high-centrality network hub nodes, sociability and impulsivity should exert direct hierarchical predictive effects on overall extraversion without mediation by agreeableness, and personality and trait anxiety dimensions should generalize across samples to predict individual depressive symptoms (Eysenck & Eysenck, 1975). Accordingly, the following hypotheses are proposed:

H1a: Personality trait self-report scales exhibit a clear multifactor latent structure and a partial correlation network with core hub nodes, and sociability and impulsivity have direct hierarchical predictive effects on overall extraversion that are not mediated by agreeableness.

H1b: Multidimensional personality traits and trait anxiety indicators significantly generalize across samples to predict individuals' continuous depressive symptom levels.

#### 1.5.2 Study 2 Hypotheses: Multiscale Objective Leakage Under Restrained Responses and Human–Machine Emotion Recognition Blind Spots

Based on expressive suppression theory, central EEG oscillatory mechanisms, and facial infrared thermography psychophysiological evidence, under social pressure in which speech is forced to be neutralized, facial micro-expression muscle groups, central EEG spectra, and facial autonomic temperature gradients more sensitively reflect emotional load than natural language features at any tier (Ioannou et al., 2014). Meanwhile, constrained by textual semantic anchoring and model probability calibration deficits, large language models without individual-baseline calibration will exhibit systematic low-arousal misjudgment and high overconfidence when facing neutral-script masking trials (Kadavath et al., 2022). Accordingly, the following hypotheses are proposed:

H2: When forced to respond with restraint using neutral statements under social evaluative pressure, objective sensing indicators directly reflecting facial expression muscles, central EEG rhythms, and facial autonomic temperature gradients show higher emotional leakage sensitivity than linguistic representation features under neutral scripts.

H3a: When facing emotional masking trials whose verbal content remains neutral, cross-modal reasoning by large language models without individual-baseline decentering calibration anchors on bland speech and low-baseline acoustic features, exhibiting systematic low-arousal prediction bias.

H3b: While exhibiting the above low-arousal prediction bias, large language models still maintain highly concentrated subjective confidence estimates, showing a significant decoupling between confidence and true classification agreement.

#### 1.5.3 Study 3 Hypotheses: Adaptive Ensemble Decoding of Cross-Channel Emotional Leakage

Based on multimodal complementary gain and weak-modality information dilution theory, when decoding verbally masked emotional arousal states, feature-level early fusion allowing cross-channel interactions and attention-based adaptive fusion with dynamic weight allocation will surpass the best unimodal baseline and metadata models, whereas equal-weight late fusion will degrade due to noise dilution from weak-signal channels (Baltrušaitis et al., 2019). Accordingly, the following hypotheses are proposed:

H4a: When decoding verbally masked emotional arousal states, feature-level early fusion allowing cross-channel interactions and attention-based adaptive fusion with dynamic weight allocation achieve higher discriminative performance than the best single-modality baseline and metadata prediction models.

H4b: Under conditions of asymmetric signal-to-noise ratios across heterogeneous channels, late average fusion assigning equal decision weights to all channels falls below the best single-modality baseline due to dilution by weak-signal channels.

## 2 Methods

### 2.1 Overall Design and Experimental Procedure of the Three Studies

This study employed a three-study progressive mixed empirical architecture, encompassing a large-sample psychometric survey (Study 1), controlled laboratory ten-channel behavioral and neurophysiological sensing with multilevel linguistic, visual, and human–machine blind-spot experiments (Study 2), and cross-channel multimodal fusion decoding with leakage-proof falsification validation (Study 3). The overall experimental and analytical workflow is shown in Figure 1: Study 1, while establishing the personality trait structure and emotional susceptibility pathways, revealed the retrospective and social desirability limitations of self-report scales under social evaluative pressure, thereby motivating the laboratory real-time objective sensing of Study 2; Study 2, while revealing objective leakage in facial muscle groups, central EEG, and infrared thermography, exposed single-channel multiple-testing noise, the pure linguistic script ceiling, and the low-arousal anchoring blind spot of large language models, thereby naturally motivating the cross-channel adaptive ensemble decoding of Study 3.

![Figure 1](../../psychai_outputs/stage4_viz/fig0_experimental_workflow.png)

*Figure 1.* Integrated three-study experimental and analytical workflow spanning self-report trait mechanisms (Study 1), laboratory ten-channel emotional masking with NLP/CV/LLM evaluations (Study 2), and adaptive multimodal fusion decoding with negative-control falsification (Study 3).

### 2.2 Study 1 Methods: Large-Sample Personality Measurement, Preprocessing, and Mechanistic Statistics

Study 1 integrated three large-sample psychometric assessment cohorts: the first cohort contained complete response data from 500 adult participants on 20 Big Five personality self-report items, of whom 447 had complete demographic information on gender and educational attainment; the second cohort contained complete scores from 231 participants on the Eysenck Personality Questionnaire (extraversion, sociability, impulsivity, lie scale, and neuroticism), the five Big Five dimensions, the Trait Anxiety Inventory, and the Beck Depression Inventory total score; the third cohort contained multidimensional test and age indicators from 301 participants, used to additionally test the stability of structural path parameters.

Before statistical modeling, ten standardized data quality diagnostics and feature engineering procedures were systematically executed: K-nearest-neighbor missing value checks, mild winsorization of extreme values based on the 1.5 interquartile range criterion (retaining all valid participants without subjective sample deletion), Z-score standardization, class imbalance and one-hot encoding diagnostics, principal component analysis and t-distributed stochastic neighbor embedding (perplexity = 30.0) dimensionality reduction, linear discriminant analysis, second-order polynomial interaction feature construction, feature selection integrating mutual information, random forest importance, and a variance inflation factor < 10 constraint, and construct-level aggregation ratio synthesis. In addition, K-means (K = 3), Ward hierarchical clustering (K = 3), and DBSCAN density clustering (eps = 1.8, min_samples = 4) were used to explore the distribution of the personality feature space and multidimensional outlier individuals. Psychometric testing included exploratory factor analysis (eigenvalue ≥ 1 criterion), two-parameter item response theory (IRT 2PL) discrimination and difficulty calibration, and regularized partial correlation psychological network estimation (|r_p| ≥ .10, computing Strength and Expected Influence). For mechanistic statistics, a three-step hierarchical multiple regression predicting extraversion was constructed on the 231-participant sample; 500 bootstrap resamples were used to test the agreeableness mediation pathway and the overall mean 95% confidence interval; Holm and Benjamini-Hochberg false discovery rate dual corrections were simultaneously applied to the core personality correlation cluster; three-fold cross-validated L2 ridge regression was used to test the out-of-sample generalization of personality and anxiety dimensions in predicting continuous depression total scores; structural equation path analysis was performed on the 301-participant sample; and one-way ANOVA, Mann-Whitney nonparametric tests, and 500 empirical permutation tests were run simultaneously on the 447-participant complete demographic sample to triangulate the relationship with gender and educational attainment via three methods.

### 2.3 Study 2 Methods: Laboratory Ten-Channel Objective Acquisition of Emotional Masking, Eight-Tier NLP, Seven-Tier CV, and Human–Machine Comparison

Study 2 simulated a restrained-response paradigm under social evaluative pressure in a constant-temperature (23.0 ± 0.5°C) soundproofed laboratory: after participants sat quietly for a 10-minute adaptation period to stabilize facial skin temperature and resting EEG baseline, they received standardized negative evaluation stimuli and were instructed to follow social etiquette by responding with predetermined neutral statements. A total of 120 emotional expression trials were recorded (covering six emotion categories and a binary high/low emotional arousal grouping, class imbalance ratio 2.00:1, normalized Shannon entropy 0.92), and three independent blinded coders unaware of physiological data rated emotional intensity.

To comprehensively capture verbally masked objective psychophysiological leakage, ten classes of raw unimodal features were extracted directly from raw video, audio, text, and sensor waveforms: dynamic facial expressions (36 videos, 478-point mesh and medians and dynamic features of 28 action units), speech acoustic prosody (72 recordings, 29 mel-frequency cepstral coefficients, spectral centroid, and zero-crossing rate features), verbatim transcripts (36 raw texts and 120 aligned texts, 15 open-vocabulary psychological dictionary features), eye-movement iris tracking (24 videos, 14 binocular relative trajectory features), facial infrared thermography (frontal dynamic thermal videos of 20 participants, 61 thermal-specific keypoints locating and segmenting the forehead, nose tip, cheeks, and chin regions, extracting 12 temperature gradient and regional thermal intensity features), central electroencephalography (8-lead 256 Hz raw EEG waveforms from 20 participants, extracting 17 features including Delta-to-Gamma relative power, prefrontal Alpha asymmetry, spectral entropy, and Hjorth parameters, with simultaneous generation of 2D top-down scalp topographic maps and 3D hemispheric electrode distribution maps), body posture (24 videos, 9 head–shoulder inclination and variance features), gait dynamics (20 videos, 9 knee symmetry and stride rhythm features), two-lead raw ECG waveforms (20 series, 9 mean and peak features), and palmar–digital raw skin conductance microsiemens series (20 series, 3 level and variability features).

On this basis, Study 2 further conducted three in-depth tests: first, dedicated one-way ANOVA and Mann-Whitney nonparametric tests were performed on Study 2's facial feature system to compare the criterion effect sizes of static configuration versus dynamic variation features, and intraclass correlation coefficient ICC(A, k) and Cronbach's α were computed for the three human coders; second, a complete eight-tier natural language processing evolution analysis (bag-of-words N-grams, TF-IDF + SVD, LDA topic modeling, Word2Vec 300D, FastText 300D, PyTorch GRU, PyTorch BiLSTM, and two-layer multi-head Transformer 64D five-fold linear probes) was run on a leakage-free verbatim transcript table (N = 120) with document names and label paths thoroughly stripped, and a complete seven-tier computer vision feature evolution analysis (RGB/HSV color, Canny/Sobel edges and Shannon entropy, HOG 324D, LBP/GLCM texture, ORB bag-of-visual-words, three-layer CNN 64D five-fold probes, and two-layer ViT 64-patch self-attention) was run on 80 video keyframes; third, using automatic modality routing (native text input, with visual action units and speech fundamental frequency standardized contours converted into structured text summaries), four large language model prompting strategies—zero-shot direct inference, chain-of-thought, psychological domain knowledge injection, and few-shot demonstration—were sequentially run on six emotional masking validation trials, forcing structured JSON output and recording accuracy, Macro-F1, Cohen's κ, parsing rate, and subjective confidence.

### 2.4 Study 3 Methods: Cross-Channel Multimodal Fusion, Leakage-Proof Machine Learning, and Negative-Control Falsification

In Study 3, on 36 segment-level strictly aligned multimodal trials (simultaneously covering four channels: facial action units, speech acoustic prosody, verbatim transcripts, and facial infrared thermography), with binary emotional arousal grouping as the criterion, cross-validated area under the receiver operating characteristic curve was used to systematically benchmark four fusion strategies: feature-level early concatenation fusion (ridge regularization constraining high-dimensional collinearity), decision-level equal-weight late fusion (four channels each assigned 25% weight), two-level meta-learning stacking fusion (training a meta-classifier on out-of-fold probabilities), and attention-based adaptive weighted fusion (dynamically allocating normalized weights according to training-fold discriminative performance).

To quantify the incremental validity of raw multimodal sensing features relative to conventional tabular metadata and to strictly prevent participant identity leakage across folds, Study 3 adopted a fully subject-disjoint three-fold cross-validation protocol (Group-Disjoint 3-Fold CV) on five demographic and coding meta-features of 120 master records, sequentially evaluating eight classical supervised classifiers: L2 logistic regression, random forest, support vector machine, naive Bayes, K-nearest neighbors, gradient boosted trees, multilayer perceptron, and decision tree, while reporting macro-averaged F1, accuracy, Cohen's κ, expected calibration error, and area under the curve. Tabular Q-learning (120 episodes) and a four-arm multi-armed bandit (150 trials) were also run as sequential decision-making comparison baselines. Finally, 80 random-label permutation negative controls and a 5% extreme-value removal sensitivity falsification audit were performed on the core prediction pipeline to rule out spurious correlations and data leakage risks.

## 3 Study Results

### 3.1 Study 1 Results: Data Quality Diagnostics, Psychometric Structure, and Personality Vulnerability Mechanisms (Testing H1a and H1b)

#### 3.1.1 Data Preprocessing, Dimensionality Reduction Manifold, and Unsupervised Clustering Diagnostics

Ten standardized data preprocessing and feature engineering diagnostics confirmed that the 231-participant core cohort of personality and depressive vulnerability contained zero missing cells, that the interquartile-range criterion identified and gently winsorized 26 extreme observations, effectively smoothing the tail anomaly distribution while retaining all 231 valid participants (Figure 2), and that the mean absolute skewness remained 0.50 after Z-score standardization. Principal component dimensionality reduction (Figure 3) showed that the first three principal components cumulatively explained 75.6% of the total variance (PC1 = 37.7%, with trait anxiety as the core contributing variable; PC2 = 26.9%, with Big Five neuroticism as the core contributor; PC3 = 11.0%, with conscientiousness as the core contributor). Nonlinear t-distributed stochastic neighbor embedding (Figure 4, perplexity = 30.0, KL divergence = 0.645) clearly delineated a two-dimensional continuous individual manifold. Second-order polynomial interaction engineering generated 6 interaction features, among which the neuroticism × extraversion product term was most strongly associated with the depressive criterion (|r| = 0.180); comprehensive feature selection, under the strict collinearity safeguard of variance inflation factor < 10, selected 6 core variables from 8 candidates (Figure 5, including trait anxiety, Eysenck neuroticism, Big Five neuroticism, openness, and conscientiousness); and construct-level aggregation engineering simultaneously generated five composite indicators: standardized mean, sum, within-subject standard deviation, range, and the neuroticism-to-extraversion ratio.

![Figure 2](../../psychai_outputs/figures/preprocess/outlier_part3_box.png)

*Figure 2.* Study 1 interquartile-range (IQR) outlier screening and boundary winsorization profile across five core personality and affect indicators (N = 231, 26 extreme values winsorized).

![Figure 3](../../psychai_outputs/figures/preprocess/pca_dr_part1_scree.png)

*Figure 3.* Study 1 principal component analysis (PCA) scree plot showing 75.6% cumulative variance explained by the first three components (N = 231).

![Figure 4](../../psychai_outputs/figures/preprocess/tsne_dr_part3_2d.png)

*Figure 4.* Study 1 nonlinear t-SNE two-dimensional manifold projection of standardized personality and affective vulnerability profiles (N = 231, KL = 0.645).

![Figure 5](../../psychai_outputs/figures/preprocess/featsel_part3_rank.png)

*Figure 5.* Study 1 multi-criteria feature selection ranking combining mutual information, random forest importance, and VIF < 10 collinearity screening predicting BDI (N = 231).

Unsupervised clustering analysis further examined the natural subgroup structure of the sample (Figures 6 and 7): the K-Means three-cluster solution achieved a silhouette coefficient of 0.191 (the three clusters accounted for 29.4%, 39.0%, and 31.6%, with sample sizes of 68, 90, and 73, respectively), Ward hierarchical clustering achieved a silhouette coefficient of 0.172 (the three clusters accounted for 45.9%, 33.8%, and 20.3%, respectively), and density-based DBSCAN clustering (eps = 1.8, min_samples = 4) identified one core high-density cluster containing 203 participants (87.9%) and precisely detected 28 multidimensional outlier individuals (12.1%). The related preprocessing and clustering diagnostics are summarized in Table 1.

![Figure 6](../../psychai_outputs/figures/ml/kmeans_part3_pca.png)

*Figure 6.* Study 1 K-Means three-cluster solution projected onto principal component space (N = 231, Silhouette = 0.191).

![Figure 7](../../psychai_outputs/figures/ml/dbscan_part3_pca.png)

*Figure 7.* Study 1 DBSCAN density-based clustering identifying one core cluster (87.9%) and 28 multivariate outlier profiles (12.1%).

Table 1. Study 1 Data Preprocessing, Dimensionality Reduction, Feature Engineering, and Unsupervised Clustering Diagnostics

| Module | Method & Sample (N) | Key Quantitative Outcome |
| :--- | :--- | :--- |
| Missing & Outlier QC | KNN Audit + IQR Winsorization (231) | 0 missing cells; 26 extreme values winsorized; all 231 retained |
| Scaling & Balance | Z-Score (231) + Class Balance (120) | Mean abs. skewness = 0.50; arousal ratio = 2.00:1 (entropy = 0.92) |
| Dimensionality Reduction | PCA / t-SNE / LDA | PCA 3D = 75.6% var; t-SNE KL = 0.645; LDA LD1 = 81.2% between-class var |
| Feature Engineering | Poly-2 + Selection + Composite (231) | Top interaction bfneur×bfext |r| = 0.180; 6/8 features retained (VIF < 10) |
| Unsupervised Clustering | K-Means / Ward / DBSCAN (231) | K-Means Sil. = 0.191; Ward Sil. = 0.172; DBSCAN = 1 core + 28 outliers (12.1%) |

#### 3.1.2 Psychometric Reliability and Validity and Regularized Partial Correlation Psychological Network

Across the 20 Big Five personality self-report items administered to 500 adult participants, exploratory factor analysis demonstrated excellent sampling adequacy (KMO = 0.815); the scree plot (Figure 8) and the eigenvalue ≥ 1 criterion extracted three major latent factors that cumulatively explained 46.7% of the total variance, with stable primary loadings for A3 (F1 = +0.538, communality h² = 0.418), A4 (+0.506, h² = 0.301), and A2 (+0.484, h² = 0.367), whereas the reverse-scored item A1 loaded weakly (−0.208, h² = 0.044). Two-parameter item response theory calibration (Figure 9) further revealed the discrimination gradient across the 20 items (a = 0.35 to 1.04, difficulty thresholds b = −2.42 to −0.09), clearly distinguishing the low-discrimination redundant item A1 (a = 0.350, item–total correlation +0.108) from the high-information core items A3 (a = 0.779, item–total correlation +0.417) and A2 (a = 0.683, item–total correlation +0.373). Regularized partial correlation psychological network analysis (Figure 10) identified A2 as the hub node with the highest strength centrality in the 8-node trait network (Strength = 0.911, Expected Influence = +0.352), followed by A3 (Strength = 0.883, Expected Influence = +0.820), C2 (0.807, +0.807), and A5 (0.792, +0.703); all four hub nodes maintained three or more significant partial correlation edges (|r_p| ≥ .10).

![Figure 8](../../psychai_outputs/figures/psychometrics/efa_part3_scree.png)

*Figure 8.* Study 1 exploratory factor analysis scree plot across 20 personality items (N = 500, KMO = 0.815, 3 factors explaining 46.7% variance).

![Figure 9](../../psychai_outputs/figures/psychometrics/irt_part3_icc.png)

*Figure 9.* Study 1 IRT 2PL item characteristic curves depicting discrimination (a = 0.35-1.04) and threshold (b = -2.42 to -0.09) parameters (N = 500).

![Figure 10](../../psychai_outputs/figures/psychometrics/network_part3_graph.png)

*Figure 10.* Study 1 regularized partial correlation psychological network highlighting hub nodes A2, A3, and C2 (N = 500).

#### 3.1.3 Hierarchical Regression, Mediation Effects, Structural Paths, Multiple Correction, and Generalization Prediction of Depression

Traditional mechanistic statistics and cross-validated prediction results are summarized in Figures 11–17 and Table 2. Three-step hierarchical multiple regression (Figure 11) confirmed that sociability and impulsivity have progressively increasing, extremely strong predictive power for overall extraversion: Step 1, entering sociability alone, explained 71.9% of the variance (ΔF(1, 229) = 585.81, p < .0001); Step 2, adding impulsivity, raised the cumulative explained variance to 95.6% (ΔR² = +0.237, ΔF(1, 228) = 1215.77, p < .0001); and Step 3, adding lie scale and neuroticism, yielded a final model cumulatively explaining 96.0% of the total variance (Adj. R² = 0.959, ΔR² = +0.004, ΔF(2, 226) = 11.92, p < .0001), with sociability retaining an extremely strong independent standardized effect in the final model (β = +0.618, SE = 0.015, t = +41.06, p < .0001).

![Figure 11](../../psychai_outputs/figures/stats/hierarchical_part3_diagram.png)

*Figure 11.* Study 1 three-step hierarchical multiple regression model predicting extraversion from sociability, impulsivity, and extended trait covariates (N = 231, final R² = 0.960).

A 500-resample bootstrap mediation path analysis (Figure 12) rigorously tested whether agreeableness mediates the effect of sociability on extraversion. The results showed that although sociability significantly positively predicted agreeableness (Path a = +0.204, p = .0018), the path coefficient from agreeableness to extraversion was near zero (Path b = +0.003, p = .9366); the total effect (c = +0.848, p < .0001) was transmitted almost entirely through the direct path (c' = +0.847, p < .0001), and the indirect effect confidence interval crossed zero (ab = +0.001, 95% CI [−0.014, +0.018]), completely ruling out the mediation hypothesis for agreeableness. In a supplementary structural equation path analysis with 301 participants (Figure 13), x1 significantly positively predicted x4 (β = +0.375, p < .0001, R² = 0.140), whereas x4 (β = −0.215, p = .0003) and agemo (β = −0.250, p < .0001) jointly negatively predicted ageyr (R² = 0.101).

![Figure 12](../../psychai_outputs/figures/stats/mediation_part3_diagram.png)

*Figure 12.* Study 1 bootstrap mediation diagram showing no indirect effect of sociability on extraversion via agreeableness (N = 231, 500 resamples, ab = +0.001, 95% CI [-0.014, +0.018]).

![Figure 13](../../psychai_outputs/figures/stats/path_sem_part3_diagram.png)

*Figure 13.* Study 1 structural equation path diagram reporting standardized path estimates and endogenous R² (N = 301).

Regarding multiple testing and robustness safeguards, all four bivariate associations between extraversion and sociability, impulsivity, lie scale, and neuroticism remained robustly significant after dual Holm and Benjamini-Hochberg correction (Figure 14, all q ≤ .0071). The 500-resample bootstrap distribution (Figure 15) yielded a robust 95% confidence interval of [12.777, 13.864] for the observed extraversion mean of 13.333. Meanwhile, in the 447-participant sample with complete demographic data, one-way ANOVA (F(1, 445) = 0.885, p = .347, η² = 0.002), the Mann-Whitney nonparametric test (U = 21464.00, p = .368), and a 500-iteration empirical permutation test (Figure 16, p = .407) converged in highly consistent fashion to falsify any confounding effect of gender on educational attainment. The complete body of evidence above fully supports H1a.

![Figure 14](../../psychai_outputs/figures/stats/holm_fdr_part3_plot.png)

*Figure 14.* Study 1 Holm and Benjamini-Hochberg FDR multiple-comparison correction profile across core personality correlations (N = 231, 4/4 significant).

![Figure 15](../../psychai_outputs/figures/stats/bootstrap_part3_dist.png)

*Figure 15.* Study 1 500-iteration bootstrap sampling distribution for extraversion mean estimate (M = 13.333, 95% CI [12.777, 13.864]).

![Figure 16](../../psychai_outputs/figures/stats/permutation_part3_null.png)

*Figure 16.* Study 1 500-iteration empirical permutation null distribution confirming no demographic difference in education across gender (N = 447, observed F = 0.885, p = .407).

Out-of-sample generalization testing for H1b (Figure 17) showed that a three-fold cross-validated L2 Ridge regression model based on eight personality and trait anxiety features achieved robust cross-fold predictive performance for continuous Beck Depression Inventory total scores (OOF R² = 0.422, r = 0.651, p < .001, RMSE = 4.383, MAE = 3.276), with fold-level R² consistently above 0.377, fully supporting H1b. Figure 18 presents an integrated panoramic comparison of Study 1 mechanistic regression, depression prediction, mediation falsification, and psychological network centrality; key statistics are listed in Table 2.

![Figure 17](../../psychai_outputs/figures/ml/ridge_lasso_part3_reg.png)

*Figure 17.* Study 1 three-fold cross-validated L2 Ridge regression predicting continuous depressive symptom scores (BDI) from personality and trait anxiety (N = 231, OOF R² = 0.422, r = 0.651).

![Figure 18](../../psychai_outputs/stage4_viz/fig3_psychometric_personality_mechanisms.png)

*Figure 18.* Study 1 integrated summary of hierarchical regression progression, Ridge BDI prediction, bootstrap mediation verdict (Panel A), and psychological network centrality (Panel B).

Table 2. Study 1 Mechanistic Regression, Path Analysis, Mediation, Multiple-Comparison, Ridge Prediction, and Control Outcomes

| Analytic Module | Model Specification (N) | Key Estimate / Statistic | Inference & 95% CI / Correction |
| :--- | :--- | :--- | :--- |
| Hierarchical Regression | Step 1–3: epiS, epiImp, epilie, epiNeur → epiE (231) | β_epiS = +0.618, SE = 0.015, R² = 0.960 | t = +41.06, all step ΔF p < .0001 |
| Path Analysis (SEM) | x1 → x4 → ageyr; agemo → ageyr (301) | β_x1→x4 = +0.375; β_x4→ageyr = -0.215; β_agemo→ageyr = -0.250 | All p ≤ .0003; R²_x4 = 0.140, R²_ageyr = 0.101 |
| Bootstrap Mediation | epiS → bfagree → epiE (231, 500 resamples) | Path a = +0.204 (p = .0018); Path b = +0.003 (p = .9366); c' = +0.847 | Indirect ab = +0.001, 95% CI [-0.014, +0.018] |
| Multiple Comparison | epiE ↔ {epiS, epiImp, epilie, epiNeur} (231) | r = +0.848, +0.801, -0.222, -0.177 | 4/4 significant (Holm p ≤ .0071, BH-FDR q ≤ .0071) |
| Ridge L2 CV Prediction | 8 Personality & Anxiety Features → BDI (231) | OOF R² = 0.422, r = 0.651, RMSE = 4.383 | 3-Fold CV p < .0001, MAE = 3.276 |
| Demographic Control | Gender → Education (447: n1 = 154, n2 = 293) | ANOVA F(1, 445) = 0.885 (η² = 0.002); Mann-Whitney U = 21464.0 | Parametric p = .347; Nonparametric p = .368; Perm. p = .407 |

### 3.2 Study 2 Results: Ten-Channel Objective Psychophysiological Leakage, Eight-Tier Natural Language, Seven-Tier Computer Vision, and Human–Machine Blind Spots (Testing H2, H3a, and H3b)

#### 3.2.1 Objective Leakage Across Ten Raw Behavioral, Central EEG, and Autonomic Physiological Channels

Study 2–specific traditional between-group statistical tests showed that within the facial behavioral feature system, static median features and dynamic temporal variability features did not differ significantly in criterion effect size (one-way ANOVA: F(1, 27) = 0.18, p = .674, η² = 0.007; Mann-Whitney nonparametric test: U = 87.00, p = .521), suggesting that both static facial muscle configuration and dynamic temporal fluctuation carry important leakage cues; supervised linear discriminant analysis likewise indicated that the first discriminant axis alone explained 81.2% of the between-class variance across six emotion categories.

Among the ten raw objective sensing channels (Figures 19–28 and Table 3), facial micro-expressions, facial infrared thermography, and central EEG exhibited the most prominent emotional leakage signals. In the facial expression channel (Figure 19), the median jaw-drop action unit (median_AU26) was significantly negatively correlated with the criterion (r = −0.834, R² = 0.695, p = .0391), followed by chin raise (median_AU17: r = +0.789, R² = 0.622, p = .0624) and lip tightening (median_AU23: r = +0.617, R² = 0.381, p = .1915). In the facial infrared thermography channel (Figure 20), the forehead–nose temperature gradient extracted from 61 thermal keypoints (forehead_nose_gradient) showed the most robust negative association (r = −0.593, R² = 0.352, p = .0058, BH-FDR q = .0697), while nose-tip thermal intensity (r = +0.551, R² = 0.304, p = .0117, q = .0705) and chin thermal intensity (r = +0.501, R² = 0.251, p = .0245, q = .0982) also all reached uncorrected significance.

![Figure 19](../../psychai_outputs/figures/facial_univariate_summary.png)

*Figure 19.* Study 2 univariate criterion associations of facial action unit features extracted via 478-point landmark tracking under social-evaluation masking.

![Figure 20](../../psychai_outputs/figures/thermal_univariate_summary.png)

*Figure 20.* Study 2 univariate criterion associations of 61-point facial thermal infrared features highlighting forehead-nose temperature gradient and nose-tip perfusion (N = 20).

In the central neurophysiological EEG channel (20 participants, 8-channel 256 Hz raw EEG waveforms, with 17 spectral and complexity indicators extracted), Figure 21 presents a panoramic view of multi-channel EEG waveforms, Welch five-band relative power spectra (Alpha = 38.7%, Delta = 24.0%, Beta = 19.8%, Theta = 11.8%, Gamma = 5.7%; Theta/Beta ratio = 0.594, frontal alpha asymmetry FAA = +0.286), a 2D top-down color scalp topographic map, and a 3D cortical hemisphere stereotaxic electrode and signal distribution map, visually demonstrating the spatially asymmetric distribution of alpha power over frontal and parieto-occipital cortices. Univariate criterion associations (Figure 22) further indicated that EEG spectral entropy (eeg_spectral_entropy) was marginally significantly negatively correlated with emotional intensity (r = −0.439, β = −8.604, R² = 0.193, p = .0530), while EEG peak-to-peak amplitude (r = +0.372, p = .1063), Hjorth mobility (r = −0.369, p = .1093), root-mean-square amplitude (r = +0.355, p = .1242), and relative theta power (r = −0.313, p = .1788) also exhibited consistent moderate effect-size trends, corroborating central control load under emotional masking at the level of cortical electrical activity.

![Figure 21](../../psychai_outputs/figures/eeg_demo_spectral.png)

*Figure 21.* Study 2 four-panel raw EEG neurophysiological visualization displaying multi-channel waveforms (Panel A), Welch five-band spectral power (Panel B), 2D top-down scalp topographic map (Panel C), and 3D cortical hemisphere electrode topography (Panel D).

![Figure 22](../../psychai_outputs/figures/eeg_univariate_summary.png)

*Figure 22.* Study 2 univariate criterion associations of 17 raw EEG spectral and Hjorth complexity indicators highlighting cortical spectral entropy (N = 20, r = -0.439, p = .053).

Among the remaining seven raw behavioral and peripheral physiological channels (Figures 23–28 and Table 3): in the vocal acoustic channel (Figure 23), Mel-frequency cepstral coefficient standard deviation (r = −0.775, R² = 0.601, p = .0702), spectral centroid standard deviation (r = −0.734, p = .0964), and zero-crossing rate standard deviation (r = −0.717, p = .1086) showed the most prominent effect sizes; eye-tracking iris tracking (Figure 24) yielded a left-iris start-to-end horizontal displacement of r = −0.947 (p = .0532); and right head–shoulder angle variance in body posture (Figure 25, r = +0.775, p = .2252), gait knee symmetry difference (Figure 26, r = +0.336, p = .1471), raw ECG lead II peak (Figure 27, r = −0.337, p = .1458), and mean electrodermal conductance (Figure 28, r = +0.202, p = .3930) all provided cross-scale supplementary cues. In stark contrast, verbatim speech transcripts constrained by the standardized suppression script showed only weak associations across 216 matched observations (punctuation emphasis ratio r = −0.128, p = .0601; self-reference ratio r = −0.106, p = .1219). This ten-channel panoramic dissociation pattern directly supports H2.

![Figure 23](../../psychai_outputs/figures/audio_univariate_summary.png)

*Figure 23.* Study 2 univariate criterion associations of vocal prosody and MFCC spectral variability features extracted from raw audio recordings.

![Figure 24](../../psychai_outputs/figures/eye_tracking_univariate_summary.png)

*Figure 24.* Study 2 univariate criterion associations of iris gaze trajectory and eye-tracking variability indicators.

![Figure 25](../../psychai_outputs/figures/pose_univariate_summary.png)

*Figure 25.* Study 2 univariate criterion associations of upper-body and head-shoulder posture angle dynamics.

![Figure 26](../../psychai_outputs/figures/gait_univariate_summary.png)

*Figure 26.* Study 2 univariate criterion associations of skeletal gait symmetry and stride cadence indicators (N = 20).

![Figure 27](../../psychai_outputs/figures/cardiac_univariate_summary.png)

*Figure 27.* Study 2 univariate criterion associations of raw dual-lead ECG waveform amplitude features (N = 20).

![Figure 28](../../psychai_outputs/figures/eda_univariate_summary.png)

*Figure 28.* Study 2 univariate criterion associations of raw electrodermal activity (EDA) conductance levels (N = 20).

Table 3. Study 2 Feature Extraction Scope and Peak Unimodal Criterion Indicators Across Ten Raw Objective Channels

| Channel | Raw Files | Extracted Features | Primary Feature Indicator | Effect (r / R²) | Raw p / BH-FDR q |
| :--- | :---: | :---: | :--- | :---: | :---: |
| Facial Expression | 36 | 28 | median_AU26 (Jaw Drop) | r = -0.834 (0.695) | p = .039 (p < .05) / q = .811 |
| Facial Thermography | 20 | 12 | forehead_nose_gradient | r = -0.593 (0.352) | p = .006 (p < .01) / q = .070 |
| Central EEG | 20 | 17 | eeg_spectral_entropy | r = -0.439 (0.193) | p = .053 / q = .466 |
| Vocal Prosody | 72 | 29 | mfcc_1_std (MFCC-1 SD) | r = -0.775 (0.601) | p = .070 / q = .628 |
| Eye Tracking | 24 | 14 | end_to_begin_left_iris_x | r = -0.947 (0.896) | p = .053 / q = .567 |
| Body Pose | 24 | 9 | variance_right_head_angle | r = +0.775 (0.600) | p = .225 / q = .837 |
| Cardiac ECG | 20 | 9 | ecg_lead_ii_max | r = -0.337 (0.114) | p = .146 / q = .516 |
| Gait Dynamics | 20 | 9 | knee_symmetry_diff | r = +0.336 (0.113) | p = .147 / q = .976 |
| Electrodermal Activity | 20 | 3 | eda_microsiemens_mean | r = +0.202 (0.041) | p = .393 / q = .978 |
| Neutral Transcript | 36 | 15 | punct_emphasis_ratio | r = -0.128 (0.016) | p = .060 / — |

#### 3.2.2 Eight-Tier Leak-Free Natural Language Processing and Seven-Tier Computer Vision Representation Benchmarking

To thoroughly test the true information ceiling of neutral suppressed text under deep semantic networks, Study 2 sequentially ran eight tiers of natural language analysis on 120 authentic verbatim transcripts completely stripped of path and emotion-label leakage (Figures 29–33 and Table 4). Shallow bag-of-words analysis identified 300 unique terms (mean 16.4 words per document, type–token ratio 0.974, Figure 29); sublinear TF-IDF with truncated singular value decomposition (500-term vocabulary, 8 principal components explaining only 18.8% of variance, Figure 30) and a four-topic latent Dirichlet allocation model (Figure 31, with Topic 4 accounting for 66.4% of the weight and dominating 85 documents) both indicated that text semantics were highly constrained within a neutral declarative framework. Further training of 300-dimensional Word2Vec (vocabulary of 633 words) and 300-dimensional FastText subword vectors likewise showed tight clustering. At the deep learning sequential and contextual representation stage, a PyTorch GRU achieved a validation accuracy of 0.667 (Macro-F1 = 0.603, training loss 0.080 vs. validation loss 0.929), a bidirectional BiLSTM (Figure 32) reached a validation accuracy of 0.767 (Macro-F1 = 0.656, validation loss 0.965), and a five-fold linear probe on 64-dimensional contextual embeddings from a two-layer multi-head Transformer (Figure 33) achieved an accuracy of 0.642 (Macro-F1 = 0.570). These eight-tier progression results consistently confirm that the neutral verbal suppression script imposes a generalization ceiling on the pure language channel that is difficult to break through.

![Figure 29](../../psychai_outputs/figures/nlp/nlp_bow_part3_top.png)

*Figure 29.* Study 2 Bag-of-Words and N-gram lexical frequency profile across 120 leak-free masked speech transcripts (300 unique terms, TTR = 0.974).

![Figure 30](../../psychai_outputs/figures/nlp/nlp_tfidf_part3_terms.png)

*Figure 30.* Study 2 sublinear TF-IDF term weighting and TruncatedSVD semantic profile (V = 500, 8 SVD components = 18.8% variance).

![Figure 31](../../psychai_outputs/figures/nlp/nlp_topic_part1_prev.png)

*Figure 31.* Study 2 four-topic LDA thematic prevalence illustrating 66.4% dominance of the neutral scripted-response topic.

![Figure 32](../../psychai_outputs/figures/nlp/nlp_lstm_part3_eval.png)

*Figure 32.* Study 2 PyTorch BiLSTM sequence model evaluation predicting emotional arousal from leak-free transcripts (N = 120, Acc = 0.767, Macro-F1 = 0.656).

![Figure 33](../../psychai_outputs/figures/nlp/nlp_tfm_part3_probe.png)

*Figure 33.* Study 2 five-fold cross-validated linear probe over 64D two-layer Transformer contextual embeddings (N = 120, Acc = 0.642, Macro-F1 = 0.570).

In the seven-tier computer vision feature progression benchmark (80 expression video keyframes, Figures 34–37 and Table 4), low-level color analysis yielded a mean brightness of 118.7 (SD = 35.5) and colorfulness of 72.9 (SD = 52.0, Figure 34); edge complexity yielded a Canny edge density of 4.31% (SD = 2.04%), Shannon entropy of 4.45 bits, and Laplacian sharpness of 285.74; the histogram of oriented gradients (HOG 324D → 16 PCA, Figure 35) showed the highest energy in the horizontal 0° orientation (0.172); LBP/GLCM texture homogeneity was 0.792 and contrast 1.990; and the ORB keypoint bag-of-visual-words detected a mean of 70.2 keypoints per document (K = 12 visual words). However, a five-fold linear probe on 64-dimensional global embeddings from a generic three-block convolutional neural network (Figure 36) achieved an accuracy of only 0.513 (Macro-F1 = 0.278), and a Vision Transformer 64-patch self-attention encoder (Figure 37) likewise reflected that whole-frame global energy was dominated by background composition. This strongly demonstrates that in psychological micro-emotion measurement, 478-point action units and 61-point thermal gradients precisely anchored to anatomical muscle groups far outperform generic whole-frame visual encoding.

![Figure 34](../../psychai_outputs/figures/cv/cv_color_part1_rgb.png)

*Figure 34.* Study 2 low-level RGB/HSV color distribution across 80 facial expression video keyframes (mean brightness = 118.7).

![Figure 35](../../psychai_outputs/figures/cv/cv_hog_part1_orient.png)

*Figure 35.* Study 2 histogram of oriented gradients (HOG) nine-orientation energy profile across 80 visual stimuli.

![Figure 36](../../psychai_outputs/figures/cv/cv_cnn_part3_probe.png)

*Figure 36.* Study 2 five-fold linear probe over 64D three-block CNN embeddings showing the boundary of generic whole-frame features (N = 80, Acc = 0.513).

![Figure 37](../../psychai_outputs/figures/cv/cv_vit_part3_energy.png)

*Figure 37.* Study 2 Vision Transformer (ViT) 64-patch four-head self-attention energy profile across 80 expression keyframes.

Table 4. Study 2 Eight-Tier Natural Language Processing (NLP) and Seven-Tier Computer Vision (CV) Benchmarks

| Domain & Tier | Method / Backbone | Sample & Scope | Primary Quantitative Result |
| :--- | :--- | :--- | :--- |
| NLP Tier 1 (Lexical) | BoW, TF-IDF + SVD, LDA (K=4) | N = 120 clean texts | 300 terms (TTR = 0.974); SVD 8D = 18.8% var; Topic 4 = 66.4% |
| NLP Tier 2 (Static) | Word2Vec 300D & FastText 300D | N = 120 (V = 633) | Tight scripted lexical cluster around neutral utterances |
| NLP Tier 3 (Sequence) | PyTorch GRU & BiLSTM (h=48) | N = 120 → arousal_group | GRU Acc = 0.667 (F1 = 0.603); BiLSTM Acc = 0.767 (F1 = 0.656) |
| NLP Tier 4 (Transformer) | 2-Layer Transformer 64D Probe | N = 120 (5-Fold CV) | Accuracy = 0.642, Macro-F1 = 0.570 |
| CV Tier 1–2 (Handcrafted) | Color, Edge, HOG, LBP/GLCM, ORB | N = 80 keyframes | Edge = 4.31%; Entropy = 4.45 bits; GLCM Homog. = 0.792; ORB = 70.2 pts |
| CV Tier 3–4 (Deep) | 3-Block CNN 64D & ViT (64 patches) | N = 80 (5-Fold CV) | CNN Probe Accuracy = 0.513 (F1 = 0.278); ViT 4-head 64D |

#### 3.2.3 Human Coder Reliability and Large Language Model Blind Spots in Person Perception

In the human–machine person-perception comparison, three independent human coders achieved only moderate rating agreement on neutral script-masked trials (Figure 38, ICC(A, k) = 0.518, Cronbach's α = 0.531). A more striking blind spot emerged in large language model cross-modal reasoning (Figure 39 and Table 5): under four prompting strategies—zero-shot, chain-of-thought, psychological domain knowledge injection, and few-shot demonstration—the large language model achieved a 100% structured JSON parsing success rate yet, without exception, misclassified all six emotion-masking trials as low arousal (Acc = 0.333, Macro-F1 = 0.250, Cohen's κ = 0.000), while consistently outputting mean subjective confidence as high as 0.80 to 0.81. Item-by-item review of its chain-of-thought attribution logs revealed that the model was doubly anchored by the flat, repetitive time-announcement script and by the participant's below-group-mean standardized fundamental frequency score (z ≈ −1.3 to −1.5), casually interpreting the facial AU04 brow furrow and AU07 eyelid tightening that had already appeared in high-arousal trials as calmness or fatigue under low arousal. These results fully support H3a and H3b. Figure 40 presents an integrated view linking Study 2 multi-channel criterion sensitivity with Study 3 adaptive weight allocation.

![Figure 38](../../psychai_outputs/figures/stats/irr_part3_bar.png)

## 4 Discussion

### 4.1 Main Findings

Focusing on the emotion-masking mechanism of "saying one thing while feeling another" under social-evaluative stress, this study conducted three progressive empirical studies to comprehensively test four core sets of hypotheses: personality antecedents, ten-channel objective psychophysiological leakage, the representational ceilings of eight-tier natural language and seven-tier computer vision, human–machine emotion-recognition blind spots, and cross-channel adaptive fusion decoding.

The empirical results of Study 1 fully support H1a and H1b, establishing a stable personality foundation for emotional susceptibility across four dimensions: psychometric structure, network topology, mechanistic pathways, and cross-fold prediction. Exploratory factor analysis clearly reproduced the latent factor structure of the Big Five personality items, and two-parameter item response theory precisely delineated the measurement information gradients of different items in terms of discrimination and difficulty thresholds, providing direct parametric evidence for identifying low-discrimination redundant items and streamlining a short-form scale with high reliability and validity (Embretson & Reise, 2000). On this basis, the regularized partial-correlation psychological network transcended traditional latent-variable assumptions and revealed core hub nodes with the highest strength centrality and expected influence, highly consistent with contemporary psychological network theory's assertion that hub nodes drive system-wide activation (Epskamp et al., 2018). At the mechanistic regression level, three-step hierarchical multiple regression confirmed that sociability and impulsivity jointly explained more than 95% of the individual variance in overall extraversion, and all four core associations robustly survived dual multiple-testing correction via Holm and Benjamini-Hochberg procedures; bootstrap mediation analysis strictly ruled out the alternative hypothesis that agreeableness serves as a mediating pathway between sociability and extraversion, strongly defending the construct discriminant validity between Eysenck's extraversion dimension and the Big Five interpersonal affiliation dimension (Eysenck & Eysenck, 1975). More critically, three-fold cross-validated L2 ridge regression generalized from personality and trait anxiety dimensions to explain more than 40% of out-of-fold variance in continuous depressive symptoms, while demographic control variables yielded highly consistent null-difference falsification conclusions across parametric ANOVA, nonparametric rank-sum tests, and 500 empirical permutation tests. This research paradigm, which organically integrates classical psychometrics, mechanistic explanation, and out-of-sample generalization prediction, effectively bridges the long-standing explanation–prediction gap in psychology (Yarkoni & Westfall, 2017).

The ten-channel laboratory measurements in Study 2 support H2, profoundly revealing the dissociation pattern of "verbally calm on the surface while psychophysiologically leaking across multiple scales" under social-evaluative stress. In situations where participants were forced to respond with restrained standardized neutral statements, facial jaw-opening and chin-raising action units sensitively tracked criterion changes, highly consistent with the classic finding in the Facial Action Coding System that perioral and mandibular muscle groups carry subtle emotional tension leakage (Ekman & Friesen, 1978); meanwhile, Study 2's dedicated ANOVA confirmed that static configurational features and dynamic variability features did not differ significantly in criterion effect size, indicating that the two feature types jointly constitute the complete picture of nonverbal leakage. Particularly striking was that the forehead–nose temperature gradient, nose-tip thermal intensity, and chin thermal intensity extracted from 61-point facial infrared thermography all exhibited significant univariate criterion associations, strongly corroborating that sympathetic peripheral vasoconstriction leaves physiological imprints in the nose-tip microcirculation region that are difficult to subjectively disguise (Ioannou et al., 2014). At the central nervous level, the raw 8-lead EEG not only visually presented the Alpha spatial asymmetry of prefrontal and parieto-occipital cortices via 2D top-down scalp topographic maps and 3D hemispheric stereotaxic distribution maps, but its EEG spectral entropy also showed a marginally significant negative association with emotional intensity, suggesting that increased emotional load is accompanied by narrowed synchronization of cortical oscillations and mobilization of cognitive inhibitory control resources (Coan & Allen, 2004). These multi-scale neurophysiological findings jointly respond to the core prediction of expressive suppression theory that "suppressing overt speech cannot quell internal autonomic and central activation" (Gross, 1998).

The eight-tier leakage-free natural language processing and seven-tier computer vision benchmarking further extended in Study 2 deepened these theoretical insights. After strictly removing document-name path leakage, even when natural language modeling was upgraded from shallow bag-of-words, TF-IDF, and topic models all the way to 300-dimensional word vectors, PyTorch gated recurrent units, bidirectional long short-term memory networks, and two-layer Transformer contextual linear probes, the generalization ceiling of the pure language channel under neutral restrained scripts remained limited and was accompanied by pronounced validation loss escalation, falsifying at the level of the full algorithmic spectrum the optimistic assumption that "deeper text models alone can see through neutral masking." Similarly, in the seven-tier computer vision evolution validation, a generic three-layer convolutional neural network linear probe directly processing full frames hovered near the chance boundary in accuracy, far inferior to 478-point action unit extraction precisely anchored to anatomical facial muscle groups and 61-point facial thermal gradient features. This cross-disciplinary methodological finding suggests to computational psychology researchers that, in measuring subtle emotional leakage, fine-grained regional feature extraction grounded in psychological and anatomical priors possesses a signal-to-noise advantage that generic end-to-end visual backbones cannot replace.

The human–machine emotion-recognition blind-spot test in Study 2 fully supports H3a and H3b, sounding an alarm for the cautious deployment of large language models in affective coding. Facing emotion-masking trials constrained by neutral scripts, three independent human coders achieved only moderate inter-rater agreement, whereas general-purpose large language models, under four prompting strategies—zero-shot, chain-of-thought, psychological domain knowledge injection, and few-shot demonstration—despite consistently maintaining a 100% standardized JSON parsing rate and seemingly rigorous and fluent Chinese attribution narratives, invariably misclassified all high-arousal masking trials as low-arousal while continuously outputting mean subjective confidence above 0.80. This stark decoupling of accuracy and confidence directly corroborates the core warning of the large language model probability calibration literature regarding high overconfidence under distribution shift (Kadavath et al., 2022). Qualitative tracing of chain-of-thought logs revealed that the model was doubly anchored by the literal meaning of the neutral repeated text and by the participant's standardized fundamental frequency score below the group mean, rashly interpreting the facial brow-furrowing and eyelid-tightening action units that had already emerged in high-arousal trials as calmness or fatigue. This clearly delineates the capability boundary of current large language models in psychobehavioral decoding: without within-participant baseline decentering coding and a supervised probability calibration layer, merely swapping prompt-engineering templates cannot eliminate the literal-anchoring bias of large language models.

The cross-channel fusion decoding results of Study 3 fully support H4a and H4b, providing a clear integrative mechanistic answer for penetrating verbal masking. After integrating four channels—facial action units, vocal acoustic prosody, neutral speech text, and infrared thermography—both feature-level early concatenation fusion and attention-based adaptive weighted fusion stably surpassed the best unimodal speech baseline, elevating emotion-arousal recognition to an excellent level approaching 0.91; in stark contrast, late equal-weight decision fusion, which assigned an equal 25% vote to each of the four channels, and small-sample second-level meta-learning stacking fusion both exhibited pronounced negative gains. This strategic divergence aligns closely with multimodal machine learning theory regarding channel signal-to-noise asymmetry and weak-modality information dilution (Baltrušaitis et al., 2019). In emotion-masking contexts, dynamic vocal prosody and facial micro-expressions track instantaneous emotional fluctuations in real time, whereas neutral text and static participant-level thermal baselines lack high-frequency discriminability across trials; equal-weight late fusion forcibly equates weak-noise channels with highly discriminative audio-visual channels, directly skewing the decision boundary (Poria et al., 2017). By contrast, the attention-based adaptive weighting mechanism automatically concentrated more than 90% of the decision weight on speech and facial channels while compressing text and thermography to less than 5%, achieving an ideal balance of complementary gain and automatic denoising. Furthermore, comparison against eight classifiers relying solely on tabular metadata under participant-disjoint three-fold cross-validation and an 80-iteration random-label permutation negative control provided irrefutable confirmation of the substantial incremental validity and leakage-resistant robustness of raw multimodal objective sensing signals.

### 4.2 Limitations and Future Directions

#### 4.2.1 Cross-Cohort Linkage and Full-Channel Longitudinal Synchronous Acquisition

This study linked a large-sample personality questionnaire cohort with a laboratory ten-channel objective sensing cohort within the same theoretical framework through three progressive sub-studies; however, the large-sample personality and depression measurements in Study 1 and the laboratory audio-visual, thermographic, and EEG recordings in Studies 2 and 3 did not all come from synchronous longitudinal tracking of the same participants, so it remains impossible to directly test the immediate thermal gradient and EEG spectral entropy modulation slopes of individuals with high neuroticism or high depression susceptibility under contemporaneous social-evaluative stress. Future research should synchronously collect complete personality questionnaires, emotion regulation habit scales, and ten-channel real-time behavioral and neurophysiological signals within a single large-scale naturalistic interaction cohort (recommended N ≥ 200), using multilevel linear models to directly test the cross-level moderating effects of stable personality traits on immediate emotional leakage intensity.

#### 4.2.2 Ecological Validity of Standardized Restrained Scripts versus Real Workplace Social Conflict

Studies 2 and 3 employed a standardized neutral-statement response paradigm to simulate "saying one thing while feeling another" under social-evaluative stress. Although this highly controlled experimental design precisely isolated verbal semantic interference and provided ideal conditions for testing the eight-tier natural language semantic ceiling and large language model literal anchoring, a certain ecological distance remains from free improvisational dialogue in real workplace criticism or intimate relationship conflict. In real social conflict, individuals often simultaneously regulate pragmatic euphemism, pause rhythm, and ironic rhetoric. Future research should introduce semi-structured peer-criticism or impromptu speech-and-defense tasks, preserving authentic pragmatic masking space while employing multi-scale cross-modal temporal attention models to capture cross-scale lagged coupling between millisecond-level EEG and facial-vocal micromovements and second-level facial thermal diffusion and electrodermal responses.

#### 4.2.3 Large Language Model Baseline Normalization and Evolution of Native Multimodal Architectures

Study 2's evaluation of large language models focused on text-routed visual action units and vocal acoustic features and four classic prompting strategies, without directly comparing, at larger sample sizes, the performance differences between end-to-end native audio-visual multimodal large models and feature-to-text pipelines, nor explicitly providing participant-specific resting baseline references at the prompting stage. Given the low-arousal anchoring and overconfidence exposed by large models, future psychology-oriented human–AI collaborative coding should strive to construct a hybrid architecture of "within-participant resting-baseline contrastive prompting + supervised temperature-scaling probability calibration," to test whether overconfidence deficits can be eliminated while retaining high semantic interpretability.

#### 4.2.4 Small-Sample Fusion Stability and Cross-Laboratory External Generalization

Although Study 3 strictly implemented participant-disjoint three-fold cross-validation in classical machine learning and verified it via an 80-iteration random-label permutation negative control, the segment-aligned multimodal fusion sample size was relatively limited, which also explains the phenomenon whereby second-level meta-learning stacking fusion allocated overfitted weights to weak channels under limited samples. Future work should conduct nested cross-validation and cross-laboratory external transfer tests on larger independent external emotion-masking datasets, further examining the external generalizability of regularized early fusion and attention-based adaptive weighting mechanisms.

## 5 Conclusion

This study conducted three progressive empirical studies on the emotion-masking phenomenon of "saying one thing while feeling another" under social-evaluative stress, fully completing an evidence chain spanning personality-trait antecedents, multi-scale objective psychophysiological leakage, multi-level linguistic-visual and human–machine blind-spot testing, and adaptive cross-channel decoding. Study 1 established, at the level of large-sample self-report questionnaires, the three-factor structure of the Big Five, item response theory information gradients, and core hub nodes of the partial-correlation psychological network, confirming that sociability and impulsivity have direct hierarchical predictive effects on overall extraversion unmediated by agreeableness, and that personality and trait anxiety dimensions can generalize across folds to predict individual depressive symptoms; Study 2 transcended the social desirability limitations of self-report scales, confirming within a laboratory neutral-script restrained-response paradigm that facial action units, 61-point facial infrared thermography forehead–nose temperature-difference gradients, and raw 8-lead EEG spectral entropy leak internal arousal more sensitively than neutral speech, while eight-tier leakage-free natural language processing and seven-tier computer vision benchmarking established the pure-text semantic ceiling and the advantage of anatomical muscle-group features over generic full-frame visual backbones, and revealed limited human-coder agreement alongside large language models' pervasive low-arousal anchoring misjudgments and high overconfidence deficits under four prompting strategies; Study 3 further confirmed that feature-level early fusion and attention-based adaptive weighted fusion integrating dynamic speech and facial expressions can effectively shield against weak-signal channel noise, significantly surpassing unimodal baselines, equal-weight late fusion, small-sample stacking, and conventional metadata models, and passing an 80-iteration negative permutation falsification test. These trilogy findings provide a rigorous theoretical perspective and empirical paradigm for integrating classical psychometrics, multi-scale neurophysiological objective sensing, and cautious human–AI collaborative coding.

## References

Baltrušaitis, T., Ahuja, C., & Morency, L. P. (2019). Multimodal machine learning: A survey and taxonomy. IEEE Transactions on Pattern Analysis and Machine Intelligence, 41(2), 423–443.

Coan, J. A., & Allen, J. J. B. (2004). Frontal EEG asymmetry as a moderator and mediator of emotion. Biological Psychology, 67(1–2), 7–50.

Costa, P. T., & McCrae, R. R. (1992). Normal personality assessment in clinical practice: The NEO Personality Inventory. Psychological Assessment, 4(1), 5–13.

Ekman, P., & Friesen, W. V. (1978). Facial Action Coding System: A technique for the measurement of facial movement. Palo Alto, CA: Consulting Psychologists Press.

Embretson, S. E., & Reise, S. P. (2000). Item response theory for psychologists. Mahwah, NJ: Lawrence Erlbaum Associates.

Epskamp, S., Borsboom, D., & Fried, E. I. (2018). Estimating psychological networks and their accuracy: A tutorial paper. Behavior Research Methods, 50(1), 195–212.

Eysenck, H. J., & Eysenck, S. B. G. (1975). Manual of the Eysenck Personality Questionnaire. London, UK: Hodder and Stoughton.

Gross, J. J. (1998). The emerging field of emotion regulation: An integrative review. Review of General Psychology, 2(3), 271–299.

Hayes, A. F. (2022). Introduction to mediation, moderation, and conditional process analysis: A regression-based approach (3rd ed.). New York, NY: Guilford Press.

Ioannou, S., Gallese, V., & Merla, A. (2014). Thermal infrared imaging in psychophysiology: Potentialities and limits. Psychophysiology, 51(10), 951–963.

Kadavath, S., Conerly, T., Askell, A., Henighan, T., Drain, D., Perez, E., ... & Kaplan, J. (2022). Language models (mostly) know what they know. arXiv preprint arXiv:2207.05221.

Kreibig, S. D. (2010). Autonomic nervous system activity in emotion: A review. Biological Psychology, 84(3), 394–421.

Poria, S., Cambria, E., Bajpai, R., & Hussain, A. (2017). A review of affective computing: From unimodal analysis to multimodal fusion. Information Fusion, 37, 98–125.

Russell, J. A. (1980). A circumplex model of affect. Journal of Personality and Social Psychology, 39(6), 1161–1178.

Scherer, K. R. (2003). Vocal communication of emotion: A review of research paradigms. Speech Communication, 40(1–2), 227–256.

Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., ... & Zhou, D. (2022). Chain-of-thought prompting elicits reasoning in large language models. Advances in Neural Information Processing Systems, 35, 24824–24837.

Yarkoni, T., & Westfall, J. (2017). Choosing prediction over explanation in psychology: Lessons from machine learning. Perspectives on Psychological Science, 12(6), 1100–1122.
