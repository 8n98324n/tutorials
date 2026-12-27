> **Part I: Core Analysis Toolboxes — Algorithm Principles & Usage Reference (Stage 4.1, 9 Toolboxes / 74 Modules)** | [Back to Table of Contents](./00_Table_of_Contents.md)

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

![Figure 9-1　Out-of-fold confusion matrix and permutation importance for L2 logistic regression (N = 120)](../../../psychai_outputs/figures/ml/logreg_l2_part3_cls.png)

Reading guide. Panel A is row-normalized: the high-arousal row is 0.55 / 0.45 and the low-arousal row is 0.47 / 0.53; the four cells are almost identical in color intensity, which is the visual signature of "no discriminative power." In Panel B, the horizontal axis is the drop in accuracy after shuffling a feature, ΔAcc; even stimulus intensity and multimodal rating intensity reach only about 0.02 at most, and actor age is negative (shuffling makes performance better). All importances lie within ±0.02, consistent with κ = 0.068. This null result is substantively meaningful: the intensity ratings given by observers cannot distinguish the arousal level actually expressed by the actor, which is precisely the observer blind spot that "saying one thing while meaning another" is meant to reveal.

> L2-regularized logistic regression evaluated with group-disjoint 3-fold CV (N = 120, 5 metadata features) achieved OOF accuracy = .542 (Macro-F1 = .524, κ = .068, AUROC = .528, ECE = .033).

### 7.2.2 Ridge and Lasso Regularized Regression (`ridge_lasso`)

Ridge solves \boldsymbolβ=\arg\min\lVert\mathbfy-\mathbfX\boldsymbolβ\rVert²+λ\lVert\boldsymbolβ\rVert_2², with the closed-form solution (\mathbfX^→p\mathbfX+λ\mathbfI)^-1\mathbfX^→p\mathbfy, sharing weights among collinear predictors; Lasso (Tibshirani, 1996) instead uses λ\lVert\boldsymbolβ\rVert_1, which can shrink coefficients to 0 for variable selection but arbitrarily retains one when predictors are collinear. The out-of-fold R²_OOF=1-\sum(y_i-y_-i)²/\sum(y_i-y)² can be negative, unlike the in-sample R².

In the actual computation, 8 personality and anxiety features predict BDI (N = 231, 3 folds): OOF R² = 0.422, r = 0.651, RMSE = 4.383, MAE = 3.276; the first two folds have R² of 0.377 and 0.386. In the 80-label permutation negative control in Chapter 10, the observed R² = 0.416, the null distribution is -0.068±0.039, and p_perm = 0.0123.

![Figure 9-2　Out-of-fold observed–predicted scatter and permutation importance for Ridge regression predicting BDI (N = 231)](../../../psychai_outputs/figures/ml/ridge_lasso_part3_reg.png)

Reading guide. In Panel A, the horizontal axis is observed BDI and the vertical axis is out-of-fold prediction; the red dashed line is the ideal line y=x. The point cloud hugs the dashed line in the low range, but after BDI > 15 it falls systematically below the line, with predictions compressed toward the mean. This is the joint result of shrinkage estimation and the scarcity of high scorers, meaning that the model underestimates severe depression. In Panel B, trait anxiety has a ΔR² of about 0.57, far exceeding other features; BFI neuroticism is only about 0.01, not because it is unrelated to depression, but because it is highly collinear with trait anxiety and EPI neuroticism, so when one is shuffled the information can be supplied by the other variables. The "R□" in the figure title is a missing superscript glyph and must be corrected before submission.

> Ridge regression (3-fold CV, N = 231, 8 predictors) predicted BDI with OOF R² = .422 (r = .651, RMSE = 4.383); the observed R² exceeded an 80-permutation null distribution (p_perm = .012).

Pitfall: With 80 permutations, the smallest possible p is 1/81 = 0.0123; this example has hit the floor, and formal reporting should use 1000 or more permutations. Permutation importance cannot be interpreted as a causal contribution.

## 7.3 Unsupervised Learning and Reinforcement Learning

### 7.3.1 Four Clustering and Dimensionality Reduction Methods

`kmeans_cluster` minimizes the within-cluster sum of squares \sum_k\sum_i\in C_k\lVert\mathbfx_i-\boldsymbolμ_k\rVert² and assumes spherical clusters of similar size. `hierarchical_cluster` uses the Ward criterion to merge, at each step, the two clusters whose merger yields the smallest increase in within-cluster variance, producing a dendrogram. `dbscan_cluster` defines core points as those with at least `min_samples` points within radius ε; density-reachable points are assigned to a cluster and the rest are labeled noise, so it also performs outlier detection. The principles of `pca_reduce` are given in Chapter 3. Clustering quality is measured by the silhouette coefficient s(i)=\bigl(b(i)-a(i)\bigr)/\max\a(i),b(i)\, where a is the mean within-cluster distance and b is the mean distance to the nearest other cluster.

On the trait data (N = 231, 7 standardized features): K-means (K = 3) has a silhouette coefficient of 0.191, with cluster sizes 68 / 90 / 73; Ward hierarchical clustering has a silhouette coefficient of 0.172, with cluster sizes 106 / 78 / 47; DBSCAN (ε = 1.8, min_samples = 4) yields only 1 core cluster (203 people, 87.9%) and 28 noise points (12.1%); the first 3 PCA components explain 75.6% of variance cumulatively. According to Rousseeuw's (1987) empirical bound, a silhouette coefficient below 0.25 indicates no substantial cluster structure.

![Figure 9-3　Projection of DBSCAN clustering results onto the first two principal components (N = 231)](../../../psychai_outputs/figures/ml/dbscan_part3_pca.png)

Reading guide. The horizontal and vertical axes are PC1 and PC2 scores; blue dots are the core cluster and gray crosses are noise points. The blue dots form one continuous cloud with no visible gaps; noise points are mainly distributed along the right edge where PC1 > 2. PC1 is mainly contributed by trait anxiety, so the right side corresponds to high-anxiety, high-neuroticism individuals. All three algorithms point consistently to the same conclusion: personality traits are continuous dimensions, not discrete types.

Pitfall: K-means always returns K clusters regardless of whether the data have clusters; treating cluster labels as "personality types" and then comparing groups is circular reasoning.

### 7.3.2 Two Reinforcement Learning Baselines for Sequential Decision-Making

Reinforcement learning provides computational models for learning and decision-making, and its prediction error signal corresponds to the firing of dopamine neurons (Schultz et al., 1997). `q_learning` uses a temporal-difference (TD) mechanism to iteratively update the value estimate of each "state–action" pair: after each action is executed and an immediate reward obtained, the TD error is computed as the difference between "the actual immediate reward plus the discounted optimal expected value of the next state" and "the current estimated value," and the original estimate is then gradually corrected by the learning rate α (Watkins & Dayan, 1992). `multi_armed_bandit` compares two classic exploration–exploitation trade-off strategies: ε-Greedy randomly tries new options with fixed probability ε; UCB1 combines each option's historical average return and number of explorations, adding an "uncertainty bonus" to less-tried options and prioritizing options whose potential remains unclear (Auer et al., 2002).

Actual computation: Q-learning (α = 0.15, γ = 0.9, ε = 0.15, 120 episodes) increases mean episode reward from 5.42 to 6.03; the optimal actions for states 1, 2, and 3 are actions 1, 2, and 2, respectively, with highest Q values of 7.604, 7.569, and 6.698, and gaps to the second-best action of 3.639, 3.502, and 1.105, so the policy for state 3 is the most uncertain. In a 4-armed bandit (150 trials), ε-Greedy (ε = 0.1) earns cumulative reward 117.0 (regret 8.60), while UCB1 earns 97.0 (regret 28.60); UCB1 pulls the three suboptimal arms with true probabilities 0.25, 0.45, and 0.65 a total of 18, 30, and 29 times, respectively, whereas ε-Greedy pulls them only 9, 6, and 4 times.

![Figure 9-4　Smoothed episode reward and mean |TD error| curves for Q-learning (120 episodes)](../../../psychai_outputs/figures/ml/rl_q_part1_curve.png)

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

[← Previous: Chapter 6](./06_Ch06_LLM_Cross_Modal_Reasoning_and_Multimodal_Fusion.md) | [Table of Contents](./00_Table_of_Contents.md) | [Next: Chapter 8 →](./08_Ch08_Platform_Deployment_Projects_Model_Routing_and_Hub.md)
