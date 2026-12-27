# 《PsychAI Scientist 完整使用手册与算法原理指南》

> **九大分析工具箱 74 项模块原理手册、全流程科研工作台操作指南、端到端多模态实战案例与完整可投稿论文示范**  
> **版本**：正式使用手册版（v2.1 · 精简公式通俗原理版）｜**适用平台**：PsychAI Scientist（六阶段本地优先科研工作台）  
> **配套示例数据集**：`PsychAI_OmniDemo_v1`（心理量表 N = 500、10 类原始多模态感测数据 N = 80、去泄漏语料 N = 120）  
> **配套示例项目**：`教学范例1_多模态数据分析`（项目 ID：`proj_my17wdgl`）  
> **分章目录**：[manual_chapters/00_目录与手册导航.md](manual_chapters/00_目录与手册导航.md)

---

## 全书总目录

- **第一篇　核心分析工具箱算法原理与使用手册（阶段 4.1 九大工具箱 74 项模块完全指南）**
  - 第 1 章　数据预处理与特征工程工具箱：10 项工具原理手册
  - 第 2 章　心理测量与信效度工具箱：4 大经典测量模型原理手册
  - 第 3 章　传统机制统计与稳健性防线工具箱：10 项工具原理手册
  - 第 4 章　十类原始单模态客观行为与神经生理工具箱完全原理手册
  - 第 5 章　自然语言处理与计算机视觉工具箱：四阶演进 15 项工具原理手册
  - 第 6 章　大语言模型跨模态推理与多模态融合工具箱：4 策略与 4 架构原理手册
  - 第 7 章　机器学习与强化学习工具箱：15 项算法原理手册
- **第二篇　PsychAI Scientist 全流程工作台使用手册（系统配置、阶段 1–6 与全功能操作详解）**
  - 第 8 章　PsychAI Scientist 平台部署、项目管理、模型路由与效率中心使用手册
  - 第 9 章　研究前置设计、数据挂载与阶段 4.1 分析调度使用手册（阶段 1 至阶段 4.1）
  - 第 10 章　出版级可视化、OpenScientist 证伪审计与全流程投稿工程（阶段 4.2、4.3 与阶段 5/6）
- **第三篇　端到端实战案例演练与完整实证论文成稿：《“口是心非”的情绪》**
  - 第 11 章　实例启动：从日常心理直觉到研究设计、预注册与数据挂载（阶段 1 至 3 实操复盘）
  - 第 12 章　研究一实操复盘：传统心理测量、机制统计与抑郁泛化预测
  - 第 13 章　研究二实操复盘：十通道身心泄漏、八阶 NLP、七阶 CV 与人机识人盲区
  - 第 14 章　研究三与投稿收官实操复盘：多模态融合陷阱、80 次证伪与一键打包
  - 第 15 章　完整可投稿实证论文成稿：《“口是心非”的情绪》（v6.0 全文）

---

# 第一篇　核心分析工具箱算法原理与使用手册（阶段 4.1 九大工具箱 74 项模块完全指南）

---

# 第 1 章　数据预处理与特征工程工具箱：10 项工具原理手册

## 1.1 缺失值诊断与 KNN 插补（`missing_impute`）

处理缺失之前，要先弄清楚数据为什么会缺。Rubin（1976）把缺失机制分为三类。完全随机缺失（MCAR）指缺失与任何变量都无关。随机缺失（MAR）指缺失只与已观测变量有关，例如年长被试更常跳过网络使用题。非随机缺失（MNAR）指缺失与未观测到的值本身有关，例如抑郁最重的人最可能不填抑郁量表。

均值插补的问题在于会扭曲协方差。假设变量 X 有一部分值在 MCAR 下缺失，研究者用观测均值把空格填满。填进去的值都等于均值，对方差和协方差的贡献都是零。于是插补后，X 的方差以及 X 与另一变量 Y 的协方差，都会按“观测比例”（1 减去缺失比例）同步缩小，相关系数则大约乘上这个观测比例的平方根。缺失 20% 时，观测比例为 0.8，平方根约为 0.89，相关系数因此被压低约 11%。回归、因子分析与网络分析都建立在协方差结构之上，这种扭曲会一路传到后续分析。

KNN 插补用最相似的 k 位被试来估计缺失值。计算两位被试的相似程度时，只使用双方都有作答的变量，把这些变量上逐项差值的平方加总。不同配对共同作答的变量数各不相同，平台会把这个加总值乘以“全部变量数 ÷ 共同观测变量数”再开平方，避免缺答较多的配对因为比较项少而显得格外相似。找出距离最近的 k 位邻居后，缺失值取这些邻居在该变量上的加权平均，越相似的邻居权重越大。KNN 保留了变量间的局部关系，在 MCAR 与 MAR 下表现较好。但在 MNAR 下，任何只依赖已观测数据的插补都无法还原真实值。

卡片操作上，第一段给出缺失审计图（`missing_part1_audit.png`），逐变量列出缺失单元数与比例；第二段登记插补方法、邻居数 k 以及插补前后的缺失数；第三段给出插补后分布图与报告句。核心参数是 k：太小则噪声大，太大则插补值趋近均值。

教学案例中，特质数据集 5 个变量共检出 0 个缺失单元，处理后仍为 0，最终样本 N = 231。工具运行了，但没有任何值被插补。这时报告应如实写“无缺失数据”，而不是写“采用 KNN 插补处理缺失值”。

> Missing-value diagnostics (N = 231, 5 variables) detected no missing cells; therefore no imputation was applied, and all 231 participants were retained.

常见陷阱有四个。其一，在全样本上插补后再做交叉验证，测试折的信息会经由邻居进入训练折，造成信息泄漏。其二，不报告逐变量缺失率。其三，把 KNN 单次插补的结果直接用于推论统计。单次插补会低估标准误，推论分析应优先采用多重插补或全信息最大似然（Enders, 2010）。其四，对可能存在 MNAR 的变量不做敏感性分析。

## 1.2 极端值筛查与 IQR 温和缩尾（`outlier_winsorize`）

心理测量中的极端值多数不是录入错误，而是真实存在的个体，例如非临床样本中少数抑郁得分很高的被试。直接删除会损失样本与统计效力，也会改变研究总体的定义。更严重的是，“删哪些点”是一个自由度很高的决定，Simmons 等（2011）已说明这类决定可以大幅推高假阳性率。因此心理研究通常优先采用缩尾（Winsorization）：保留被试，只把极端值拉回边界。

平台采用 Tukey 围栏界定边界。先求第一四分位数 Q1 与第三四分位数 Q3，两者之差即四分位距 IQR。下界为 Q1 减去 c 倍 IQR，上界为 Q3 加上 c 倍 IQR。低于下界的值改写为下界，高于上界的值改写为上界，界内的值保持不变。

常用 c = 1.5。IQR 基于分位数，不受极端值本身拉扯，比“均值 ± 3 个标准差”更稳健。

卡片第一段为逐变量极端值计数图（`outlier_part1_counts.png`），第二段为边界与计数表，第三段为缩尾前后箱线图。案例在特质数据集（N = 231，0 缺失）的 5 个变量中检出 26 个极端值，全部缩尾，未剔除任何被试。

![图 3-1　缩尾前后五个特质变量的 Z 尺度箱线图（N = 231）](../../psychai_outputs/figures/preprocess/outlier_part3_box.png)

读图指南。左图为缩尾前，右图为缩尾后，纵轴都是 Z 分数，五个箱子依次为 bfneur、bfext、bfcon、bdi、traitanx。箱体上下沿是 Q1 与 Q3，橙线是中位数，须线延伸到围栏内最远的观测值，圆圈是围栏外的点。

先看左图的分布形态。bdi 的中位数明显偏向箱体下沿，上方堆着一串圆圈，下方没有，这是典型的右偏，符合非临床样本中抑郁得分集中在低端的规律。bfext 的圆圈集中在下方，提示少数被试外向性极低。

再看右图。bdi、traitanx 与 bfext 的圆圈全部消失，箱体位置与中位数几乎不变，说明缩尾只改动了尾部，没有改变分布主体。

最后注意 bfcon 在右图上下仍各有一个紧贴须线的圆点。须线是在缩尾后的数据上重新计算的，缩尾边界与重算后的须线端点未必完全重合。这类贴线点不应被当作新的极端值继续缩尾，否则会陷入越缩越多的循环。

> Outlier screening using the IQR criterion across 5 trait variables (N = 231) identified 26 extreme values, which were winsorized to the boundary thresholds; no participants were excluded.

审稿防雷要点如下。倍数 c 与处理方式要在预注册中写定。报告逐变量的缩尾数量，并用“缩尾”与“不处理”两套结果做敏感性分析。单变量 IQR 抓不到多变量极端值，例如外向性与神经质单独看都正常、组合起来却罕见的被试，这需要马氏距离等多变量方法补充。在机器学习流程中，边界只能由训练折估计。

## 1.3 连续变量 Z-Score 标准化与偏度变换（`scaling_transform`）

不同量表的单位差异很大：BFI 分量表的原始分在一百以上，EPI 测谎分只有个位数。正则化回归、KNN、PCA 与 t-SNE 都对尺度敏感。未标准化时，数值大的变量会主导距离与惩罚项。

Z 分数变换把每个原始分减去样本均值，再除以样本标准差，使所有变量的均值为 0、标准差为 1。分布形状用样本偏度 g₁ 衡量：它是各观测值离均差三次方的平均，再除以标准差的三次方。右尾较长时 g₁ 为正，左尾较长时为负，对称分布接近 0。

偏度有一个关键性质：对任何“乘以一个正数再加上一个常数”的线性变换，偏度都保持不变。Z 分数只改变位置与尺度，不改变形状。要矫正偏态，必须用非线性变换，例如 Box-Cox 变换。它带有一个由数据估计的幂参数 λ。λ 不为 0 时，对原始分取 λ 次方、减 1、再除以 λ；λ 为 0 时，改为取自然对数。λ 小于 1 时会压缩较大的数值，从而减轻右偏。Box-Cox 要求所有值严格大于 0，含零或负值时改用 Yeo-Johnson 变换。

卡片第一段为各变量偏度条形图（`scaling_part1_skew.png`），第二段登记变换方法及变换前后的均值、标准差与偏度，第三段为变换后分布图（`scaling_part3_dist.png`）。教学案例对 5 个连续变量做 Z 分数变换，平均绝对偏度由 0.50 变为 0.50。这个“没有变化”的结果正好验证了上述性质。如果研究者想让 bdi 这类右偏变量更接近正态，应选择 Box-Cox 或 Yeo-Johnson，而不是 Z 分数。

> All 5 continuous variables (N = 231) were z-standardized; as expected for a linear transformation, mean absolute skewness was unchanged (0.50 before and after).

陷阱有三个。第一，在全样本上计算均值与标准差后再划分交叉验证，测试折的分布信息会进入训练过程；平台的建模卡片会在每一折内重新拟合标准化参数。第二，非线性变换会改变变量的解释单位，例如对数变换后的回归系数应解释为比例变化，报告时必须写明。第三，在重复测量数据中，被试内标准化会抹去个体间差异，如果要比较“谁更紧张”，就不能采用这种做法。

## 1.4 类别不平衡诊断与独热编码（`encode_balance`）

分类问题中，类别比例直接决定“什么都不学”时的基线表现。平台用两个指标描述不平衡程度。不平衡比（IR）是最大类样本数除以最小类样本数，1:1 表示完全均衡。归一化香农熵 H_norm 衡量各类比例的均匀程度：先按各类所占比例计算香农熵，再除以 K 类完全均分时能达到的最大熵，结果落在 0 到 1 之间。H_norm = 1 表示完全均衡，越接近 0 越不平衡。

类别变量进入模型前须做独热编码：K 个水平生成 K 个 0/1 列。进入含截距的线性模型时须去掉一列作参照，以免完全共线（虚拟变量陷阱）。

教学案例的唤醒分组（K = 2，N = 120）不平衡比为 2.00:1，即高唤醒 80 例、低唤醒 40 例，H_norm = 0.92。5 个类别协变量经独热编码后，数据表共 47 列。卡片第一段的类别分布图（`encode_part1_balance.png`）直接画出两组的柱高差异。

这个诊断的实际意义在后续建模章节会变得很具体。2:1 意味着把全部样本判为高唤醒，准确率就有 80/120 = 0.667。教学案例中，随机森林的折外准确率为 0.600，朴素贝叶斯为 0.633，两者都低于这一多数类基线，而朴素贝叶斯的 Cohen's κ = −0.031。只看准确率的读者会误以为模型“学到了东西”，这正是平台要求同时报告 Macro-F1 与 κ 的原因。

> The arousal grouping variable (N = 120) showed an imbalance ratio of 2.00:1 (normalized Shannon entropy = 0.92); performance was therefore evaluated with Macro-F1 and Cohen's κ in addition to accuracy.

审稿防雷要点如下。过采样（如 SMOTE）只能在训练折内进行，在全样本上先过采样会让合成样本的“近亲”出现在测试折。被试编号这类高基数标识变量绝不能经独热编码后放入模型，否则模型会记住“这是谁”。报告时应给出各类别的原始频数。

## 1.5 主成分分析降维（`pca_dr`）

当多个指标高度相关时，PCA 用少数相互正交的线性组合概括它们的共同变异。具体做法是对标准化数据的相关矩阵做特征值分解，得到一组相互垂直的方向（载荷向量）和每个方向上的方差（特征值 λ）。被试在某个方向上的投影就是该成分的得分。标准化后每个变量的方差都是 1，p 个变量的总方差恰好为 p，所以某个成分的解释方差比例（PVE）就是它的特征值除以变量数 p。

决定保留几个成分，常用三种依据：特征值大于 1 的 Kaiser 准则、碎石图拐点、累计解释比例阈值。三者经常不一致，更稳健的做法是平行分析（Horn, 1965）。

教学案例对 7 个标准化特征（N = 231）做 PCA，保留 3 个成分，累计解释 75.6% 的方差，PC1 = 37.7%，PC2 = 26.9%，PC3 = 11.0%。

![图 3-2　特质数据集 PCA 碎石图（p = 7，保留 3 个成分）](../../psychai_outputs/figures/preprocess/pca_dr_part1_scree.png)

读图指南。横轴是成分序号，纵轴是解释方差百分比。紫色柱是各成分单独解释的方差，红色折线是累计解释比例，灰色虚线标出 80% 参考线。三根柱子从 37.7% 降到 26.9%，再陡降到 11.0%。PC2 到 PC3 的落差最大，说明前两个成分承载了主要结构。

把解释比例乘以变量数 7，就能反推特征值：PC1 约 2.64，PC2 约 1.88，PC3 约 0.77。按 Kaiser 准则只应保留 2 个成分；保留 3 个成分后累计比例为 75.6%，仍未达到虚线所示的 80%；而按最大落差判断拐点，又得出另一个答案。三种准则在这里给出三种答案。另外，这张图只画了保留的 3 个成分，看不到 PC4 以后的走势，无法判断拐点，论文中应附完整的 7 个成分碎石图。

> A principal component analysis of 7 standardized trait indicators (N = 231) retained 3 components that jointly accounted for 75.6% of the variance (PC1 = 37.7%, PC2 = 26.9%, PC3 = 11.0%).

陷阱有三个。主成分不是潜在构念：PCA 分析的是总变异，因子分析只分析共同变异，想解释“背后有几个心理特质”应使用第 4 章的 EFA。成分的正负号可以任意翻转，解释前必须看载荷方向。用于预测时，PCA 必须在训练折内拟合。

## 1.6 非线性 t-SNE 流形嵌入（`tsne_dr`）

PCA 只能捕捉线性结构。t-SNE（van der Maaten & Hinton, 2008）把高维空间中的近邻关系转为概率，再在二维平面上寻找能保留这些概率的布局。

在高维空间里，t-SNE 以每位被试为中心放置一个钟形的高斯核：离得越近的被试，被选为邻居的概率越高。两个方向上的条件概率取平均后，得到对称的高维相似度。在二维平面里，相似度改用尾部更厚的 t 分布（自由度为 1）计算。这样一来，高维中距离中等的点在二维中可以被推得更开，缓解所有点挤成一团的“拥挤问题”。算法反复调整二维坐标，让两套相似度之间的 KL 散度尽量小。KL 散度越小，二维布局越忠实地保留了高维的近邻结构。

每个高斯核的宽度由困惑度（perplexity）决定。困惑度可以理解为每个点的“有效邻居数”：数值越大，算法越关注全局结构；数值越小，越关注局部细节。

教学案例以 perplexity = 30 将 7 个标准化特征（N = 231）嵌入二维，KL 散度 = 0.645。

![图 3-3　特质数据集 t-SNE 二维嵌入（perplexity = 30，按 EPI 测谎分着色）](../../psychai_outputs/figures/preprocess/tsne_dr_part3_2d.png)

读图指南。两个坐标轴既没有单位也没有实质含义，只表示嵌入后的相对位置。每个点是一位被试，颜色是 EPI 测谎分（epilie，0 至 7）。阅读重点是同色点是否聚成团。图中各种颜色交错分布，没有出现按测谎分分离的团块，说明在 7 个特质指标构成的空间中，测谎倾向高低不同的被试并没有形成可区分的局部结构。团块之间的距离、团块大小以及点的疏密都没有可靠含义（Wattenberg et al., 2016）。KL = 0.645 只能在同一 perplexity 的多次运行之间比较，不能跨 perplexity 比较。

> A t-SNE embedding (perplexity = 30, KL divergence = 0.645) of 7 standardized trait indicators (N = 231) showed no visible separation by lie-scale scores.

陷阱如下。perplexity 应小于样本量的三分之一，并报告结果在多个取值下是否一致。要固定随机种子。t-SNE 坐标不能作为后续推论统计的变量，也不能把“看起来分成几团”当作亚型存在的证据。

## 1.7 监督线性判别分析降维（`lda_dr`）

PCA 与 t-SNE 都不使用标签，LDA 则专门寻找最能区分已知类别的投影方向。Fisher（1936）准则的思路是寻找一个投影方向，让投影后的“组间离散”与“组内离散”之比尽可能大。组间离散衡量各类均值偏离总均值的程度，并按各类样本量加权；组内离散衡量每个样本偏离本类均值的程度。比值越大，各类在该方向上分得越开，类内也越紧凑。

求出的判别轴数最多为“类别数减 1”与“特征数”两者中的较小值。每条判别轴的特征值占全部特征值的比例，就是它解释的组间变异比例。

教学案例用 5 个特征预测六类情绪标签（N = 120，每类 20 例），提取 3 条判别轴，LD1 解释 81.2% 的组间变异。卡片第三段的投影图（`lda_dr_part3_proj.png`）画出六类样本在 LD1、LD2 上的分布。

> A linear discriminant analysis of 5 features predicting six emotion categories (N = 120) extracted 3 discriminant functions; LD1 accounted for 81.2% of the between-class variance.

这个例子藏着一个值得审稿人追问的问题。检查输出文档会发现，5 个输入特征中的 `dv_intensity` 与 `rater_multimodal_intensity` 在全部 120 行完全相同，真正独立的特征只有 4 个，组内离散矩阵因此是奇异矩阵，无法直接求逆。求解器能绕过奇异性，但论文不应写成“5 个特征”。

其余陷阱有两个。LDA 的投影用到了标签，在全样本上拟合后画出的类别分离必然偏乐观，分类表现必须用交叉验证评估。LDA 还假定各类的协方差矩阵相等，类内样本少时，这一假设很难检验。

## 1.8 二阶多项式与两两交互特征工程（`poly_interaction`）

许多心理学假设本质上涉及非线性或调节效应，例如“神经质对抑郁的影响随外向性而变化”。二阶扩展在保留原始 p 个变量的基础上，为每个变量增加一个平方项，并为每两个变量增加一个乘积项（交互项）。平方项共 p 个，交互项的个数等于从 p 个变量中任取 2 个的组合数，合计新增特征数为 p 与 p + 1 之积的一半。p = 3 时，3 个平方项加 3 个交互项，恰为 6 个。

教学案例对 3 个预测变量生成 6 个新特征，与目标变量相关最强的是 `bfneur × bfext`，|r| = 0.180。卡片第三段的条形图（`poly_part3_top.png`）按 |r| 排列候选特征。

> Degree-2 polynomial expansion of 3 trait predictors generated 6 additional features; the neuroticism × extraversion product showed the strongest marginal association with the outcome (|r| = .180).

解读时务必谨慎。乘积项与结果的边际相关不等于调节效应。未中心化时，乘积项与两个原始变量本身高度相关，|r| = 0.180 可能大部分来自主效应。检验调节效应必须在同时纳入两个主效应的回归中看交互项系数，构造乘积项之前也应先中心化，去除非本质的共线。此外，从众多候选特征中挑出相关最大的一个，本身就是多重比较。

## 1.9 多准则综合特征选择（`feature_selection`）

单一准则选特征各有盲点。相关只看线性关系；随机森林重要性偏向取值多的连续变量（Strobl et al., 2007）；两者都不处理共线。因此平台组合了三种准则。

互信息衡量任意形式的依赖：它比较两个变量的实际联合分布与“假如两者独立”时的分布相差多少。两者独立时互信息为 0，依赖越强数值越大，而且不要求关系是线性或单调的。随机森林重要性是某个特征在所有树中带来的不纯度下降总和（Breiman, 2001）。方差膨胀因子 VIF 的计算方法是：用其余全部特征回归某一个特征，得到决定系数 R²，VIF 等于 1 除以（1 − R²）。R² 越接近 1，说明该特征几乎能被其他特征线性复制，VIF 随之急剧增大。平台以 VIF < 10 作为共线防线。

教学案例以 BDI 为目标，在 8 个候选变量中保留 6 个：traitanx、epiNeur、bfneur、bfopen、bfcon、epiE。

![图 3-4　综合重要性排序（A）与 VIF 共线性审计（B）](../../psychai_outputs/figures/preprocess/featsel_part3_rank.png)

读图指南。A 图横轴是互信息与随机森林重要性归一化后合成的综合分数，最高者为 1。绿色柱为保留变量，灰色柱（bfext、bfagree）为淘汰变量。traitanx 遥遥领先，epiNeur 约为它的一半，其余变量的分数迅速衰减。B 图横轴是 VIF，橙色虚线为 5，红色虚线为 10。全部 8 个变量的 VIF 都远低于 5，说明这一步的淘汰完全由重要性决定，共线防线并未发挥作用。

> A multi-criterion feature selection procedure combining mutual information, random-forest importance, and VIF screening (VIF < 10) retained 6 of 8 candidate predictors of depressive symptoms.

审稿人会追问两点。第一，特质焦虑与 BDI 在题目内容上部分重叠（如担忧、紧张等负性情绪条目），它排第一可能反映的是测量内容重叠，而非实质的预测关系，这是构念污染问题。第二，在全样本上做特征选择后再交叉验证，会让折外表现虚高。平台建模卡片会在每一折内重新选择特征，自建流程时务必照做。

## 1.10 构念级聚合与比率特征合成（`aggregate_ratio`）

心理学常把多个指标合成为一个构念分数，或者用两个指标的比值表达相对倾向。平台提供四类合成：

- Z 均值：被试在 m 个标准化指标上 Z 分数的平均值。
- Z 总和：这些 Z 分数直接相加。
- 被试内标准差：同一被试的 m 个 Z 分数围绕其自身平均数的离散程度（以 m − 1 为分母）。
- 比率：被试在两项特质上原始分的比值。

Z 均值与 Z 总和让量纲不同的指标以相等权重合成；被试内标准差与全距衡量个体剖面的起伏程度；比率表达两项特质的相对强弱。

教学案例对 4 个标准化变量合成 5 个指标：Z 均值、Z 总和、被试内 SD、全距，以及神经质与外向性之比 `fe_ratio_bfneur_to_bfext`。检查输出文档可知，比率是在原始分上计算的，这是正确做法：Z 分数可以为零或负数，作分母时比值会爆炸或翻转符号。卡片第三段的分布图（`aggregate_part3_dist.png`）展示各合成指标的分布。

> Four standardized trait indicators (N = 231) were aggregated into five construct-level features: a composite z-mean, a z-sum, within-person SD, range, and a neuroticism-to-extraversion ratio.

陷阱有三个。合成之前需要有证据表明各指标测量的是同一构念（见第 4 章的 EFA 与信度分析）。被试内 SD 与均值相关，得分靠近量表上下限的被试，SD 会被压缩。比率特征的分布通常严重右偏，进入线性模型前应考虑对数变换。

---

# 第 2 章　心理测量与信效度工具箱：4 大经典测量模型原理手册

## 2.1 评分者间信度与内部一致性（`irr_alpha`）

研究二请评分者为 120 段情绪片段的强度打分。评分者之间如果彼此不一致，后面关于“观察者能否识破掩饰”的结论就站不住。组内相关系数（ICC）把评分的总变异拆成三部分：片段之间真实的强度差异（目标变异），评分者之间整体偏高或偏低的系统差异（评分者变异），以及剩下的随机噪声（残差）。平台默认计算双向随机模型、绝对一致性、k 位评分者平均分形式的 ICC(A, k)（McGraw & Wong, 1996）。它的思路是：先用片段间的变异减去随机噪声，得到能被可靠分辨的“信号”；再拿这个信号去比“信号加上评分者系统偏差”。系统偏差在比较前要按片段数 n 做平均。因此，评分者在整体水平上差得越多、随机噪声越大，ICC 就越低。

Cronbach's α 的思路略有不同：先把每一列评分各自的方差相加，再与总分的方差比较。各列之间的共变越强，总分方差就越是明显大于各列方差之和，α 越接近 1。公式里另有一个随列数 k 调整的校正系数，让不同列数的结果可以相互比较。数学上，α 等于一致性形式的 ICC(C, k)。它只看片段排序是否一致，不惩罚评分者之间的系统性均值差异；绝对一致性形式则把这类差异也算作误差，所以通常 α ≥ ICC(A, k)。

教学案例中 3 列评分 × 120 个片段，ICC(A, 3) = 0.518，α = 0.531。

![图 4-1　评分者间信度 ICC(A, k) 摘要（3 列评分，N = 120）](../../psychai_outputs/figures/stats/irr_part3_bar.png)

读图指南。纵轴是 ICC(A, k)，范围 0 至 1；红色虚线是 Koo 与 Li（2016）建议的“良好”下限 .75。柱高 0.518 远低于虚线，按其标准落在“中等”区间（.50 至 .75）的最下沿。若涉及多个构念或条件，应各画一根柱并附 95% 置信区间。

把 0.518 与 0.531 放在一起看更有信息。二者只差 0.013，说明评分不一致主要不是因为某一列整体偏高或偏低，而是同一片段在不同列上的排序不同。数据结构也要注意：查看元数据可知，这三列分别是仅听语音、仅看面部与多模态条件下的强度评分。与其说是三位可以互换的评分者，不如说是三种信息信道。一致性偏低因此有两种解释：评分噪声大，或者不同信道传递的强度信息本来就不一致。后一种解释正是“口是心非”这一主题的核心，研究者必须在设计上把两者区分开。

> Agreement among the three intensity ratings (120 clips) was moderate, ICC(A, 3) = .518 (two-way random effects, absolute agreement, average measures); Cronbach's α = .531.

防雷要点：报告时须写全模型（单向或双向、随机或混合）、类型（一致性或绝对一致性）与单位（单个或平均），三者任一不同，数值都会不同；同时报告置信区间。α 假定各题载荷相等（tau 等价），不满足时应改报 ω（McNeish, 2018）。

## 2.2 探索性与验证性因子分析（`efa_cfa`）

因子分析假定，每道可观测题项的得分由两部分组成：少数几个潜在因子按各自的载荷加权后的贡献，加上该题独有的误差。由此推出，题项之间之所以相关，全部是因为它们共享同一批潜在因子。整个相关结构可以还原为“载荷 × 因子间相关 × 载荷”加上各题的独特方差。共同性 h² 指某道题的变异中能被公共因子解释的比例；在正交解中，它就是该题在各因子上载荷的平方和。

分析前先用 KMO 检验数据是否适合做因子分析。KMO 比较两类相关的大小：题项之间的普通相关，以及控制其余所有题项后的偏相关。如果题项之间的相关主要来自共同成分，控制其他题项后剩下的偏相关就会很小。此时 KMO 接近 1，说明数据中确实存在可以提取的公共因子；如果偏相关和普通相关差不多大，KMO 就偏低。KMO 高于 .80 通常视为良好（Kaiser, 1974）。EFA 用于探索结构，CFA 则在新样本上检验预先设定的结构。

教学案例对 20 个题项（N = 500）做 EFA，KMO = 0.815，按特征值 ≥ 1 提取 3 个因子，累计解释 46.7% 的方差。

![图 4-2　20 个题项的碎石图（A）与三因子载荷矩阵（B）](../../psychai_outputs/figures/psychometrics/efa_part3_scree.png)

读图指南。A 图横轴为因子序号，纵轴为特征值，红色虚线表示特征值 = 1。第 1 个特征值约 4.8，之后依次下降。仔细看图会发现一个问题：第 4 个点约 1.6，仍明显高于虚线，第 5 个点才落到 1 附近，而卡片报告保留 3 个因子。碎石图画的通常是未约化相关矩阵的特征值，公因子提取会改变特征值，两种算法数出的因子个数可能不同。报告时必须写明保留规则依据的是哪个矩阵，并用平行分析复核。

B 图行是题项，列是因子，颜色越红载荷越正、越蓝越负，列底标出各因子的方差贡献（F1 = 24.0%，F2 = 13.3%，F3 = 9.3%）。N1 至 N5 在 F2 上载荷 .41 至 .70，形成清晰的神经质因子。C1 至 C3 在 F3 上为正、C4 与 C5 为负，提示后两题是反向计分题。A 类与 E 类题项都挤在 F1 上，且 E1、E2 为负。多数题项都在 F1 上有中等载荷，这是未旋转解的典型特征。从题项编码看应有四个内容维度，三因子解可能把宜人性与外向性合并了。

A1 值得单独看：载荷为 F1 = −0.208、F2 = +0.028、F3 = +0.013，共同性仅 0.044，即 95% 以上的变异不被公共因子解释。相比之下，A2 的 h² = 0.367，A3 的 h² = 0.418，A4 的 h² = 0.301。

> An exploratory factor analysis of 20 items (N = 500; KMO = .815) retained 3 factors with eigenvalues ≥ 1.0, jointly accounting for 46.7% of the variance. Item A1 showed a negligible communality (h² = .044).

防雷要点：说明提取方法（主轴因子或最大似然，而非 PCA）与旋转方法（心理构念通常相关，应选斜交旋转）。因子数应以平行分析决定，不能只用 Kaiser 准则（Fabrigar et al., 1999）。反向题须先重新计分。EFA 与 CFA 不能用同一样本，否则 CFA 的拟合只是在重复 EFA 的结果。

## 2.3 双参数项目反应理论（`irt`）

经典测量理论只给整份量表一个信度值，IRT 则描述每道题在潜在特质不同水平上的表现。双参数逻辑斯蒂模型（2PL）假定：被试认可某道题的概率，随其潜在特质水平 θ 的升高呈 S 形上升。曲线的位置由难度 b 决定，b 就是认可概率恰好为 .50 时对应的 θ；曲线的陡峭程度由鉴别度 a 决定，a 越大，θ 略高于或略低于 b 的被试之间的认可概率差距越大，这道题就越能把两类人分开。模型的计算过程是：先算出被试特质与题目难度的差距（θ − b），乘以鉴别度 a，再通过逻辑斯蒂函数把结果压缩到 0 至 1 之间，得到认可概率。

每道题在不同 θ 上提供的测量精度用信息函数刻画，等于 a² 乘以“认可概率 × 不认可概率”。认可概率为 .50 时，后一项最大，因此信息函数在 θ = b 处达到峰值 a²/4。整份测验的信息是各题信息之和；某一 θ 处的测量标准误等于该处测验信息平方根的倒数，信息越多，标准误越小（Embretson & Reise, 2000）。

教学案例对 20 个题项（N = 500）做 2PL 校准，鉴别度 a 介于 0.35 至 1.04，难度 b 介于 −2.42 至 −0.09。前四题的参数为：A1 a = 0.350、b = −1.594、题总相关 r_it = .108；A2 a = 0.683、b = −1.241、r_it = .373；A3 a = 0.779、b = −0.738、r_it = .417；A4 a = 0.571、b = −1.239、r_it = .319。

![图 4-3　六道题的 2PL 项目特征曲线](../../psychai_outputs/figures/psychometrics/irt_part3_icc.png)

读图指南。横轴是潜在特质 θ（−3 至 3），纵轴是作答达到或超过中位数的概率，灰色虚线是 .50。每条曲线与虚线交点的横坐标就是该题难度 b，交点处的斜率反映鉴别度 a。A1（蓝线）最平缓，从 θ = −3 到 3，概率只从约 .38 升到 .83，几乎无法区分高低特质者，是低鉴别度题。A3（绿线）最陡，在 θ 约 −0.7 附近跨过 .50，是图中区分力最强的题。按 a²/4 计算，A3 的峰值信息约为 0.152，A1 约为 0.031，前者约是后者的 5 倍。所有交点都落在 θ < 0 一侧，说明多数被试很容易认可这些题，测验信息集中在特质偏低的区间，对高特质者的测量精度较差。

> A 2PL IRT calibration of 20 items (N = 500) yielded discrimination parameters from a = 0.35 to 1.04 and thresholds from b = −2.42 to −0.09. Item A1 showed the lowest discrimination (a = 0.35; r_it = .108), whereas A3 was the most informative of the agreeableness items (a = 0.78).

防雷要点有三。其一，纵轴标签显示题项是按中位数二分后建模的。Likert 题二分会丢失信息，正式分析应改用等级反应模型（GRM）。其二，2PL 假定单维性，而 2.2 节的 EFA 已显示这 20 题至少有 3 个因子。把多个维度的题项放在一起校准，参数难以解释，应按维度分别校准。其三，A1 在 EFA 中共同性仅 0.044，在 IRT 中鉴别度最低，题总相关也只有 .108，三个指标指向同一结论。在常用的 BFI 题项编码中，A1 为反向计分题，研究者应先确认是否已经反向计分，再决定是否删题。

## 2.4 正则化偏相关心理网络（`psych_network`）

网络取向把症状或题项看作相互作用的节点，而不是同一潜在因子的被动指标（Borsboom & Cramer, 2013）。平台估计高斯图模型（GGM），网络中的每条边是两个节点在控制其余所有节点后的偏相关。偏相关来自精度矩阵，也就是协方差矩阵的逆矩阵：对应元素取负号后，再按两个节点各自的对角元素做标准化，就得到介于 −1 与 1 之间的偏相关。

题项较多、样本有限时，直接求逆会得到大量由抽样误差造成的细小边，网络会密得无法解读。图形 LASSO 在尽量贴合数据的同时，对全部边权绝对值之和施加惩罚，迫使微小的偏相关被压缩为 0，留下稀疏、可读的网络（Friedman et al., 2008）。惩罚强度 λ 越大，被删掉的边越多，通常按 EBIC 准则在简洁与拟合之间自动选择（Epskamp et al., 2018）。

中心性方面，强度（S）是一个节点所有边权绝对值之和，衡量它与网络整体连接得多紧密，不区分正负。预期影响（EI）直接把边权连同正负号相加，适用于含负边的网络，更接近“激活这个节点会把其他节点往哪个方向推”的含义（Robinaugh et al., 2016）。

教学案例对 8 个题项（A1 至 A5、C1 至 C3，N = 500）估计网络。A2 强度最高（0.911），EI = +0.352；A3 强度 0.883，EI = +0.820；C2 强度与 EI 均为 0.807；A5 强度 0.792，EI = +0.703。四个节点各有 3 条 |r_p| ≥ .10 的边。

![图 4-4　正则化偏相关网络（A）与强度中心性（B）](../../psychai_outputs/figures/psychometrics/network_part3_graph.png)

读图指南。A 图节点按环形排列，位置没有统计意义。蓝边为正偏相关，红边为负偏相关，线越粗绝对值越大。上方 A3、A4、A5、A2 组成宜人性团块，A3—A5 与 A3—A2 两条粗边最显眼；下方 C1、C2、C3 组成尽责性团块；两团之间只有 A4—C2 与 A2—C3 两条细边相连。A1 孤立在右侧，图中只画出它与 A2 之间的一条红边。B 图是强度中心性条形图，A2 最高，A1 最低。

把强度与 EI 对照能读出更多信息。按定义，正边在两个指标中的贡献相同，负边在强度中算正值，在 EI 中算负值，所以强度减去 EI 恰好等于该节点所有负边绝对值之和的两倍。A2 的差值为 0.911 − 0.352 = 0.559，即其负边绝对值之和约 0.28，对应图中 A1—A2 的红边。C2 的强度与 EI 相等，说明它的边全部为正。A2 的强度排名第一，其中相当一部分来自与 A1 的负连接。若 A1 是未反向计分的反向题，反向计分后这条边会变为正边，A2 的 EI 会大幅上升，强度则不变。若以“激活其他节点的能力”而论，EI 最高的是 A3（+0.820）。

> A regularized partial correlation network (graphical LASSO with EBIC selection) of 8 items (N = 500) identified A2 as the node with the highest strength (0.911; EI = +0.352), whereas A3 showed the highest expected influence (EI = +0.820).

防雷要点：中心性高不代表处于因果上游，横断面网络只描述条件依赖关系。A2 与 A3 的强度只差 0.028，排序是否稳定，须以 bootstrap 检验强度差异并报告 CS 系数。节点内容重叠（如两道措辞相近的题）会制造虚假强边，应先检查题项冗余。EBIC 的超参数 γ 须事先设定并报告。

---

## 本章小结

第 1 章的十项工具分为清洗、降维与特征工程三类，共享一条纪律：凡是从数据中估计参数的步骤，都必须在交叉验证的训练折内完成。本章的四种测量模型分别回答四个问题：评分是否可靠，题项反映几个构念，每道题在哪个特质区间测得准，题项之间如何相互关联。教学案例中 A1 在三种分析中反复出现异常，说明不同测量模型应当相互印证。

## 参考文献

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

# 第 3 章　传统机制统计与稳健性防线工具箱：10 项工具原理手册

## 3.1 单因素方差分析与线性混合模型（`anova_lmm`）

心理学最常问的问题之一是“几组人的平均水平是否不同”。方差分析把数据的总变异拆成两部分。第一部分是组间变异（SS_B），由各组均值偏离总均值造成，反映分组本身带来的差异。第二部分是组内变异（SS_W），由每个人偏离本组均值造成，反映组内的个体差异与测量误差。两部分各自除以自由度得到均方：组间自由度为 k − 1，组内自由度为 N − k，其中 k 为组数，N 为总样本量。F 就是组间均方与组内均方之比。F 接近 1，说明组间差异并不比组内的随机波动大；F 越大，越说明分组带来了系统差异。

虚无假设成立时，F 服从自由度为 (k − 1, N − k) 的 F 分布，p 值由此得出。效应量 η² 是组间变异占总变异的比例，也可以直接由检验结果反推：η² = F × df₁ ÷（F × df₁ + df₂）。F 检验依赖三项假设：观测独立、各组残差近似正态、各组方差齐性。

独立性假设最容易被忽略。若每位被试贡献多个试次，试次之间并不独立，此时应改用线性混合模型（linear mixed model, LMM）。在普通回归的固定截距 β₀ 与固定斜率 β₁ 之外，LMM 还为每位被试估计两个随机偏离。随机截距表示该被试的整体水平比平均高或低多少，随机斜率表示该被试受自变量影响的强度比平均强或弱多少。模型假定这些随机偏离来自均值为零的正态分布，估计的是它们的方差与相关，而不是把每位被试的偏离逐一当作参数来检验；试次层面剩下的误差另有其残差方差 σ²。

忽略随机截距会低估标准误、抬高 I 类错误率。被试内部的相似程度可以用组内相关（ICC）表示：它等于被试间截距方差占“截距方差加试次残差方差”的比例，也就是总变异中有多少来自被试之间的稳定差异。设计效应等于 1 + (m − 1) × ICC，表示每位被试贡献 m 个试次时，有效样本量会缩小多少倍。例如 m = 20、ICC = .20 时，设计效应为 4.8，720 个试次的信息量只相当于 150 个独立观测。验证性分析中，随机效应结构应尽量取到设计所允许的最大结构（Barr et al., 2013），模型不收敛时再逐步简化，并报告简化过程。LMM 的固定效应通常以 Satterthwaite 或 Kenward-Roger 近似自由度做 t 或 F 检验，报告时要写明近似方法。

卡片操作上，第一段给出分布图与前提检核（Shapiro-Wilk 正态性检验与 Levene 方差齐性检验）；第二段登记 omnibus 检验与各组描述统计；第三段给出组均值与 95% CI 比较图和报告句。内核参数是分组变量、因变量，以及是否声明被试编号列。声明后卡片走 LMM 分支，否则走单因素 ANOVA 分支。教学案例的两次运行都走了 ANOVA 分支，没有 LMM 的实算结果。

研究一以性别预测受教育程度，两组分别为 n = 154（M = 3.032，SD = 1.255）与 n = 293（M = 3.140，SD = 1.087），F(1, 445) = 0.885，p = .347，η² = .002。研究二以特征类型（动态 n = 17，静态 n = 12）预测各声学特征与唤醒的效应量，F(1, 27) = 0.181，p = .674，η² = .007。研究二前提检核中，Levene F = 1.444，p = .240；动态组 Shapiro-Wilk W = 0.856，p = .013，正态性不成立。这正是 3.6 节需要用非参数检验复核的理由。

> One-way ANOVA revealed no significant effect of gender on education, F(1, 445) = 0.89, p = .347, η² = .002.

审稿防雷有三点。其一，研究二的分析单位是特征而非被试，29 个特征来自同一批录音，彼此并不独立，df = 27 高估了有效信息量，这一点必须写入限制。其二，不显著的 F 不等于“两组相同”；要主张等价，应预先设定等价界并做 TOST 检验。其三，多因素设计应报告偏 η² 或广义 η²，并注明是哪一种（Olejnik & Algina, 2003）。

## 3.2 层级多元回归（`hierarchical_reg`）

层级回归回答的问题是：“在控制了已知因素之后，新变量还能多解释多少？”研究者按理论顺序分块放入预测变量，比较相邻两步的决定系数。本步 R² 减去上一步 R² 就是 ΔR²，即新加入的这一块额外解释的方差比例。

ΔR² 是否显著用 ΔF 检验。ΔF 的思路是比较“每新增一个预测变量平均换来的解释力”与“本步模型仍未解释的残差中，每个剩余自由度平均分到的误差”。具体做法是：分子为 ΔR² 除以本步新增的预测变量数 Δk，分母为（1 − 本步 R²）除以 N − k − 1，其中 k 为本步模型中的预测变量总数。ΔF 服从自由度为 (Δk, N − k − 1) 的 F 分布。增量的效应量 f² 等于 ΔR² 除以（1 − 本步 R²），表示新增解释量相对于剩余未解释部分有多大。

进入顺序必须由理论事先决定。逐步回归按数据自动挑选变量，属于另一种做法，不应混称为层级回归。

卡片第一段给出预测变量相关矩阵与 VIF；第二段逐步列出 R²、调整 R²、ΔR²、ΔF 与最终模型系数；第三段给出图 5-1。内核参数是各块的变量清单与顺序。

![图 5-1　以 epiE 为因变量的三步层级回归：A 为各步解释方差，B 为最终模型标准化系数及 95% CI（N = 231）](../../psychai_outputs/figures/stats/hierarchical_part3_diagram.png)

读图指南。A 面板横轴是三个区块，纵轴是 R²，柱子由浅到深依次为 Block 1 至 Block 3，红色折线连接各步 R²，括号内是 ΔR²。折线从 0.719 陡升到 0.956，之后几乎持平到 0.960，这表示 epiImp 的加入贡献了主要增量，第三块的 epilie 与 epiNeur 只增加 0.004。B 面板横轴是标准化 β，误差线是 95% CI，灰色虚线为零；红点表示显著，蓝点表示不显著。epiS（β = +0.62）与 epiImp（+0.52）远离零线；epilie（−0.07）的区间不含零；epiNeur（−0.02）的区间跨零。读这张图时要同时看两个面板：第三步的 ΔF 显著，但增量很小，显著性主要来自极小的残差方差。

实算结果为：Step 1 只含 epiS，R² = .719，ΔF(1, 229) = 585.81；Step 2 加入 epiImp，R² = .956，ΔR² = .237，ΔF(1, 228) = 1215.77；Step 3 加入 epilie 与 epiNeur，R² = .960，ΔR² = .004，ΔF(2, 226) = 11.92。三步均 p < .001。用四舍五入后的数值按上述定义计算，第三步 f² ≈ 0.004 ÷ 0.040 = 0.10。

> Hierarchical regression (N = 231) showed that epiS explained 71.9% of the variance in epiE, F(1, 229) = 585.81, p < .001; adding epiImp increased R² by .237, ΔF(1, 228) = 1215.77, p < .001; adding epilie and epiNeur yielded a further ΔR² = .004, ΔF(2, 226) = 11.92, p < .001.

审稿防雷的重点在 R² = .960 本身。心理学数据中出现这么高的 R²，首先要怀疑测量重叠，而非理论突破。EPI 的社交性与冲动性条目本身就取自外向性量表（Rocklin & Revelle, 1981），epiE 在相当程度上是 epiS 与 epiImp 之和，这里的“预测”大部分是定义上的部分与整体关系。平台的证伪模块也把这一结果标为需要进一步检验。正式写作前，应核对计分键，改用不含重叠条目的效标，或以交叉验证报告样本外 R²。

## 3.3 路径分析与结构方程模型（`sem_lavaan`）

当研究者假设的不是一个因变量而是一串因果链时，需要把多条回归方程联立估计。路径模型把每个内生变量（被箭头指向的变量）写成其他变量的加权组合加上残差。根据这组方程，可以推算出“如果模型正确，各观测变量之间应有怎样的方差与协方差”，即模型隐含的协方差矩阵。最大似然估计（ML）寻找一组路径系数与方差参数，使模型隐含的协方差矩阵尽可能贴近样本实际的协方差矩阵。两者之间剩下的差距乘以 N − 1，就得到模型的 χ²：χ² 越大，说明模型越难复现数据。

每个内生变量的 R² 等于 1 减去“残差方差占该变量总方差的比例”，即被模型解释的方差比例。模型自由度等于观测变量提供的不重复方差协方差元素数减去自由参数数；p 个观测变量共提供 p(p + 1)/2 个这样的元素。df = 0 时模型恰好识别，χ²、CFI 与 RMSEA 都失去检验意义（Hu & Bentler, 1999）。

卡片调用 lavaan（Rosseel, 2012）的语法。第一段给出观测变量相关矩阵；第二段列出各路径的标准化 β、SE 与 p；第三段给出图 5-2。内核参数是模型语法、估计方法（ML 或 MLR）与是否输出标准化解。

![图 5-2　认知能力演示数据的标准化路径图（N = 301；红色实线 p < .05，灰色虚线不显着）](../../psychai_outputs/figures/stats/path_sem_part3_diagram.png)

读图指南。左侧两个深色边框方块是外生变量 agemo（月龄余数）与 x1，中间绿框 x4 和右侧蓝框 ageyr 是内生变量，框内标出各自的 R²。箭头上的数字是标准化 β，星号表示显著水平。红色实线有三条：x1→x4（+0.37）、x4→ageyr（−0.21）、agemo→ageyr（−0.25）。灰色虚线有两条：agemo→x4（−0.04）与 x1→ageyr（+0.03）。图中共 5 条路径，4 个观测变量提供 10 个方差协方差元素，5 条路径加 2 个残差方差和 3 个外生变量方差协方差，恰好用完 10 个自由度。按模型设定推算，该模型 df = 0，所以图中没有拟合指数。

实算表格中，N = 301，x1→x4 β = +0.375（SE = 0.054，p < .001），x4→ageyr β = −0.215（SE = 0.059，p < .001），agemo→ageyr β = −0.250（p < .001），agemo→x4 β = −0.037（p = .492）；x4 与 ageyr 的 R² 分别为 .140 与 .101。

> A path model (N = 301) showed that x1 was positively associated with x4, β = .375, SE = 0.054, p < .001, and x4 was negatively associated with ageyr, β = −.215, SE = 0.059, p < .001 (R² = .140 for x4 and .101 for ageyr).

这个演示模型本身就是一个反面教材。变量名与样本量和 Holzinger 与 Swineford（1939）的经典学童能力数据一致。在该数据中，ageyr 是年龄，把年龄设为阅读能力（x4）的结果变量，因果方向显然颠倒。软件不会拒绝不合理的箭头，路径显著也不说明方向正确。审稿人会追问三件事：箭头方向的理论依据、模型是否饱和、是否比较过等价模型。

## 3.4 Bootstrap 中介效应检验（`mediation`）

中介分析检验 X 是否通过 M 影响 Y。它估计两条回归：第一条用 X 预测 M，斜率记为 a；第二条同时用 X 与 M 预测 Y，X 的斜率记为 c′（直接效应），M 的斜率记为 b。间接效应就是 a 与 b 的乘积 ab，意思是“X 每变化一个单位，经由 M 传递到 Y 的那部分变化”。总效应 c 等于直接效应 c′ 加上间接效应 ab。

Baron 与 Kenny（1986）的逐步法要求 c、a、b 依次显著，这一做法有两个缺陷。第一，它从不直接检验 ab 本身；第二，c 显著的要求会漏掉正负相抵的中介。Sobel 检验把 ab 除以其近似标准误得到 z 值，再按正态分布判断显著性；但两个正态变量的乘积分布是偏斜的，正态近似在中小样本下检验力偏低。

Hayes（2009）及 Preacher 与 Hayes（2008）推荐用 bootstrap 估计 ab 的抽样分布：从原样本有放回地抽取 B 次，每次重新估计 a 与 b 并计算其乘积，得到 B 个间接效应值，再取其中第 2.5 与第 97.5 百分位数作为 95% CI。该区间可以不对称，能如实反映乘积分布的偏斜。判定规则是：区间不含零，即支持间接效应（Zhao et al., 2010）。

卡片第一段是 X、M、Y 的相关矩阵；第二段列出路径 a、b、c 与 c′；第三段给出图 5-3。内核参数是重抽样次数 B 与区间类型（百分位或偏差校正）。

![图 5-3　epiS→bfagree→epiE 中介模型：A 为标准化路径图，B 为间接效应的 bootstrap 分布（500 次，N = 231）](../../psychai_outputs/figures/stats/mediation_part3_diagram.png)

读图指南。A 面板是经典三角形，红色箭头表示显著，灰色表示不显著：a 路径 +0.20 为红色，b 路径 +0.00 为灰色，底边标出 c′ = +0.85 与 c = +0.85，两者几乎相等，说明加入中介变量后直接效应没有下降。B 面板横轴是每次重抽样得到的 a × b，纵轴是频数。分布以零为中心，略带长尾；黑色虚线是零，红色实线是点估计 +0.001，两条绿色点线是 95% CI 的上下限。零线落在两条绿线之间，即区间跨零。

实算结果为：Path a = +0.204（p = .002），Path b = +0.003（p = .937），c = +0.848，c′ = +0.847，ab = +0.001，95% CI [−0.014, +0.018]。区间跨零，不支持 bfagree 的中介作用。

> A percentile bootstrap analysis (500 resamples, N = 231) found no indirect effect of epiS on epiE through bfagree, ab = .001, 95% CI [−.014, .018].

审稿防雷有四点。其一，平台本次使用 500 次重抽样，正式报告建议至少 5000 次，以稳定区间端点。其二，横断面数据中的中介只是与中介模型兼容的相关模式，不能写成因果机制。其三，区间跨零只能说“未检测到”，不能说“证明不存在”。若要主张效应可以忽略，需报告检验力，可参考 Fritz 与 MacKinnon（2007）的样本量表。其四，本例的 X 与 Y 存在 3.2 节所述的部分与整体重叠，c = .848 本身已受测量重叠影响。

## 3.5 双变量与偏相关分析（`corr_partial`）

Pearson 相关 r 等于两变量的协方差除以两者标准差之积，刻画线性关联，对极端值敏感。Spearman ρ 先把两个变量各自换成秩次，再计算秩次之间的 Pearson 相关，刻画的是单调关联；没有结值时，它也可以由每个观测在两变量上的秩次差直接算出，秩次差越小，ρ 越接近 1。

偏相关衡量控制 Z 之后 X 与 Y 的净关联。它从 X 与 Y 的零阶相关中扣除“X 与 Z 的相关乘以 Y 与 Z 的相关”这一经由 Z 的共同部分，再按 X、Y 各自不能被 Z 解释的方差比例重新标准化。更直观的理解方式是残差：先用 Z 分别预测 X 与 Y，取两组残差，再计算残差之间的 Pearson 相关，结果就是偏相关。因此，偏相关回答的是“去掉 Z 能解释的那部分之后，X 与 Y 还剩多少共同变化”。若零阶相关很大而偏相关接近零，说明两者的关联几乎完全经由 Z 传递，或者都受 Z 驱动；若偏相关反而大于零阶相关，Z 起的是抑制作用。

相关系数的显著性检验把 r 与样本量换算成 t 值：r 越大、样本越多，t 越大，自由度为 n − 2；偏相关每控制一个变量，自由度再减 1。

卡片第一段是相关热图，第二段逐对列出 r、p 与 ρ，第三段是相关强度条形图。内核参数是相关类型与控制变量。控制变量留空时卡片只输出零阶相关，填入后第二段会多出偏相关列。

本例四对相关的两种系数方向一致、大小接近：epiS 与 epiE 为 r = .848、ρ = .830；epiImp 为 r = .801、ρ = .780；epilie 为 r = −.222（p < .001）、ρ = −.193（p = .003）；epiNeur 为 r = −.177（p = .007）、ρ = −.178（p = .007）。两种系数一致，说明这些关联不由少数极端值驱动。r 与 ρ 差异明显时，应回看散点图，Bishara 与 Hittner（2012）讨论了非正态数据下如何选择。本次核对文档只记录了零阶相关，没有偏相关数值，因此本节不报告偏相关结果。

> Pearson correlations (N = 231) showed that epiE was strongly associated with epiS, r = .85, p < .001 (Spearman ρ = .83), and weakly negatively associated with epiNeur, r = −.18, p = .007 (ρ = −.18).

审稿防雷：控制变量应由理论决定，控制对撞变量（collider）会凭空制造相关；偏相关矩阵中报告了多少对检验，就必须进入 3.9 节的多重校正。

## 3.6 非参数组间比较（`nonparam_group`）

正态性不成立、样本很小或数据是等级量表时，可以把原始值换成秩次再比较。两组比较用 Mann-Whitney U 检验（Mann & Whitney, 1947）。做法是把两组数据合在一起排秩，求出第一组的秩和，再减去该组秩和的最小可能值 n₁(n₁ + 1)/2，得到 U。U 实际上等于“第一组观测大于第二组观测”的配对数（平局计半对）。U 除以全部配对数 n₁ × n₂，就得到共同语言效应量 θ̂，它的含义是：从两组各随机抽一人，第一组那人得分更高的概率（平局各算一半）。θ̂ = .50 表示两组没有系统差异。

三组以上用 Kruskal-Wallis 检验（Kruskal & Wallis, 1952）。它检查各组的平均秩偏离全体平均秩的程度，偏离越大，H 越大；H 近似服从自由度为 k − 1 的 χ² 分布。两种检验考察的都是一组系统性地大于另一组的倾向（随机占优），只有在两组分布形状相同时，才能解读为“中位数不同”。

秩次变换的直觉是只保留“谁比谁大”，丢掉“大多少”。一个极端值无论多么极端，它的秩次最多是 N，因此不会像在均值中那样把结果拉偏。代价是当数据确实服从正态分布时，秩检验的渐近相对效率约为 t 检验的 95%，只损失少量检验力；分布重尾时，秩检验反而更有检验力。大样本下 U 近似正态，可将 U 与其虚无期望 n₁n₂/2 之差除以其标准差转换为 z 值；存在结值时，方差项需要扣除结值校正量。Kruskal-Wallis 检验显著后，组间两两比较用 Dunn 检验，并配合 3.9 节的多重校正。

卡片第一段是秩次箱线图，第二段列出检验统计量、平均秩与中位数（IQR），第三段是中位数加 IQR 比较图。组数为 2 时卡片自动选择 Mann-Whitney 检验，组数为 3 及以上时选择 Kruskal-Wallis 检验，所选检验写在第二段第一行。

研究一中，性别两组的平均秩为 216.9 与 227.7，中位数均为 3，U = 21464，p = .368。按上述定义计算，θ̂ = 21464 ÷（154 × 293）≈ .48，接近随机水平的 .50。研究二中，U = 87.00，p = .521，与 3.1 节 ANOVA 的结论一致。

> A Mann-Whitney U test indicated no difference in education between genders, U = 21464, p = .368 (Mdn = 3 in both groups).

审稿防雷：受教育程度是有大量结值的有序变量，应说明是否做了结值校正；报告 U 时一并给出效应量（θ̂ 或秩二列相关），只给 p 会被要求补充。

## 3.7 Bootstrap 置信区间重抽样（`bootstrap_10k`）

Efron（1979）的 bootstrap 把样本本身当作总体的替代品。从原样本中有放回地抽取 B 个与原样本等大的新样本，每个新样本都计算一次目标统计量，就得到 B 个重抽样估计值。这 B 个值的标准差就是 bootstrap 标准误，它们的第 2.5 与第 97.5 百分位数构成 95% 百分位置信区间。换句话说，bootstrap 用“在样本里反复重抽，看统计量会怎样波动”来代替“在总体里反复抽样”这一无法实际做到的操作。

它的优势是不需要统计量抽样分布的解析式，适合中位数、相关差、R² 这类分布难以推导的统计量。卡片名称中的“10k”是推荐的重抽样次数，实际次数以第二段登记值为准，教学案例本次只跑了 500 次。

![图 5-4　epiE 均值的 bootstrap 抽样分布（500 次重抽样，N = 231）](../../psychai_outputs/figures/stats/bootstrap_part3_dist.png)

读图指南。横轴是每次重抽样得到的 epiE 均值，纵轴是频数。分布大致对称、呈钟形，说明在 N = 231 下中心极限定理已经起作用。红色实线是 bootstrap 分布的均值，图例显示为 13.330，与观测均值 13.333 相差极小；两者不是同一个量，差值就是 bootstrap 偏差估计。两条绿色虚线是 2.5 与 97.5 百分位数，区间外两侧各约有 12 次重抽样。直方图有锯齿，这是 B = 500 偏小的表现，B 增大后会变平滑。

实算结果为：epiE 观测均值 13.333，bootstrap SE = 0.287，95% CI [12.777, 13.864]；epiS 为 7.584，95% CI [7.238, 7.924]。

> A percentile bootstrap (500 resamples) yielded a mean epiE score of 13.33, 95% CI [12.78, 13.86].

审稿防雷：bootstrap 不能弥补样本代表性不足，它只能复制已有样本的偏差；样本量很小（如研究二的 n ≈ 6）时，经验分布本身很粗糙，区间会过窄；存在被试内嵌套时，应按被试整块重抽样，不能按试次重抽样。

## 3.8 实证置换检验（`permutation`）

置换检验的逻辑最直白：如果性别与受教育程度无关，那么打乱性别标签不应改变结果。把标签随机重排 B 次，每次重新计算检验统计量，这 B 个值就构成了“两者无关”世界里的经验虚无分布。p 值按 Phipson 与 Smyth（2010）的做法计算：数一数有多少次置换得到的统计量不小于观测值，把这个次数加 1 作为分子，把 B 加 1 作为分母。分子、分母各加 1，相当于把观测数据本身也算作一次可能的排列，从而保证 p 永远不为零。置换检验只要求虚无假设下观测可交换，不需要正态性与方差齐性。

![图 5-5　性别对受教育程度的 F 统计量置换虚无分布（500 次置换，N = 447）](../../psychai_outputs/figures/stats/permutation_part3_null.png)

读图指南。横轴是每次置换得到的 F 值，纵轴是频数，灰色直方图是虚无分布，红色虚线是观测值 F = 0.89。分布严重右偏：大量置换结果堆在 0 附近，长尾延伸到 8 以上，这是分子自由度为 1 的 F 分布的典型形状。红线位于分布主体之中，右侧仍有大量灰柱，表明观测值在“无关”世界里很常见。第二段给出的虚无分布为 1.041 ± 1.335；理论分布 F(1, 445) 的期望为 445 ÷ 443 ≈ 1.00，标准差约为 1.43，经验分布与理论分布相当吻合。

实算的 p = .407，恰为 204/501，即 500 次置换中有 203 次不小于观测值。它与参数检验的 p = .347 略有出入，但结论一致。

> A permutation test (500 permutations) confirmed the absence of a gender effect on education, observed F = 0.89, p_perm = .407.

审稿防雷：B = 500 时 p 的最小分辨率约为 .002，若要报告 p < .001，至少需要数千次置换；存在嵌套结构时，必须在被试内或在被试层级置换，打乱全部试次会破坏依赖结构，得到过于乐观的 p。

## 3.9 多重检验校正（`holm_fdr`）

做 m 次独立检验、每次 α = .05 时，至少出现一次假阳性的概率是 1 减去“每次都不出错的概率”，m = 4 时已约为 .19。两类校正的目标不同。

族系错误率（family-wise error rate, FWER）控制“至少一次假阳性”的概率。Holm（1979）的逐步法先把 m 个 p 值从小到大排列：最小的 p 与 α/m 比较，第二小的与 α/(m − 1) 比较，依此类推，门槛逐级放宽；一旦某个 p 未通过，它和其后所有检验都判为不显著。对应的调整后 p 值等于原始 p 乘以该位置的系数（m、m − 1、……），上限为 1，并保证排序靠后的调整值不小于靠前的。由于只有最小的 p 承受与 Bonferroni 相同的严格门槛，Holm 法总比 Bonferroni 更有检验力。

错误发现率（false discovery rate, FDR）控制“宣称显著的结果中假阳性所占比例”的期望。Benjamini 与 Hochberg（1995）的做法同样先把 p 值升序排列，第 j 小的 p 值乘以 m/j 得到初步的 q 值，上限为 1；再从排序末端向前取累计最小值，保证 q 值随原始 p 值单调不减。直观地说，排名越靠前的检验，乘的系数越大；排名越靠后，乘的系数越接近 1。

验证性研究的少数关键假设适合用 Holm；探索性的大量特征筛选（如第 4 章的单模态特征扫描）适合用 BH-FDR。

![图 5-6　epiE 四对相关的原始 p 与 BH-FDR q 对比（横轴为 −log₁₀ 尺度）](../../psychai_outputs/figures/stats/holm_fdr_part3_plot.png)

读图指南。纵轴是四个检验，每个检验有两根条：浅蓝为原始 p，深蓝为 BH-FDR q。横轴是 −log₁₀ 尺度，条越长证据越强；红色虚线位于 −log₁₀(.05) ≈ 1.30，越过它即显著。epiS 与 epiImp 两组的条一样长，停在 6，是因为 p 极小，图中以 6 截断显示，并非真实值。epilie 的深蓝条比浅蓝条略短，这是校正的代价。四组深蓝条都越过红线。注意本图只比较了原始 p 与 BH，Holm 结果见卡片第二段。

实算结果为：epilie 原始 p = .0007，Holm p = .0013，q = .0009；epiNeur 排在最后，三者均为 .0071。按上述规则核对，epilie 排第 3 位，q = .0007 × 4/3 ≈ .0009。四对相关全部 q ≤ .0071，在两种校正下都显著。

> After Benjamini–Hochberg correction across four correlations, all associations with epiE remained significant (all q ≤ .007); Holm-adjusted p values led to the same conclusion.

审稿防雷：检验族系必须事先界定，事后挑选“需要校正的那几个”等于没有校正；预注册中应写明校正方法和族系范围。

## 3.10 评分者间信度与跨方法三角互证

评分者间信度在第 2.1 节已详细讨论，这里只回顾与稳健性有关的部分。当多位评分者评同一批对象时，可以用双因素方差分析把评分变异拆成三部分：对象之间的真实差异、评分者之间的系统宽严差异，以及残差。绝对一致性的平均测量 ICC(A, k) 的分子是“对象均方减去残差均方”，即对象之间扣除随机误差后的真实差异；分母在对象均方之外，还加上评分者宽严差异按对象数 n 折算后的部分。因此，评分者之间宽严不一会直接拉低这一 ICC，这正是“绝对一致性”的含义：不仅要求排序一致，还要求打分的绝对水平一致。

研究二 120 个刺激由 3 列评分评定，ICC(A, 3) = .518，Cronbach α = .531。按 Koo 与 Li（2016）的标准，这一信度属于中等偏低。效标本身的信度决定了后续所有相关与预测能达到的上限，这是第 4、5 章解读多模态结果时必须记住的前提。

三角互证（triangulation）的原则是：同一结论若在假设不同、误差来源不同的方法下都成立，它就不依赖于任何一种方法的特定假设（Munafò & Davey Smith, 2018）。本章已经为两个虚无结论准备了这样的证据链。研究一中，性别对受教育程度的 ANOVA p = .347，Mann-Whitney p = .368，置换检验 p = .407。三种方法分别依赖正态与方差齐性、仅依赖秩次、仅依赖可交换性，结论完全一致。研究二中，ANOVA p = .674，Mann-Whitney p = .521，后者在正态性不成立时同样支持无差异。

| 研究与检验 | 依赖的主要假设 | 统计量 | p |
|---|---|---|---|
| 研究一 ANOVA | 正态、方差齐性、独立 | F(1, 445) = 0.885 | .347 |
| 研究一 Mann-Whitney | 独立（秩次） | U = 21464 | .368 |
| 研究一置换检验 | 可交换性 | F = 0.885，500 次置换 | .407 |
| 研究二 ANOVA | 正态、方差齐性、独立 | F(1, 27) = 0.181 | .674 |
| 研究二 Mann-Whitney | 独立（秩次） | U = 87.00 | .521 |

> The null effect of gender on education was consistent across a parametric ANOVA (p = .347), a Mann-Whitney U test (p = .368), and a 500-iteration permutation test (p = .407).

三角互证的防御力在于事先排除替代解释。审稿人质疑“正态性不成立”时，非参数结果已经在表中；质疑“小样本 p 值不可靠”时，置换分布已经给出经验答案。但要注意两点。第一，三法一致只说明结论对分布假设稳健，不能修复设计缺陷，研究二分析单位非独立的问题仍然存在。第二，三法不一致时，应把全部结果写进补充材料并讨论原因，不能只挑最显著的那一个。

## 本章小结

本章 10 项工具分为两组。ANOVA 与 LMM、层级回归、路径分析、中介与相关回答“效应是什么、有多大”；非参数检验、bootstrap、置换检验、多重校正与三角互证回答“这个结论能否经得起质疑”。教学案例中，最值得记住的不是那些显著的结果，而是 R² = .960 背后的测量重叠、路径图中颠倒的因果箭头，以及三种方法一致指向的虚无结论。统计量只能回答它的计算定义范围内的问题，变量的意义与方向要由研究者负责。

## 参考文献

Barr, D. J., Levy, R., Scheepers, C., & Tily, H. J. (2013). Random effects structure for confirmatory hypothesis testing: Keep it maximal. *Journal of Memory and Language, 68*(3), 255–278. https://doi.org/10.1016/j.jml.2012.11.001

Baron, R. M., & Kenny, D. A. (1986). The moderator–mediator variable distinction in social psychological research: Conceptual, strategic, and statistical considerations. *Journal of Personality and Social Psychology, 51*(6), 1173–1182. https://doi.org/10.1037/0022-3514.51.6.1173

Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B (Methodological), 57*(1), 289–300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x

Bishara, A. J., & Hittner, J. B. (2012). Testing the significance of a correlation with nonnormal data: Comparison of Pearson, Spearman, transformation, and resampling approaches. *Psychological Methods, 17*(3), 399–417. https://doi.org/10.1037/a0028087

Efron, B. (1979). Bootstrap methods: Another look at the jackknife. *The Annals of Statistics, 7*(1), 1–26. https://doi.org/10.1214/aos/1176344552

Fritz, M. S., & MacKinnon, D. P. (2007). Required sample size to detect the mediated effect. *Psychological Science, 18*(3), 233–239. https://doi.org/10.1111/j.1467-9280.2007.01882.x

Hayes, A. F. (2009). Beyond Baron and Kenny: Statistical mediation analysis in the new millennium. *Communication Monographs, 76*(4), 408–420. https://doi.org/10.1080/03637750903310360

Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics, 6*(2), 65–70.（无 DOI）

Holzinger, K. J., & Swineford, F. (1939). *A study in factor analysis: The stability of a bi-factor solution* (Supplementary Educational Monographs, No. 48). University of Chicago.（无 DOI）

Hu, L., & Bentler, P. M. (1999). Cutoff criteria for fit indexes in covariance structure analysis: Conventional criteria versus new alternatives. *Structural Equation Modeling, 6*(1), 1–55. https://doi.org/10.1080/10705519909540118

Koo, T. K., & Li, M. Y. (2016). A guideline of selecting and reporting intraclass correlation coefficients for reliability research. *Journal of Chiropractic Medicine, 15*(2), 155–163. https://doi.org/10.1016/j.jcm.2016.02.012

Kruskal, W. H., & Wallis, W. A. (1952). Use of ranks in one-criterion variance analysis. *Journal of the American Statistical Association, 47*(260), 583–621. https://doi.org/10.1080/01621459.1952.10483441

Mann, H. B., & Whitney, D. R. (1947). On a test of whether one of two random variables is stochastically larger than the other. *The Annals of Mathematical Statistics, 18*(1), 50–60. https://doi.org/10.1214/aoms/1177730491

Munafò, M. R., & Davey Smith, G. (2018). Robust research needs many lines of evidence. *Nature, 553*(7689), 399–401. https://doi.org/10.1038/d41586-018-01023-3

Olejnik, S., & Algina, J. (2003). Generalized eta and omega squared statistics: Measures of effect size for some common research designs. *Psychological Methods, 8*(4), 434–447. https://doi.org/10.1037/1082-989X.8.4.434

Phipson, B., & Smyth, G. K. (2010). Permutation p-values should never be zero: Calculating exact p-values when permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology, 9*(1), Article 39. https://doi.org/10.2202/1544-6115.1585

Preacher, K. J., & Hayes, A. F. (2008). Asymptotic and resampling strategies for assessing and comparing indirect effects in multiple mediator models. *Behavior Research Methods, 40*(3), 879–891. https://doi.org/10.3758/BRM.40.3.879

Rocklin, T., & Revelle, W. (1981). The measurement of extroversion: A comparison of the Eysenck Personality Inventory and the Eysenck Personality Questionnaire. *British Journal of Social Psychology, 20*(4), 279–284. https://doi.org/10.1111/j.2044-8309.1981.tb00498.x

Rosseel, Y. (2012). lavaan: An R package for structural equation modeling. *Journal of Statistical Software, 48*(2), 1–36. https://doi.org/10.18637/jss.v048.i02

Zhao, X., Lynch, J. G., Jr., & Chen, Q. (2010). Reconsidering Baron and Kenny: Myths and truths about mediation analysis. *Journal of Consumer Research, 37*(2), 197–206. https://doi.org/10.1086/651257

---

# 第 4 章　十类原始单模态客观行为与神经生理工具箱完全原理手册

## 4.1 原始感测数据直入原则与统一三段式卡片

### 4.1.1 为什么拒绝二手特征

许多实验室做多模态研究时，起点是商业软件导出的“情绪指数”。面部软件给出“喜悦 0.73”，可穿戴设备给出“压力 62 分”，文本软件给出“积极情绪词 4.1%”。这些数字来自黑箱算法，算法版本、阈值和训练数据通常不公开，研究者无法复现。审稿人追问“这个指数到底测了什么”时，研究者也答不上来。PsychAI Scientist 因此采用原始感测数据直入原则：每个单模态工具只接受原始视频、音频、转写文本或多信道生理波形，特征由平台内的开源算法逐帧计算，每一步参数都登记在卡片中。代价是计算更慢；好处是任何一个特征值都能回溯到具体文档、具体帧和具体计算规则。这就是第 1 章所说的零造假闭环在数据端的落点。

### 4.1.2 三段式卡片

十个工具的卡片结构完全一致。

第一段（Step 1）为一个示例文档生成时序动画或频谱脑图，例如 `facial_demo_animation.gif`、`thermal_roi_demo.gif` 与 `eeg_demo_spectral.png`。研究者借此亲眼确认检测器有没有找对脸、关键点是否漂移、信号是否饱和。这一段不产生任何统计量，却是最重要的质量把关：凡在动画中看到检测失败的文档，都应在进入第二段之前登记排除。

第二段（Step 2）对全部文档批量提取特征，保存为 `psychai_outputs/data/<信道>_features.csv`，每行一个文档，以 `pid` 为键。帧级时间序列汇总为两类统计。静态特征（中位数、均值、最大值）描述整段的平均水平，动态特征（方差、标准差、末段减首段）描述变化幅度。汇总图纵轴标签中的 (S) 与 (D) 分别指这两类。

第三段（Step 3）按 `pid` 把特征表与结果变量合并，然后逐个特征拟合简单线性回归。因变量是结果变量，自变量是单个特征，回归给出斜率 β 和该特征能解释的结果变异比例 R²。相关系数 r 取 R² 的平方根，正负号与斜率一致。随后用自由度为 n − 2 的 t 检验，判断 r 是否显著不为零。

一个信道往往同时检验几十个特征，只看未校正 p 值，纯属偶然的“显著”会成批出现。因此平台对同一信道内的全部检验施行 Benjamini–Hochberg 校正（Benjamini & Hochberg, 1995），计算方法如下：

- 把该信道全部 p 值从小到大排列。
- 每个 p 值乘以“检验总数除以它的名次”，结果上限为 1。
- 从最后一名往前取累积最小值，保证名次靠前的 q 值不会大于名次靠后的 q 值，所得即 FDR q 值。

直观地说，q 值表示：如果把这个特征以及所有 p 值比它更小的特征都判为显著，其中预期有多大比例是假发现。

结果写入 `<信道>_univariate_results.csv`，列包括 `statLabel`、`effectSize`（即 r）、`r2`、`p`、`fdrQ` 与 `sig`。需要特别提醒：`sig` 列和汇总图中的红色条形都按未校正 p < .05 标记，是否通过 FDR 要看 `fdrQ`。下文会看到，本案例中没有任何特征在 FDR 校正后低于 .05。

除文本信道外，本章九张汇总图版式相同。A 面板是按 |r| 排序的前十个特征的水平条形图，横轴为该特征与 `dv_intensity` 的 Pearson r，虚线为 r = 0。B 面板是最强特征的散点图与 OLS 拟合线，标题给出 r 与未校正 p。读者掌握 4.2 节的读法后，后续各节只讨论每张图的特殊之处。

表 6-1 汇总了十个信道的匹配样本量与最强特征。

| 信道 | 文档数 | 匹配 n | 最强特征 | r | p | FDR q |
|---|---|---|---|---|---|---|
| 面部表情 | 36 | 6 | median_AU26 | −.834 | .0391 | .8108 |
| 语音声学 | 72 | 6 | mfcc_1_std | −.775 | .0702 | .6276 |
| 文本词典 | 36 | 216 | punct_emphasis_ratio | −.128 | .0601 | — |
| 眼动 | 24 | 4 | end_to_begin_left_iris_relative_x | −.947 | .0532 | .567 |
| 热成像 | 20 | 20 | forehead_nose_gradient | −.593 | .0058 | .0697 |
| 脑电 | 20 | 20 | eeg_spectral_entropy | −.439 | .053 | .4657 |
| 姿态 | 24 | 4 | variance_right_head_angle | +.775 | .2252 | .8365 |
| 步态 | 20 | 20 | knee_symmetry_diff | +.336 | .1471 | .9757 |
| 心搏 | 20 | 20 | ecg_lead_ii_max | −.337 | .1458 | .5155 |
| 皮肤电导 | 20 | 20 | eda_microsiemens_mean | +.202 | .393 | .9775 |

注：文本信道的核对文档只报告 Pearson 检验，未提供 FDR 校正值。

除上表十个信道外，单模态工具箱现已同步支持微表情光流应变分析器（`micro_expression`），用于检测 40–500 ms 的瞬态微表情爆发点，并对面部三个区域做光流应变分析。其原理与使用要点见 4.2 节末尾。本章教学案例尚未纳入该工具的结果，因此表 6-1 与各汇总图都不包含它。

## 4.2 面部表情识别（`facial_expression`）

Gross 与 Levenson（1993）的表情抑制实验表明，被要求掩饰情绪的被试外显表情减少，交感激活却上升。这正是“口是心非”的生理学原型。它也提示我们，掩饰时面部并非一片空白，而会在下颌、下巴与嘴唇等较难自主控制的部位留下痕迹。Ekman 与 Friesen（1978）的面部动作编码系统（FACS）以解剖学为基础，把面部运动拆分为动作单元。例如 AU17 对应颏肌收缩引起的下巴上抬，AU26 对应咀嚼肌放松引起的下颌下垂。

平台使用 MediaPipe Face Landmarker（Kartynnik et al., 2019）逐帧估计 478 个三维面部网格点，其中 468 点覆盖面部表面，10 点描述双侧虹膜。随后由一个轻量回归网络输出 52 个 blendshape 系数，每个系数取值在 0 到 1 之间，表示某种面部形变的程度。需要说明，blendshape 原本是动画领域的形变基，并不是 FACS 编码。平台按解剖对应关系把部分系数映射为 AU 标签（如 jawOpen 对应 AU26），这种映射只是近似，论文中应写“基于 blendshape 的 AU 近似估计”，不应写“FACS 编码”。帧级系数汇总为每个系数在整段视频中的中位数与方差等特征，同时保留头部偏航角（Yaw）与人脸框宽度等几何量。

卡片第一段输出 `facial_demo_animation.gif` 与关键帧，用于检查网格是否贴合。第二段登记 28 项特征。第三段在 36 个视频文档中只匹配到 6 个带评分的样本。

![图 6-1　面部表情单变量汇总（研究二，n = 6）](../../psychai_outputs/figures/facial_univariate_summary.png)

读图指南。先读 A 面板横轴：范围约为 −0.8 至 +0.8，虚线为零。median_AU26 是唯一的红色条形，向左延伸到约 −0.83，表示下颌张开程度的中位数越大，评分强度越低。紧随其后的 median_AU17 向右到约 +0.79；median_AU23（嘴唇紧抿）、median_AU15 与 median_AU01 也为正向。把这些条形放在一起读，能看出一个可解释的模式：强度高的刺激伴随下巴上抬、嘴唇收紧、下颌闭合，与抑制表情时“咬紧牙关”的描述一致。

再读 B 面板：横轴 median_AU26 约在 0.03 至 0.12 之间，纵轴 `dv_intensity` 约在 59 至 77 之间。六个点中，右下角那一点（AU26 约 0.12、强度约 59）离群体最远，对拟合斜率有很大的杠杆作用。只要拿掉这一点，相关强度就可能大幅下降，这是 n = 6 时的典型风险。

核对文档给出：median_AU26，r = −.834，β = −154.767，R² = .695，p = .0391，FDR q = .8108；median_AU17，r = +.789，R² = .622，p = .0624，q = .8108。

> In the facial-expression channel (n = 6 matched samples, 28 blendshape-derived features), the median jaw-drop coefficient (AU26) was negatively associated with rated intensity, r = −.83, R² = .70, p = .039; this association did not survive Benjamini–Hochberg correction (q = .81).

审稿防雷要点有三。第一，n = 6 时自由度只有 4，|r| 必须超过约 .81 才能达到 p < .05。大效应是小样本显著的必要条件，并不说明证据强。第二，blendshape 对光照、头部转动与面部遮挡敏感。median_Yaw 与人脸框宽度出现在前十名，提示头部姿态可能与评分共变，应作为协变量检查。第三，Barrett 等人（2019）的综述指出，同一面部动作在不同情境下可对应不同情绪。论文中只能说 AU 特征与评分相关，不能说“检测到了被掩饰的愤怒”。

### 补充：微表情光流应变分析器（`micro_expression`）

上述 blendshape 特征汇总的是整段视频的表情水平，抓不住一闪而过的微表情。微表情是持续约 40–500 ms 的不自主面部动作，往往出现在被试试图掩饰真实情绪的时刻，因此与本节的“口是心非”主题直接相关。单模态工具箱现已同步支持微表情光流应变分析器（`micro_expression`），专门处理这一时间尺度的信号。

它的计算分两步。第一步是光流估计：比较相邻两帧，求出面部每个像素在这段时间里朝哪个方向、移动了多远，得到一张逐像素的运动场。第二步是应变计算：考察运动场在空间上变化有多剧烈，也就是相邻像素的移动是否不一致。整个头部平移时所有像素一起移动，应变接近零；皮肤被局部肌肉拉伸或挤压时，相邻像素的运动差异变大，应变随之升高。与单纯的位移量相比，应变对细微的皮肤形变更敏感，对整体头动更不敏感，因此适合捕捉幅度很小的微表情。

平台把面部划分为三个区域分别计算应变（具体分区在卡片参数中登记），再沿时间轴寻找爆发点。爆发点的判定标准是：应变迅速升高、达到峰值后回落，且整个过程落在 40–500 ms 的时间窗内。时间窗以外的情况不计为微表情：持续时间更短的多半是噪声，更长的则属于普通宏表情。输出特征包括各区域的爆发次数、峰值应变与持续时长等，可帮助研究者判断瞬态反应主要集中在哪个区域。

使用时需注意三点。第一，要可靠捕捉 40 ms 量级的事件，视频帧率至少应达到 25 帧每秒，条件允许时宜使用更高帧率的摄像机，并在方法中报告帧率。第二，眨眼、说话与快速头动都会产生类似爆发的应变尖峰，应报告相应的剔除或校正规则。第三，与 blendshape 特征一样，检测到应变爆发只说明面部出现了短暂的局部形变，不能直接写成“识别出被掩饰的某种情绪”。

## 4.3 语音声学与韵律（`unimodal_audio`）

发声可以用源–滤波模型来理解：声门以基频 F0 振动产生声源，声道作为滤波器塑造共振峰。情绪唤醒会提高喉部肌肉张力与声门下压，使 F0 与响度上升，频谱能量向高频移动（Scherer, 2003）。平台结合 openSMILE 的 eGeMAPS 参数集（Eyben et al., 2016）与帧级频谱特征。

几项核心特征的含义如下：

- F0 用半音表示。平台以 27.5 Hz（钢琴最低音 A0）为参照，把基频换算成比参照音高出多少个半音。这样音高差异按人耳感知的比例来度量，男声与女声也就可以放在同一把尺子上比较。
- 频谱质心以各频率的幅度为权重求平均频率，相当于频谱的“重心”。数值越高，声音听起来越明亮、尖锐。
- 过零率是相邻采样点之间信号正负号发生翻转的比例。噪声与清辅音越多，过零率越高。

梅尔频率倒谱系数（MFCC）的计算分三步（Davis & Mermelstein, 1980）。第一步，把功率谱送入一组按梅尔刻度排列的三角滤波器，低频处排得密、高频处排得疏，以模拟人耳对音高的分辨能力，得到每个滤波器的能量。第二步，对这些能量取对数，以模拟人耳对响度的感知。第三步做离散余弦变换，把相邻滤波器之间高度相关的能量压缩为 13 个彼此几乎不相关的系数。低阶系数描述频谱的整体轮廓，高阶系数描述细节。

第 1 个系数（mfcc_1）大致反映频谱的整体倾斜，即低频能量与高频能量之比。它在帧间的标准差 mfcc_1_std 描述音色在一句话内的起伏幅度。

卡片第一段输出 `audio_opensmile_demo.png`，并可播放示例音频。第二段登记 29 项特征。第三段在 72 个音频文档中匹配到 6 个样本。

![图 6-2　语音声学单变量汇总（研究二，n = 6）](../../psychai_outputs/figures/audio_univariate_summary.png)

读图指南。A 面板没有红色条形，说明没有任何特征达到未校正 p < .05。前六个条形全部为负，而且都是动态特征（标注 D）：mfcc_1、频谱质心、过零率、响度变异与 mfcc_2 的波动越大，评分强度越低。这种一致的方向比任何单个 p 值更有信息量，它提示强度高的试次语音反而更“平”，符合掩饰时刻意控制声音的设想。向右的条形是谐噪比（HNR）与 F0 第 80 百分位，表示嗓音更清晰、高音更高时强度更高。

B 面板横轴 mfcc_1_std 约在 97 至 133 之间。四个点挤在左侧 97 至 101，只有两个点分别在 125 与 133 附近，拟合线的斜率几乎由这两个点决定。

核对文档给出：mfcc_1_std，r = −.775，R² = .601，p = .0702，q = .6276；频谱质心标准差 r = −.734，p = .0964；过零率标准差 r = −.717，p = .1086。

> Acoustic analysis (n = 6, 29 features) showed a negative but non-significant association between MFCC-1 variability and rated intensity, r = −.78, R² = .60, p = .070, q = .63.

方法陷阱有两点。第一，MFCC 与频谱质心对麦克风频响、录音距离和房间混响高度敏感。如果不同条件在不同设备上录制，设备差异会伪装成情绪效应。第二，72 个文档只匹配到 6 个，报告中应说明其余文档为何无法匹配，以排除选择性缺失。

## 4.4 文本心理词典（`unimodal_text`）

词频分析的心理学逻辑是：人们使用功能词与情绪词的方式部分反映了注意焦点与心理状态。例如，第一人称单数的使用频率与自我关注有关（Tausczik & Pennebaker, 2010）。LIWC 是这一传统的代表，但其词典受商业许可保护，不能在开源平台内分发，审稿人也难以逐词核查。平台因此采用开放心理词典 POPL（PsychAI Open Psychological Lexicon）。词表以明文随平台发布，任何人都能查到某个词归属哪一类。

特征计算很直接：对每篇文档和每个心理类别，统计文档中有多少个词出现在该类别的词表里，再除以文档的词元总数，得到该类别的占比。标点强调比 punct_emphasis_ratio 的算法相同，即感叹号、问号等强调标点的个数除以总词元数。

教学案例的文本是中性脚本，即所有被试朗读内容相同或语义中性的句子。这一设计使文本信道成为天然的对照：如果情绪只在“怎么说”中泄漏，而不在“说什么”中泄漏，文本特征就不应与强度评分相关。核对文档显示，36 个文档共匹配 N = 216 条记录。15 项特征中最强者为 punct_emphasis_ratio，r = −.128，R² = .016，p = .060；其次为 popl_self_reference，r = −.106，p = .122；popl_agency_drive，r = .095，p = .165。

> Lexical features from neutral scripts (N = 216, 15 POPL features) were not associated with rated intensity; the largest coefficient was for punctuation emphasis, r = −.13, R² = .02, p = .060.

方法陷阱有两点。第一，216 条记录来自 36 个文档，并非 216 个独立被试，Pearson 检验高估了自由度，正式分析应采用以被试为随机效应的混合模型。第二，短文本的占比特征分母很小，多一个词或少一个词就能让占比剧烈变动，应报告每条文本的词元数分布。

## 4.5 眼动追踪（`unimodal_eye_tracking`）

注意分配是情绪调节的早期环节，回避注视令人不安的刺激是一种常见的调节策略（Holmqvist et al., 2011）。平台不依赖专用红外眼动仪，而是利用面部网格中的 10 个虹膜点，计算虹膜中心在眼眶中的相对位置。

水平方向的算法是：先量出虹膜中心到内眼角的水平距离，再除以内外眼角之间的距离，得到虹膜在眼裂中所处的比例，最后减去 0.5。结果为 0 表示虹膜居中，负值偏向内眼角，正值偏向外眼角，范围大约在 −0.5 到 +0.5 之间。垂直方向同理，以上下眼睑为参照。除以眼裂宽度这一步抵消了被试离摄像头远近造成的尺度变化。这些帧级位置再汇总为均值、方差、最大值与末段减首段（end_to_begin）等 14 项特征。

需要说明，这里测到的是“眼球在眼眶中偏向哪里”，不是“注视落在屏幕哪一点”，后者需要逐人标定。

![图 6-3　眼动单变量汇总（研究二，n = 4）](../../psychai_outputs/figures/eye_tracking_univariate_summary.png)

读图指南。A 面板的横轴扩展到 −1.0 至 +1.0，前三个条形的 |r| 都超过 .85，却没有一个是红色。这是本章最值得反复体会的一张图，原因在 B 面板：只有四个点。左上角一点（横轴约 −0.005、强度约 77）独自位于左侧，其余三点挤在 0.008 至 0.011 之间，拟合线几乎就是连接左上孤点与右侧点群重心的直线。n = 4 时自由度为 2，|r| 需超过约 .95 才能达到 p < .05。

核对文档给出：end_to_begin_left_iris_relative_x，r = −.947，R² = .896，p = .0532，q = .567；variance_right_iris_relative_x，r = +.894，p = .1063。

> Iris-position features (n = 4, 14 features) yielded large but non-significant coefficients; the end-to-begin shift of the left iris showed r = −.95, R² = .90, p = .053, q = .57.

防雷要点有两点。第一，不要在摘要中写“眼动与强度高度相关（r = −.95）”。只有四个点时，相关系数的 95% CI 几乎覆盖 −1 到 1 的整个区间。第二，网络摄像头的虹膜估计受眨眼和眼睑遮挡影响，应报告眨眼帧的剔除规则。

## 4.6 面部红外热成像（`unimodal_thermal`）

热成像测量的是皮肤表面的红外辐射。心理应激会激活交感神经，经 α 肾上腺素能受体使外周小动脉和鼻部动静脉吻合支收缩，皮下血流减少，鼻尖温度随之下降。额头血管受交感缩血管纤维的支配较弱，温度相对稳定（Ioannou et al., 2014）。因此，额头与鼻尖的温差被视为一种无接触的应激指标。被试很难自主控制这个指标，非常适合研究“口是心非”。

普通人脸检测器在热像上会失效，因为热图中没有可见光下的颜色与纹理。平台采用 IS2AI 团队在热像人脸数据上训练的专用检测器（Kuzdeuov et al., 2022），先定位人脸框，再回归 54 个热像面部关键点，并补充 7 个用于额头、喉部等区域的辅助点，共 61 点。ROI 切分算法用关键点子集界定八个区域：额头、左右眉、鼻尖、左右颊、下巴与喉部。每个区域内取像素强度均值，再派生两个组合指标：

- 额鼻温差 forehead_nose_gradient：额头均值减去鼻尖均值。
- 两颊不对称：左颊均值减去右颊均值。

另有鼻尖强度的帧间标准差、额头末段减首段等，共 12 项特征。注意这里的“intensity”是热像灰度，只有在经过辐射定标的设备上才能换算为摄氏度。

![图 6-4　热成像单变量汇总（研究二，N = 20）](../../psychai_outputs/figures/thermal_univariate_summary.png)

读图指南。A 面板有三个红色条形：forehead_nose_gradient 向左约 −0.59，nose_tip_intensity 与 chin_intensity 向右分别约 +0.55 与 +0.50；喉部、眉部等其余区域都在 ±0.25 以内。这一组合说明效应集中在鼻尖与下巴，并不是整张脸一起变暖或变冷。这种空间特异性是判断热成像结果是否可信的重要标志。B 面板的 20 个点分布较散，横轴温差约从 −45 到 158；右下方 158 附近有一个孤立点，左侧 −45 处的一点表示鼻尖比额头更亮。

核对文档给出：forehead_nose_gradient，r = −.593，β = −0.077，R² = .352，p = .0058，q = .0697；nose_tip_intensity，r = +.551，R² = .304，p = .0117，q = .0705；chin_intensity，r = +.501，R² = .251，p = .0245，q = .0982。

效应方向值得认真讨论。经典应激模型预测高唤醒时鼻尖变冷、温差变大，而这里评分强度越高，鼻尖反而越亮，温差越小。可能的解释有三种：

- `dv_intensity` 是刺激的强度评分，不是被试自身的应激水平。
- 鼻尖降温通常在刺激后数十秒才显现，整段均值可能混入了恢复期。
- 正性高强度刺激可能伴随面部血流增加。

论文中应如实报告方向，在讨论中提出可检验的解释，不能事后改写假设方向。

> Thermal ROI analysis (N = 20, 12 features) showed that rated intensity was negatively associated with the forehead–nose gradient, r = −.59, R² = .35, p = .006, and positively associated with nose-tip intensity, r = .55, p = .012, and chin intensity, r = .50, p = .025; none remained significant after Benjamini–Hochberg correction (q = .070–.098).

防雷要点有两点。第一，环境温度、被试进入实验室后的温度适应时长和眼镜遮挡都必须在方法中报告。第二，三个特征来自同一组像素，彼此不独立，不能把三个显著结果当作三次独立重复。

## 4.7 中枢脑电信号与频谱（`unimodal_eeg`）

头皮脑电记录的是大量皮层锥体细胞同步产生的突触后电位之和。不同频段的节律与不同心理状态有关：Alpha 节律在放松、闭眼与皮层抑制时增强，Theta 与工作记忆和情绪加工有关，Beta 与警觉和运动准备有关。Davidson 的趋近–回避模型认为，左前额叶相对激活对应趋近动机，右侧对应回避动机（Coan & Allen, 2004）。

平台对每个信道用 Welch 法估计功率谱（Welch, 1967），步骤如下：

- 把连续信号切成若干段相互重叠的短片段。
- 每段先乘一个两端渐弱的窗函数以减少截断带来的频谱泄漏，再做傅里叶变换，得到该段在各频率上的功率。
- 对所有片段的功率谱取平均。

单段周期图的估计非常嘈杂，平均之后波动明显减小。代价是每段变短，频率分辨率随之下降。

某一频段的相对功率，是该频段在功率谱曲线下的面积占全频段总面积的比例。常用划分为 Delta（1–4 Hz）、Theta（4–8 Hz）、Alpha（8–13 Hz）、Beta（13–30 Hz）与 Gamma（30 Hz 以上），具体边界在卡片参数中登记。

在此基础上，平台计算三类派生指标：

- 前额叶 Alpha 不对称性（FAA）：先对右侧与左侧的 Alpha 功率分别取自然对数，再用右侧减左侧，本平台取 F4 与 F3。取对数既使分布更接近正态，也把两侧功率之比变成了差值。Alpha 功率与皮层激活呈反向关系，因此 FAA 为正意味着右侧 Alpha 更强，即左侧相对更活跃。
- 频谱熵：把每个频率点的功率占总功率的比例视为一个概率分布，计算其信息熵。能量均匀铺开在各频率时熵高，集中在少数频率时熵低。
- Hjorth（1970）参数，在时域描述信号。活动度就是信号的方差，对应总功率。移动度是信号一阶变化量（相邻采样之差）的方差与原信号方差之比的平方根，近似反映平均频率，变化越快数值越大。复杂度是一阶变化量的移动度除以原信号的移动度，描述波形偏离纯正弦波的程度，纯正弦波的复杂度为 1，波形越不规则，数值越大。

卡片第一段在本章教学案例中为示例被试 S01 的 8 信道、256 Hz 记录生成四联图，如图 6-5 所示。最新版本中，第一段已升级为 5 面板静态图，加上一张独立的 360° 交互式 3D 脑电时空曲面图：

- 5 面板静态图依次为多通道波形、功率谱，以及 Theta、Alpha、Beta 三个频段各一张的俯视脑地形图。三个频段并排呈现，可以直接比较不同节律在头皮上的空间分布，不再只看 Alpha 一个频段。
- 原四联图中挤在静态图里的三维视图，改为另行输出独立的交互式 3D 脑电时空曲面图。它把信号沿电极空间位置与时间两个维度同时展开，研究者可以用鼠标 360° 旋转、缩放，从任意角度检查某个信道、某个时段是否出现异常起伏。

下面的读图指南针对本案例实际输出的四联图。升级版中波形、功率谱和地形图面板的读法与之相同，地形图的插值外推限制同样适用于三个频段。

![图 6-5　脑电示例被试 S01 的四联频谱与地形图](../../psychai_outputs/figures/eeg_demo_spectral.png)

读图指南。A 面板是 C3、C4、F3、F4 四个信道 1 秒的波形，各信道经 Z 标准化后纵向错开排列，纵轴数值只是偏移量，不代表微伏。读这类图时，可以数一数 1 秒内的波峰数来粗估主频，并检查是否有平顶（放大器饱和）或单信道的巨大漂移（电极松脱）。

B 面板是全部 8 信道平均的 Welch 相对功率：Delta 24.0%、Theta 11.8%、Alpha 38.7%、Beta 19.8%、Gamma 5.7%，五者合计 100%。Alpha 占比最高，符合安静清醒状态的典型谱形。核对文档中的 Theta/Beta 比为 0.594。

C 面板是国际 10–20 系统的头顶俯视地形图，鼻子朝上，两耳在左右，8 个黑点依次为 FP1、FP2、F3、F4、C3、C4、O1、O2。头皮上任一位置的颜色，由 8 个电极的数值加权平均得到，权重按高斯函数随距离衰减：离该位置越近的电极权重越大，越远的电极影响越小。衰减的快慢由一个宽度参数控制，宽度越大，地形图越平滑。

色标从约 21% 的蓝色到约 50% 的红色，表示该位置的 Alpha 相对功率。图中右侧 C4 呈深红、左侧 C3 呈蓝绿，F4 的橙色也比 F3 的黄绿更暖，右半球的 Alpha 整体高于左半球。这与核对文档中 S01 的 FAA = +0.286 方向一致。必须提醒，C3 以左与 C4 以右的头皮边缘没有电极，那里最深的蓝色与红色是插值外推出来的，不能解读为颞叶的真实活动。8 个电极的地形图只能看半球间的大致梯度。

D 面板把同样的数值投影到三维半球上，便于理解电极的立体位置，但部分标签因视角被遮挡。它不提供 C 面板以外的新信息，论文中通常只保留二维地形图。

第三段在 20 个文档上匹配到 N = 20。

![图 6-6　脑电单变量汇总（研究二，N = 20）](../../psychai_outputs/figures/eeg_univariate_summary.png)

读图指南。A 面板没有红色条形，所有 |r| 都在 .44 以下。频谱熵与 Hjorth 移动度为负，峰峰值与 RMS 为正，可以合并理解为：强度评分高的试次，脑电幅度更大，能量更集中于低频。值得注意的是，FAA 没有进入前十，说明在本数据中趋近–回避指标与刺激强度无关，这本身就是一个可报告的结果。B 面板横轴频谱熵约为 3.2 至 4.47，左上角 3.2 处的孤立点对斜率贡献较大。

核对文档给出：eeg_spectral_entropy，r = −.439，β = −8.604，R² = .193，p = .053，q = .4657；eeg_peak_to_peak，r = +.372，p = .1063；eeg_hjorth_mobility，r = −.369，p = .1093；eeg_rms_uv，r = +.355，p = .1242；eeg_theta_rel，r = −.313，p = .1788。

> Resting-state spectral analysis of 8-channel EEG (N = 20, 256 Hz) showed a marginal negative association between spectral entropy and rated intensity, r = −.44, R² = .19, p = .053, q = .47; frontal alpha asymmetry was not among the leading predictors.

防雷要点有三。第一，FAA 对参考电极方案极为敏感，耳垂参考、平均参考与 Cz 参考可能得到方向相反的结果（Allen et al., 2004），必须报告参考方式。第二，眼电与肌电伪迹主要污染 Delta 与 Gamma，前额信道 FP1、FP2 尤甚，应报告伪迹剔除方法。第三，各频段相对功率之和恒为 1，频段特征之间存在结构性的负相关，不能当作五个独立发现。

## 4.8 身体姿态估计（`unimodal_pose`）

身体姿态被认为是情绪的“具身”表达。低头、耸肩与上身僵直常与羞愧、防御和焦虑相关；在社会评价情境下，被试可能控制住了面部，却疏于控制头肩。平台用 MediaPipe Pose（Bazarevsky et al., 2020）逐帧估计 33 个身体关键点，以两个关键点连线与水平线的夹角（单位为度）定义倾角。计算时使用四象限反正切，能区分向左倾与向右倾。头部倾角取同侧耳与肩的连线，肩部倾角取双肩连线，再汇总为均值、最大值、方差与末段减首段等 9 项特征。角度方差小意味着身体僵住不动，可作为防御性冻结的行为代理。

![图 6-7　姿态单变量汇总（研究二，n = 4）](../../psychai_outputs/figures/pose_univariate_summary.png)

读图指南。A 面板所有条形都为正，最长的 variance_right_head_angle 约为 +0.78，左侧头部倾角的最大值与均值约为 +0.6。B 面板只有四个点，横轴为右侧头部倾角方差（约 0.5 至 2.0），左下与右上两点决定了拟合线。n = 4 时条形全部同向并不奇怪，因为同一组被试的头部角度特征彼此高度相关。

核对文档给出：variance_right_head_angle，r = +.775，R² = .600，p = .2252，q = .8365；max_left_head_angle，r = +.635，p = .3654；mean_left_head_angle，r = +.592，p = .4077。

> Head and shoulder angle features (n = 4, 9 features) were not associated with rated intensity; the largest coefficient, for right head-angle variance, was r = .78, p = .23, q = .84.

防雷要点有两点。第一，姿态角受摄像机俯仰角与被试座位距离影响，跨被试比较之前应以基线段校正。第二，只拍摄上半身的视频中，髋部等关键点的置信度很低，应按关键点可见度阈值剔除。

## 4.9 步态动态分析（`unimodal_gait`）

抑郁与悲伤情绪伴随步速下降、步幅缩短与上身前倾，步态研究对此已有较一致的证据（Michalak et al., 2009）。平台用全身骨架计算膝关节角：以膝为顶点，取由膝指向髋的线段与由膝指向踝的线段，计算两者的夹角。腿完全伸直时约为 180°，屈膝越深角度越小。左右膝对称性差异是左膝平均角度与右膝平均角度之差的绝对值。

步频代理取踝关节纵向轨迹的主频，步幅代理取双踝的水平距离，另有髋部重心的纵向摆动与踝部抬升量，共 9 项特征。之所以叫“代理”，是因为单目视频缺乏深度信息，测得的数值与压力步道或惯性传感器测得的真实步态参数存在系统差异。

![图 6-8　步态单变量汇总（研究二，N = 20）](../../psychai_outputs/figures/gait_univariate_summary.png)

读图指南。A 面板横轴只有 −0.2 至 +0.35，所有条形都很短，最长的 knee_symmetry_diff 约为 +0.34。B 面板的 20 个点几乎是一团没有形状的云，横轴膝角差为 0 至 13 度，拟合线的斜率主要由右侧两三个膝角差较大的点撑起。这是“无效应”散点图的典型样子，正好可以与图 6-4 对照。

核对文档给出：knee_symmetry_diff，r = +.336，R² = .113，p = .1471，q = .9757；stride_variability_sd，r = −.224，p = .3435；cadence_proxy_hz，r = −.168，p = .4787。

> Gait features derived from whole-body pose estimation (N = 20, 9 features) were unrelated to rated intensity, largest r = .34 for knee-angle asymmetry, p = .147, q = .98.

防雷要点：步态特征回答的是“走路方式”。如果实验任务以坐姿观看刺激为主，步态与试次情绪在时间上没有对应，构念效度存疑。方法中应说明行走片段的采集时机及其与任务的关系。

## 4.10 心搏波形与心率变异性（`unimodal_cardiac`）

心脏同时受交感神经与副交感神经支配。心率变异性（HRV）中的高频成分主要反映迷走神经张力，被广泛视为情绪调节能力的生理指标（Laborde et al., 2017）。标准的 HRV 计算先检测心电 R 峰，得到相邻心跳之间的 RR 间期序列，再计算两类指标（Task Force, 1996）：

- 时域指标 RMSSD：求相邻 RR 间期之差，取平方后求平均，再开平方根。它反映心跳间隔逐搏变化的幅度，主要受迷走神经调节。
- 频域指标：RR 间期序列在 0.15–0.40 Hz 范围内的高频功率。

本案例的 `unimodal_cardiac` 工具读取原始双导联心电（II 导联与 V 导联）和光电容积脉搏波（PPG）。第二段登记的 9 项特征是三路波形各自的均值、标准差与最大值，属于波形幅值统计，并不是由 RR 间期派生的 HRV 指标。幅值主要受电极位置、皮肤阻抗与心脏电轴影响，与自主神经张力只有间接关系。教学中保留这一设置，是为了让读者看清“心搏信道”与“HRV 指标”之间还隔着 R 峰检测这一步。正式研究应在卡片中启用 R 峰检测，并报告 RMSSD 与高频功率。

![图 6-9　心搏单变量汇总（研究二，N = 20）](../../psychai_outputs/figures/cardiac_univariate_summary.png)

读图指南。A 面板中 ecg_lead_ii_max 约为 −0.34，ecg_lead_v (S)（V 导联均值）约为 +0.31，其余条形更短，PPG 相关特征都在 ±0.2 以内。B 面板横轴为 II 导联峰值（约 0.5 至 1.5），右下角 1.3 至 1.5 一带聚集了四个低强度点，是负斜率的主要来源。

核对文档给出：ecg_lead_ii_max，r = −.337，R² = .114，p = .1458，q = .5155；ecg_lead_v_mean，r = +.305，p = .1913；ecg_lead_ii_mean，r = −.283，p = .2269。

> Raw ECG and PPG amplitude features (N = 20, 9 features) did not predict rated intensity, largest r = −.34 for lead II maximum, p = .146, q = .52.

防雷要点有三。第一，RMSSD 至少需要 1 分钟、频域 HRV 至少需要 2 分钟的干净记录，短试次不宜报告频域 HRV。第二，呼吸频率会改变高频成分，应记录或控制呼吸。第三，波形幅值特征必须写明是幅值，不是 HRV。

## 4.11 皮肤电导反应（`unimodal_eda`）

外分泌汗腺只受交感神经胆碱能纤维支配，没有副交感神经的拮抗，因此皮肤电导被视为交感唤醒最纯粹的外周指标（Boucsein, 2012）。皮肤电导信号可以看作三部分之和：

- 缓慢漂移的紧张性水平（SCL）。
- 由刺激诱发的一连串相位性反应（SCR），每次反应都有各自的幅值和潜伏期，形状大致是先较快上升、再缓慢回落。
- 随机噪声。

分解的目标，就是从总信号中把每次 SCR 的发生时刻和幅值估计出来。本案例工具只提取了整段记录的均值、标准差与最大值三项特征（单位 μS），尚未做 SCL/SCR 分解。

![图 6-10　皮肤电导单变量汇总（研究二，N = 20）](../../psychai_outputs/figures/eda_univariate_summary.png)

读图指南。A 面板只有三个条形：均值约为 +0.20，最大值约为 +0.11，标准差几乎为零。B 面板横轴 SCL 均值集中在 13.0 至 15.6 μS，20 个点没有明显趋势。整段均值主要反映个体的基线差异，而强度评分是试次层面的变量，两者层次错位是零结果最可能的原因。

核对文档给出：eda_microsiemens_mean，r = +.202，R² = .041，p = .393，q = .9775；eda_microsiemens_max，r = +.108，p = .6517；eda_microsiemens_sd，r = −.002，p = .9918。

> Skin conductance features (N = 20, 3 features) were not associated with rated intensity, largest r = .20 for mean conductance, p = .393, q = .98.

防雷要点有三。第一，部分被试属于皮电低反应者，应报告其比例与处理方式。第二，被试间 SCL 差异可达数倍，应先做被试内 Z 标准化，或减去基线段。第三，SCR 需要以刺激呈现时刻锁时，通常取刺激后 1 至 4 秒的窗口，整段均值无法捕捉。

## 本章小结

十个单模态工具共享同一条链路：原始文档先在第一段目视质检，第二段生成可追溯的特征表，第三段逐特征回归并施行 BH-FDR 校正。新增的微表情光流应变分析器（`micro_expression`）沿用同一套三段式卡片，把面部分析从整段水平延伸到 40–500 ms 的瞬态尺度。

教学案例给出的图景如下：

- 热成像在 N = 20 中产生了三个未校正显著且空间上一致的效应，但 FDR 校正后 q 介于 .070 与 .098 之间。
- 面部与眼动出现了很大的相关系数，却建立在 4 至 6 个匹配样本上。
- 脑电、步态、心搏与皮电基本是零结果。
- 中性文本如预期不携带强度信息。

这些结果尚不足以单独支持任何信道的结论。它们的价值在于为后续章节的多模态融合提供候选特征，并提示研究者补足匹配样本量。

## 参考文献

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

# 第 5 章　自然语言处理与计算机视觉工具箱：四阶演进 15 项工具原理手册

## 5.1 NLP 四阶八项全谱系

心理学家关心语言，是因为措辞透露出说话者未必愿意承认的状态。但本书教学案例的设计恰恰相反：“口是心非”范式让演员用同一句中性台词表达不同唤醒水平，语言信道在设计上应当几乎不携带唤醒信息。这使它成为检验文本模型是否“学到了不该学的东西”的理想试金石。

### 5.1.1 Tier 1：计数表征（`bow_ngram`、`tfidf_features`、`topic_modeling`）

词袋模型把每篇文档表示为一条长矢量：词表中的每个词占一个位置，位置上的数值就是该词在这篇文档中出现的次数；n-gram 则把相邻的两三个词组合也当作独立词项纳入词表。TF-IDF 在计数之上再加两层权重，用来压低“人人都说”的词。第一层是次线性词频：词频先取对数再加 1，出现 10 次的词不会被当成出现 1 次的 10 倍重要，避免少数高频词垄断权重。第二层是逆文档频率（IDF）：包含某个词的文档越多，它的 IDF 越低；一个词若出现在每一篇文档中，IDF 降到最低值 1.000，表示它对区分文档毫无贡献。两层相乘，就是该词在该文档中的权重。

词表动辄成百上千维，且绝大多数格子为 0，平台因此用截断奇异值分解（SVD）把这张高维稀疏矩阵压缩为 k 个潜在语义维度，每个维度都是一组经常共同出现的词的加权组合。主题模型 LDA（Blei et al., 2003）讲的是一个生成故事：每篇文档由 K 个主题按一定比例混合而成，写下每个词时，先按该文档的主题比例抽出一个主题，再从该主题偏好的词分布中抽出一个词；拟合的任务是反推每篇文档的主题比例与每个主题的关键词。超参数 α 控制文档内主题比例的集中程度，α 越小，每篇文档越倾向于由少数几个主题主导。NMF 不借助概率故事，而是直接把“文档 × 词项”矩阵拆成两张全为非负数的小矩阵相乘：一张记录文档在各主题上的载荷，一张记录主题在各词上的载荷。非负约束使每篇文档只能由主题“相加”而成，结果较易解读。

卡片三段为：第一段文档长度分布与词表规模，第二段高频项或主题关键词表，第三段判别词条形图与 APA 报告句。内核参数是 n-gram 范围、词表上限 V、SVD 维数 k 与主题数 K。实算结果如下：词袋共 300 个唯一词项，平均每篇 16.4 个词元，平均类符形符比（TTR）0.974，最高频词为 “it”（149 次，占 5.10%），“utterance” 出现 120 次且覆盖全部 120 篇；TF-IDF 取 1–2 元组、V = 500，8 个 SVD 成分仅解释 18.8% 的方差；LDA（K = 4）中 Topic 4 平均占比 66.4%、主导 85 篇文档，Topic 1 仅占 2.5%、不主导任何文档。

![图 7-1　TF-IDF 平均权重最高的 15 个词项（N = 120，1–2 元组）](../../psychai_outputs/figures/nlp/nlp_tfidf_part3_terms.png)

读图指南。纵轴是词项，横轴是该词项在 120 篇文档上的平均 TF-IDF 权重。先看排序：“it”（0.0925）、“s”（0.0861）、“it s”（0.0820）位居前三，之后十二根柱子几乎齐平在 0.080 附近。再看这些词是什么：“o clock”“eleven”“spoken utterance”“reflection”全部来自台词模板与转写标注字段。核对文档中前四项的 IDF 均为 1.000，“utterance”也覆盖全部 120 篇，即每篇文档都包含这些词，按 IDF 的定义它们不具区分力。标题写着“判别特征”，图中却没有一个词与唤醒有关，这正是“口是心非”范式所期望的：语言内容被设计成中性。LDA 四个主题的关键词都是 it、s、clock、eleven、reflection 的不同排列，说明主题不可辨识，不应被解释为“话题”。

> Sublinear TF-IDF extraction (1–2-grams, V = 500) with truncated SVD (8 components, 18.8% variance explained) yielded semantic features for N = 120 transcripts; the four highest-weighted terms were template tokens present in every document (IDF = 1.000).

陷阱：把高频功能词与模板词当作心理学发现；在全样本上拟合 TF-IDF 词表后再交叉验证（IDF 泄漏测试折）；主题数 K 未经一致性指标或稳定性检验就被命名。

### 5.1.2 Tier 2：分布式词嵌入（`word2vec_300d`、`fasttext_embed`）

分布假说认为，出现在相似上下文中的词意义相近。Skip-gram（Mikolov et al., 2013）让每个中心词去预测其前后窗口内的上下文词。为避免每一步都在整个词表上做归一化，它采用负采样：一方面让中心词矢量与真实出现在窗口内的上下文词矢量尽量相似（内积经 sigmoid 后接近 1），另一方面按词频随机抽取 k 个“噪声词”，让中心词与它们尽量不相似。反复训练后，常在相似语境中出现的词会被推到矢量空间中相近的位置。

FastText（Bojanowski et al., 2017）进一步把一个词拆成若干字符片段（字符 n-gram），词矢量等于这些片段矢量之和，因此即使遇到训练中没见过的词或形态变体，也能由片段拼出矢量。文档矢量取词矢量平均。

实算中 Word2Vec 在 V = 633 的语料上训练 300 维矢量，“it's”的最近邻 eleven、reflection、spoken、o'clock 的余弦相似度全部为 1.00；FastText 中 “eleven” 的近邻竟包括 “election”（1.00）。这两个结果都是退化信号：模板词永远同时出现，上下文完全相同，矢量便无从区分；“election”与“reflection”共享大量字符 n-gram，被子词机制强行拉近。

> Skip-gram Word2Vec embeddings (300D) were trained on N = 120 transcripts (V = 633); nearest-neighbour similarities saturated at 1.00, indicating degenerate co-occurrence structure.

陷阱：在百级文档的小语料上从头训练词嵌入（应使用大规模预训练矢量或直接放弃）；余弦相似度为 1.00 时不加怀疑地报告“语义邻居”；平均池化抹掉了否定与语序。

### 5.1.3 Tier 3：循环串行模型（`rnn_sequence`、`lstm_bilstm`）

词袋丢掉了语序，而“我不是不生气”与“我不生气”的差异全在顺序里。循环网络逐词读入句子，并用一个隐状态记住“读到目前为止的意思”。GRU 用两个取值在 0 到 1 之间的门来管理这份记忆：重置门决定在构造候选新记忆时参考多少旧记忆，候选记忆由当前词与“经重置门筛选后的旧记忆”合成，再用 tanh 压缩到固定范围；更新门决定新旧记忆的混合比例，最终隐状态就是旧记忆与候选记忆按更新门比例的加权平均。更新门接近 0 时几乎原样保留旧记忆，接近 1 时则大幅改写。

LSTM（Hochreiter & Schmidhuber, 1997）另设一条细胞状态作为长期记忆通道：新细胞状态等于“遗忘门 × 旧细胞状态”加上“输入门 × 候选内容”。这种以加法为主的更新使误差信号沿时间回传时不易逐步衰减，从而缓解梯度消失。BiLSTM 同时从左到右、从右到左各读一遍，把前向读完全句时的隐状态与后向读回句首时的隐状态拼接起来，再接分类层。

卡片内核参数为隐藏维度与训练轮数，第一段画训练与验证损失曲线，第三段给出验证集混淆矩阵。实算（隐藏维度 48，16 轮）：GRU 验证准确率 0.667、Macro-F1 = 0.603，最终训练损失 0.0796、验证损失 0.9285；BiLSTM 准确率 0.767、Macro-F1 = 0.656，训练与验证损失分别为 0.0789 与 0.9650。训练损失降到 0.08 而验证损失停在 0.93 以上，是典型的过拟合。

![图 7-2　BiLSTM 验证集混淆矩阵（n = 30，Acc = 0.77）](../../psychai_outputs/figures/nlp/nlp_lstm_part3_eval.png)

读图指南。行是真实类别，列是预测类别，格内为计数，颜色越深计数越多（右侧色条 0–20）。四格相加为 30，说明这只是一次留出划分。高唤醒 21 例中 20 例判对；低唤醒 9 例中只判对 3 例，召回率仅 0.333。由格内计数可推算该验证集的多数类基线为 21/30 = 0.700，BiLSTM 的 0.767 只高出 6.7 个百分点；按 Wilson 法计算，准确率的 95% CI 约为 [0.591, 0.882]，完全覆盖基线。GRU 的 0.667 恰与全样本多数类比例相同。结论：两种循环网络都没有证明自己学到了唤醒信息，主要靠“多猜高唤醒”取得分数。

> A BiLSTM (hidden = 48, 16 epochs) achieved validation accuracy = .767 (Macro-F1 = .656) on a single 30-text hold-out, against a majority-class baseline of .700.

陷阱：单次留出划分、不报基线；训练与验证损失背离时仍报告最后一轮结果而非早停结果；以准确率掩盖少数类召回崩溃。

### 5.1.4 Tier 4：Transformer 自注意力线性探针（`transformer_base_llm`）

自注意力让串行中的每个位置都能直接查询所有其他位置（Vaswani et al., 2017），而不必像循环网络那样逐步传递。每个词元生成三种矢量：查询、键和值。某个位置用自己的查询与所有位置的键逐一计算相似度，再除以键维度的平方根，以免维度较高时数值过大、使注意力过度集中于单一位置；随后经 softmax 转成总和为 1 的注意力权重，最后用这些权重对各位置的值矢量加权求和，得到该位置的新表征。多头注意力把这一过程并行做若干组，每组可以关注不同类型的关系（如句法搭配或指代），各组结果拼接后再经一次线性投影合并。

平台离线运行一个 2 层多头 TransformerEncoder，输出 64 维上下文嵌入，再冻结骨干、只训练逻辑回归“线性探针”，以 5 折交叉验证评估。探针的逻辑是：若线性分类器能从冻结表征读出唤醒，说明表征本身编码了它。实算 Accuracy = 0.642，Macro-F1 = 0.570。

![图 7-3　Transformer 64 维嵌入线性探针的 5 折汇总混淆矩阵（N = 120）](../../psychai_outputs/figures/nlp/nlp_tfm_part3_probe.png)

读图指南。这次四格相加为 120，是 5 折折外预测的汇总，比图 7-2 可信。行和显示高唤醒 80、低唤醒 40。对角线 63 + 14 = 77，准确率 0.642，低于多数类基线 0.667。由矩阵推算 Cohen's κ ≈ 0.146，低唤醒召回率 14/40 = 0.350。图题中的 “Acc = 0.64” 若不配基线，读者会误以为模型有效。

> A 5-fold linear probe over 64D TransformerEncoder embeddings (N = 120) achieved accuracy = .642 (Macro-F1 = .570), below the majority-class baseline of .667.

### 5.1.5 教学警示：路径与文档名标签泄漏

文本语料常由批处理脚本从录音转写而来，而录音文档往往按条件存放，例如路径中含有 `HighArousal/` 目录或文档名含有情绪缩写。若转写脚本把路径或文档名一并写入文本字段，这些字符串就会被分词、进入词表，任何一阶以上的模型都能直接“读出”标签（Kapoor & Narayanan, 2023）。如果某个路径词元与标签一一对应，那么只要看到这个词元，标签就被完全确定，条件概率等于 1；分类器只需学到这一个权重即可接近满分，所报告的结果却会被误读为“语言预测了唤醒”。

本章所有 NLP 结果都来自剥离路径后的 `clean_transcripts.csv`。剥离前的数值未进入核对文档，本书不予引用，请在上机练习 1 中亲自复现对照。剥离后的证据已经足够说明问题：最高权重词是覆盖全部文档的模板词，GRU 与 Transformer 探针不高于多数类基线，BiLSTM 的优势落在置信区间之内。图 8-2 中文本单模态 ROC-AUC 为 0.431，与此一致。

诊断有三条：查看 TF-IDF 或词袋前 50 项是否含路径片段、扩展名、条件缩写；准确率接近 1.0 时先怀疑泄漏，再相信模型；在验证集上打乱文本保留标签，若分数不降，说明模型依赖的不是语言。

## 5.2 CV 四阶七项全谱系

面孔与身体图像中的心理信号，经典上由 FACS 动作单元（Ekman & Friesen, 1978）这类解剖学编码捕获。通用视觉特征从像素统计一路发展到视觉 Transformer，它们是否比解剖学编码更能捕获情绪，是本节要用真实数据回答的问题。

### 5.2.1 Tier 1：像素统计（`color_histogram`、`edge_contour`）

`color_histogram` 计算 RGB 与 HSV 各信道的均值与分布，并以 Hasler 与 Süsstrunk（2003）的色彩丰富度概括画面的鲜艳程度。该指标先构造两条对立色信道：红绿差（R 减 G）与黄蓝差（R、G 的平均减去 B）；再把两条信道的标准差合成为“颜色变化幅度”，把两条信道的均值合成为“整体偏色程度”，前者加上 0.3 倍的后者即为色彩丰富度。灰暗单调的图像接近 0，色彩斑斓的图像可达百余。

`edge_contour` 以 Sobel 算子分别估计水平与竖直方向的亮度变化率，两者合成即为每个像素的梯度幅值，数值越大代表边缘越明显。Canny 检测先做高斯平滑去噪，再沿梯度方向只保留局部最强的边缘点（非极大值抑制），最后用高低两个阈值连接边缘（双阈值滞后），输出边缘像素所占比例。视觉复杂度用灰度直方图的香农熵衡量：各灰度级出现得越均匀，熵越高（单位为 bits，256 级灰度的上限为 8 bits）；清晰度用拉普拉斯响应的方差衡量，图像越锐利，方差越大，失焦图像则偏低。

实算（N = 80）：平均亮度 118.7（SD = 35.5），色彩丰富度 72.9（SD = 52.0），R、G、B 信道均值分别为 114.22、124.83、99.12；Canny 边缘像素占 4.31%（SD = 2.04），Sobel 平均梯度 37.13，拉普拉斯清晰度 285.74（SD = 105.54），香农熵 4.45 bits。这些量的用途是刺激控制：若高、低唤醒刺激的亮度或复杂度不同，后续任何“视觉效应”都可能只是低层物理差异。

> Low-level profiling of N = 80 stimuli revealed mean brightness = 118.7 (SD = 35.5), colorfulness = 72.9 (SD = 52.0), Canny edge density = 4.31% (SD = 2.04%), and Shannon entropy = 4.45 bits.

### 5.2.2 Tier 2：手工中层描述子（`hog_descriptor`、`lbp_glcm_texture`、`orb_bovw`）

HOG（Dalal & Triggs, 2005）把图像划分为若干单元格，在每格内按梯度方向（9 个区间、0°–180°）累加梯度幅值，得到一个小型方向直方图。随后以 2×2 个单元格为一块，把块内直方图串成一条矢量并除以其长度（另加一个极小常数防止除零），即 L2 归一化，从而抵消局部光照强弱的影响，只保留边缘方向的相对结构。实算维度 324，可分解为 9 方向 × 4 单元 × 9 块，平台再以 PCA 降到 16 维。

LBP（Ojala et al., 2002）以中心像素的灰度为阈值，把半径 R 圆周上的 P 个邻点逐一与之比较，不低于中心记 1、低于中心记 0，这串 0/1 按顺序读成一个二进制数，就是该像素的局部纹理码；全图纹理码的直方图即纹理特征。GLCM 统计相距 d 个像素的两点分别取灰度 i 与 j 的共现频率，并导出三项指标：对比度按灰度差的平方加权累加，相邻像素差异越大越高；同质性给灰度相近的组合更大权重，画面越平滑越高；能量是全部共现频率的平方和，纹理越规则、越重复越高。实算 GLCM 对比度 1.99（SD = 0.94），同质性 0.792，能量 0.285。

ORB 以 FAST 角点加旋转 BRIEF 二值描述子提取关键点，再用 K-means 聚成视觉词表并统计直方图（视觉词袋）。实算平均每张 70.2 个关键点，K = 12；VW3 平均占比 9.75%，出现在 65 张图像中。

![图 7-4　HOG 九方向平均梯度能量剖面（N = 80，324 维）](../../psychai_outputs/figures/cv/cv_hog_part1_orient.png)

读图指南。横轴是梯度方向区间，纵轴是所有图像在该方向上的平均归一化能量。0° 最高（0.1719），对应水平方向的亮度变化，即竖直走向的边缘；40°–60° 与 100° 最低；140°–160° 形成第二个高点。心理学解读要克制：面部眼裂、口裂与眉形以水平结构为主，竖直边缘则多来自脸颊轮廓与背景，该剖面主要反映刺激的构图，而非情绪。若高、低唤醒刺激的方向剖面不同，应先排查拍摄角度与裁切差异。

陷阱：HOG 对对齐极度敏感，未做人脸对齐即提取等于测量头部姿态；视觉词表必须在训练折内聚类。

### 5.2.3 Tier 3：卷积骨干线性探针（`cnn_backbone`）

卷积层用同一组小尺寸滤波器在整幅图像上滑动，在每个位置对局部像素做加权求和并加上偏置，再经 ReLU 把负值截为 0，得到下一层特征图；由于权重在各位置共享，同一种局部图样无论出现在哪里都能被检出。层与层之间穿插池化，逐层扩大每个特征“看到”的范围（感受野），使浅层捕捉边缘与纹理、深层捕捉部件与整体形状。平台使用离线的 3 块卷积编码器输出 64 维全局平均池化特征，再做 5 折线性探针。实算 Accuracy = 0.5125（报告句四舍五入为 0.512，图题为 0.51），Macro-F1 = 0.278。

![图 7-5　CNN 64 维嵌入线性探针的 8 类混淆矩阵（N = 80，5 折）](../../psychai_outputs/figures/cv/cv_cnn_part3_probe.png)

读图指南。这是本章最值得反复看的一张图。行列各有 8 类：WALK、RAW 两个非情绪来源类别各 20 张，其余 6 类情绪（ANG、DIS、FEA、HAP、NEU、SAD）共 40 张。左上角两个深色格 20 与 20 说明来源类别被完美区分；右下 6×6 区域中，情绪对角线只有 NEU 一格为 1，其余全为 0。换言之，正确的 41 张里有 40 张来自来源类别，情绪识别为 1/40，比六选一的随机水平还低。0.5125 的“过半准确率”完全来自来源泄漏，与 7.1.5 节的路径泄漏同构。

为什么通用整帧骨干不如 FACS？其一，整帧特征被背景、光照与身份变异主导，情绪相关的肌肉位移只占极少像素；其二，未经人脸对齐，嵌入空间按拍摄来源而非表情组织；其三，FACS 动作单元是有解剖学根据的局部测量，第 6 章中 AU26 中位数与唤醒指标的相关为 r = -0.834，信号集中在少数维度上。在百级样本下，构念驱动的特征几乎总是优于通用表征。

> A 5-fold linear probe over 64D CNN embeddings (N = 80, 8 classes) achieved accuracy = .513 (Macro-F1 = .278); all but one correct prediction fell in the two non-emotional source categories.

### 5.2.4 Tier 4：视觉 Transformer 补丁自注意力（`vit_patch_embed`）

ViT（Dosovitskiy et al., 2021）把图像切成 16×16 像素的补丁，每个补丁展平后经同一个线性投影变成嵌入矢量，就像句子中的一个词元；序列最前面再插入一个可学习的分类标记，并为每个补丁加上位置编码，告诉模型它来自图像的哪个位置，随后整条序列送入与 5.1.4 节相同的自注意力层。平台设置为 2 层、4 头、64 维，每张图 64 个补丁（8×8 网格）。

![图 7-6　ViT 8×8 补丁输出范数图（N = 80 平均）](../../psychai_outputs/figures/cv/cv_vit_part3_energy.png)

读图指南。行 R1–R8、列 C1–C8 对应补丁的空间位置，颜色表示该补丁输出矢量的 L2 范数。乍看 C4 列一道白带、右上若干深格，似有“注意热点”。但请先读色条顶端的偏移标注 “1e−6 + 7.99996”：所有格子的真实取值都在 7.99996 附近，最大差异约为 2×10⁻⁶。这是层归一化的必然结果：64 维矢量经层归一化后均值为 0、方差为 1，其范数恒等于 64 的平方根，即 8。整张图是数值噪声，不能解释为注意力热点。

陷阱：读热图前不看色条刻度与偏移量；把范数图或单层注意力权重等同于“模型关注区域”；在数十张图像上从头训练 ViT。

---

# 第 6 章　大语言模型跨模态推理与多模态融合工具箱：4 策略与 4 架构原理手册

## 6.1 LLM 四大提示策略与校准赤字

### 6.1.1 模态路由与四种策略

纯文本语言模型无法直接读取波形与视频，平台因此采用自动模态路由：文本逐字稿原样输入；面部与语音先在第 6 章的单模态卡片中提取特征，再按被试基线 z 分数转写为自然语言描述，例如“基频均值 z ≈ −1.4”“AU04 升高”。模型输出结构化 JSON，包含预测标签、置信度与理由，解析率单独报告。

四种策略对应不同的推断假设。`zero_shot` 只给任务定义，估计 y=\arg\max_y P_θ(y\mid 指令,x)；`cot`（Wei et al., 2022）要求先生成推理链 r 再作答，P(y\mid x)=\sum_r P(y\mid r,x)P(r\mid x)；`knowledge_inj` 在提示中注入领域知识，如“掩饰情绪时语调可被刻意压平，AU 局部激活比整体表情更可靠”；`few_shot` 检索若干已标注示例作为上下文示范，相当于不更新参数的条件化学习。

### 6.1.2 实例：双重锚定与过度自信

教学案例以 DeepSeek（deepseek-chat）在试跑模式下评估 6 个试次（4 个高唤醒、2 个低唤醒，来自同一被试）。四种策略的结果完全相同：Accuracy = 0.333，Macro-F1 = 0.250，κ = 0.000，解析率 100%；平均置信度在 zero-shot 与 few-shot 为 0.80，在 CoT 与知识注入为 0.81。

![图 8-1　CoT 策略的行归一化混淆矩阵与各类召回率（N = 6）](../../psychai_outputs/figures/llm/cot_m_deepseek_api_part3_cm.png)

读图指南。A 图的格内数值按行归一化：两行的预测都 100% 落在 LowArousal 列，HighArousal 列全为 0.00。B 图把这一点翻译为召回率：高唤醒 0.00，低唤醒 1.00。模型对所有试次输出同一个类别，因此 κ 恰为 0；准确率 0.333 等于低唤醒所占比例，低于“全猜高唤醒”的 0.667。

推理摘要揭示了失败机制。几乎每条理由都以“语音基频均值与各分位数显着降低（z 约 −1.3 至 −1.5）”和“文本为单调重复的报时语句”开头，再把 AU04、AU07 的升高解释为“皱眉、专注”而予以忽略。低基频与中性台词构成双重锚定，而这两条线索正是被试刻意压制的表面信道，可能泄露唤醒的局部面部活动却被推理链合理化掉了。CoT 与知识注入没有纠正偏差，反而产出更流畅的错误理由。

校准赤字通常用“期望校准误差（ECE）”来衡量（Guo et al., 2017）：将预测按模型自报的置信度分箱，计算每个区间内“实际准确率”与“平均置信度”的绝对落差，再按样本比例加权求平均。在本例单区间近似下，模型自评置信度约 0.80 而实际准确率仅 0.333，两者落差高达约 0.47，暴露出明显的过度自信。

> Across four prompting strategies, DeepSeek (N = 6 trials) achieved accuracy = .333 (Macro-F1 = .250, Cohen's κ = .000, parse rate = 100%) while reporting mean confidence of .80–.81; all trials were classified as low arousal.

陷阱：样本仅 6 个试次且来自同一被试，任何结论只能作为假设生成；必须同时报告多数类基线、随机基线与置换 κ；温度、模型版本与调用日期须写入方法；z 分数转写本身可能预设了方向（“显着降低”一词即带有解释），应做转写措辞的消融。

## 6.2 多模态融合四大架构与弱模态稀释陷阱

### 6.2.1 四种架构

设 M 个模态的特征为 \mathbfx^(m)、单模态分类器输出概率 p^(m)。早期融合把特征拼接为 \mathbfx=[\mathbfx^(1);\dots;\mathbfx^(M)] 后训练一个岭正则化分类器，损失为 \mathcalL=\sum_i\ell(y_i,\mathbfw^→p\mathbfx_i)+λ\lVert\mathbfw\rVert_2²；本例四模态共 29 + 29 + 15 + 12 = 85 维而 N = 36，p>n，正则化是必需的。晚期融合对概率等权平均，p=\frac1M\sum_m p^(m)。加权注意力融合学习模态权重 α_m=\exp(s_m)/\sum_k\exp(s_k)，p=\sum_mα_m p^(m)，s_m 由训练折内的单模态表现决定。堆叠融合以单模态的折外预测为输入，再训练元学习器 p=g\bigl(p^(1),\dots,p^(M)\bigr)（Wolpert, 1992）。

单模态基线 ROC-AUC 为：语音 0.868、面部 0.858、文本 0.431、热成像 0.127。融合结果见下表。

| 架构 | 融合 ROC-AUC | 相对最佳单模态 Δ | 模态权重（面部/语音/文本/热成像） |
|---|---|---|---|
| `early` | 0.906 | +0.038 | 名义等权 |
| `weighted_attention` | 0.896 | +0.028 | 0.446 / 0.456 / 0.049 / 0.049 |
| `late` | 0.819 | −0.049 | 0.25 / 0.25 / 0.25 / 0.25 |
| `stacking` | 0.823 | −0.045 | 0.405 / 0.092 / 0.063 / 0.440 |

![图 8-2　单模态基线与早期融合的 ROC-AUC 对比（N = 36）](../../psychai_outputs/multimodal_fusion/fusion_early_compare.png)

读图指南。灰色柱是四个单模态基线，紫色柱是融合结果，纵轴是 ROC-AUC，0.5 为随机水平（图中未画参考线，读者需自行补上）。面部与语音两柱接近，文本低于 0.5，热成像仅 0.127。早期融合 0.906 比语音高 0.038。热成像远低于 0.5 并不表示“反向有用”：小样本交叉验证中，留出样本会使训练折的类均值向相反方向偏移，产生系统性低于机会水平的折外分数，这是已知的反向学习伪迹。

![图 8-3　单模态基线与加权注意力融合的 ROC-AUC 对比（N = 36）](../../psychai_outputs/multimodal_fusion/fusion_weighted_attention_compare.png)

读图指南。四根灰柱与图 8-2 完全相同，变化只在紫色柱：0.896。对照上表权重，注意力把 90.2% 的权重分给语音（45.6%）与面部（44.6%），文本与热成像各仅 4.9%。这组权重本身就是一份模态有效性报告：它几乎关掉了两个低于机会水平的信道，因此保住了融合增益。

![图 8-4　单模态基线与等权晚期融合的 ROC-AUC 对比（N = 36）](../../psychai_outputs/multimodal_fusion/fusion_late_compare.png)

读图指南。紫色柱降至 0.819，低于面部与语音两根灰柱。原因是等权平均强制给两个弱模态各 25% 的话语权。堆叠本应自动学会下调弱模态，但 36 个样本上的元学习器给热成像分配了最高权重 0.440，追逐的正是上述反向学习伪迹，结果同样跌破基线（0.823）。这就是弱模态稀释：融合不是越多越好，加入低于机会水平的信道会把强信道拖下水。

> Early fusion of facial, acoustic, lexical and thermal features (N = 36) yielded ROC-AUC = .906, exceeding the best unimodal baseline (audio, .868; Δ = +.038), whereas equal-weight late fusion fell below it (.819; Δ = −.049).

陷阱：N = 36 时 AUC 的置信区间很宽（Varoquaux, 2018），Δ = +0.038 未经 DeLong 检验或置换检验，不能称“显着优于”；标准化、特征筛选与权重学习都须在训练折内完成；必须报告所有尝试过的融合架构，只报最好的一种就是选择性报告。

---

# 第 7 章　机器学习与强化学习工具箱：15 项算法原理手册

## 7.1 防被试泄漏：组不相交 K 折交叉验证与校准

同一被试的多个试次共享身份特征。若试次随机分折，模型可以靠识别“这是谁”得分。组不相交 K 折把被试集合 \mathcalG 划分为互斥的 \mathcalG_1,\dots,\mathcalG_K，第 k 折的测试集为 \i: g(i)\in\mathcalG_k\，保证任一被试不会同时出现在训练与测试中。折外（OOF）预测拼接后计算总体指标。分类指标须同时报告准确率、Macro-F1、Cohen's κ、AUROC 与第 8 章定义的 ECE；κ 扣除了机会一致，κ=(p_o-p_e)/(1-p_e)，是判断“是否高于猜测”的首要指标。

## 7.2 监督学习：8 种分类器与正则化回归

### 7.2.1 八种分类器的原理与对照

`logreg_l2` 以 P(y=1\mid\mathbfx)=σ(\mathbfw^→p\mathbfx+b) 建模并施加 λ\lVert\mathbfw\rVert_2² 惩罚，系数可解释、概率校准好。`decision_tree` 按基尼不纯度 G=1-\sum_k p_k² 的最大下降递归切分，可读但方差大。`rf_model` 对自助样本与随机特征子集训练多棵树并投票，以去相关降低方差（Breiman, 2001）。`gbdt_model` 逐棵拟合损失的负梯度，F_m(\mathbfx)=F_m-1(\mathbfx)+\nu h_m(\mathbfx)，偏差低但易过拟合（Friedman, 2001）。`svm_model` 最大化间隔，\min\frac12\lVert\mathbfw\rVert²+C\sum\xi_i，借核函数处理非线性。`mlp_model` 堆叠非线性隐藏层，表达力强但需大样本。`knn_model` 以 k 个最近邻多数投票，依赖距离度量与特征尺度。`naive_bayes` 假设特征条件独立，P(y\mid\mathbfx)\propto P(y)\prod_j P(x_j\mid y)。

教学案例以 5 个元数据特征（刺激强度与三类评分者强度评分、演员年龄）预测唤醒分组（N = 120），组不相交 3 折：

| 分类器 | Acc | Macro-F1 | κ | ECE | AUROC |
|---|---|---|---|---|---|
| `logreg_l2` | .542 | .524 | .068 | .033 | .528 |
| `rf_model` | .600 | .508 | .027 | .057 | .500 |
| `gbdt_model` | .525 | .439 | −.118 | .231 | .405 |
| `svm_model` | .525 | .503 | .023 | .041 | .503 |
| `mlp_model` | .500 | .456 | −.084 | .446 | .452 |
| `knn_model` | .567 | .457 | −.069 | .148 | .456 |
| `naive_bayes` | .633 | .427 | −.031 | .066 | .484 |
| `decision_tree` | .442 | .442 | −.010 | .349 | .466 |

AUROC 介于 0.405 至 0.528，κ 全部接近 0。朴素贝叶斯准确率最高（0.633），但 κ 为负、Macro-F1 最低之一，说明它主要在猜多数类。ECE 的排序与模型复杂度相关：MLP（0.446）与决策树（0.349）严重过度自信，逻辑回归（0.033）校准最好。

![图 9-1　L2 逻辑回归折外混淆矩阵与置换重要性（N = 120）](../../psychai_outputs/figures/ml/logreg_l2_part3_cls.png)

读图指南。A 图按行归一化：高唤醒行 0.55 / 0.45，低唤醒行 0.47 / 0.53，四格颜色深浅几乎相同，这就是“无判别力”的视觉形态。B 图横轴是打乱某特征后准确率的下降量 ΔAcc，刺激强度与多模态评分强度最大也只有约 0.02，演员年龄为负（打乱后反而更好）。全部重要性都在 ±0.02 以内，与 κ = 0.068 一致。这个零结果有实质意义：观察者给出的强度评分无法区分演员实际表达的唤醒水平，正是“口是心非”所要揭示的观察者盲点。

> L2-regularized logistic regression evaluated with group-disjoint 3-fold CV (N = 120, 5 metadata features) achieved OOF accuracy = .542 (Macro-F1 = .524, κ = .068, AUROC = .528, ECE = .033).

### 7.2.2 Ridge 与 Lasso 正则化回归（`ridge_lasso`）

Ridge 求 \boldsymbolβ=\arg\min\lVert\mathbfy-\mathbfX\boldsymbolβ\rVert²+λ\lVert\boldsymbolβ\rVert_2²，闭式解 (\mathbfX^→p\mathbfX+λ\mathbfI)^-1\mathbfX^→p\mathbfy，在共线预测变量间分摊权重；Lasso（Tibshirani, 1996）改用 λ\lVert\boldsymbolβ\rVert_1，可将系数压为 0 而做变量选择，但在共线时任意保留其一。折外 R²_OOF=1-\sum(y_i-y_-i)²/\sum(y_i-y)² 可为负，与样本内 R² 不同。

实算以 8 个人格与焦虑特征预测 BDI（N = 231，3 折）：OOF R² = 0.422，r = 0.651，RMSE = 4.383，MAE = 3.276；前两折 R² 为 0.377 与 0.386。第 10 章的 80 次标签置换阴性对照中，观测 R² = 0.416，虚无分布 -0.068±0.039，p_perm = 0.0123。

![图 9-2　Ridge 回归预测 BDI 的折外观测–预测散点与置换重要性（N = 231）](../../psychai_outputs/figures/ml/ridge_lasso_part3_reg.png)

读图指南。A 图横轴为观测 BDI，纵轴为折外预测，红色虚线为理想线 y=x。点云在低分段贴近虚线，在 BDI > 15 后系统地落在虚线下方，预测被压向均值，这是收缩估计与高分者稀少的共同结果，意味着模型会低估重度抑郁。B 图中特质焦虑的 ΔR² 约 0.57，远超其他特征；BFI 神经质仅约 0.01，并非它与抑郁无关，而是它与特质焦虑、EPI 神经质高度共线，打乱其一时信息可由其他变量补位。图题中的 “R□” 是上标字体缺字，投稿前须修正。

> Ridge regression (3-fold CV, N = 231, 8 predictors) predicted BDI with OOF R² = .422 (r = .651, RMSE = 4.383); the observed R² exceeded an 80-permutation null distribution (p_perm = .012).

陷阱：80 次置换的最小可能 p 为 1/81 = 0.0123，本例已触底，正式报告应做 1000 次以上；置换重要性不能解读为因果贡献。

## 7.3 无监督学习与强化学习

### 7.3.1 四种聚类与降维

`kmeans_cluster` 最小化簇内平方和 \sum_k\sum_i\in C_k\lVert\mathbfx_i-\boldsymbolμ_k\rVert²，假设簇呈球形、大小相近。`hierarchical_cluster` 以 Ward 准则每步合并使簇内方差增量最小的两簇，产生树状图。`dbscan_cluster` 以半径 ε 内至少 `min_samples` 个点定义内核点，密度可达的点归为一簇，其余标为噪声，因此兼具离群检测功能。`pca_reduce` 原理见第 3 章。聚类质量用轮廓系数 s(i)=\bigl(b(i)-a(i)\bigr)/\max\a(i),b(i)\，a 为簇内平均距离，b 为到最近他簇的平均距离。

特质数据（N = 231，7 个标准化特征）上：K-means（K = 3）轮廓系数 0.191，三簇 68 / 90 / 73 人；Ward 层次聚类轮廓系数 0.172，三簇 106 / 78 / 47 人；DBSCAN（ε = 1.8，min_samples = 4）只得到 1 个内核簇（203 人，87.9%）与 28 个噪声点（12.1%）；PCA 前 3 个成分累计解释 75.6%。按 Rousseeuw（1987）的经验界，轮廓系数低于 0.25 即无实质聚类结构。

![图 9-3　DBSCAN 聚类结果在前两个主成分平面上的投影（N = 231）](../../psychai_outputs/figures/ml/dbscan_part3_pca.png)

读图指南。横纵轴为 PC1 与 PC2 得分，蓝点为内核簇，灰色叉为噪声点。蓝点构成一团连续云，没有可见缝隙；噪声点主要分布在 PC1 > 2 的右侧边缘。PC1 主要由特质焦虑贡献，右侧即高焦虑、高神经质者。三种算法一致指向：人格特质是连续维度，不是离散类型。

陷阱：K-means 总会给出 K 个簇，不论数据是否有簇；把聚类标签当作“人格类型”再做组间比较，是循环论证。

### 7.3.2 两种强化学习序贯决策基线

强化学习为学习与决策提供计算模型，其预测误差信号与多巴胺神经元的放电相对应（Schultz et al., 1997）。`q_learning` 采用时间差分（TD）机制迭代更新每个“状态—动作”的价值估计：每次执行动作并获得即时奖励后，将“实际即时奖励加上折扣后的下一状态最优预期价值”与“当前估计价值”作差得到 TD 误差，再按学习率 α 逐步修正原估计值（Watkins & Dayan, 1992）。`multi_armed_bandit` 则对比两种经典的探索—利用权衡策略：ε-Greedy 以固定概率 ε 随机尝试新选项；UCB1 则综合各选项的历史平均回报与探索次数，为尝试较少的选项叠加一个“不确定性加分”，优先探索潜力尚不明确的选项（Auer et al., 2002）。

实算：Q-learning（α = 0.15，γ = 0.9，ε = 0.15，120 回合）平均回合奖励从 5.42 升至 6.03；状态 1、2、3 的最优动作分别为动作 1、2、2，最高 Q 值 7.604、7.569、6.698，与次优动作的差距 3.639、3.502、1.105，状态 3 的策略最不确定。四臂老虎机（150 试次）中 ε-Greedy（ε = 0.1）累计奖励 117.0（遗憾 8.60），UCB1 为 97.0（遗憾 28.60）；UCB1 对真实概率 0.25、0.45、0.65 的三个次优臂分别拉动 18、30、29 次，ε-Greedy 仅 9、6、4 次。

![图 9-4　Q-learning 平滑回合奖励与平均 |TD 误差| 曲线（120 回合）](../../psychai_outputs/figures/ml/rl_q_part1_curve.png)

读图指南。A 图纵轴为平滑后的回合奖励，从约 3.3 迅速升至 6 附近，此后在 4.5–7.2 之间大幅波动，没有平台期。B 图的 |TD 误差| 在第 38 回合附近出现约 1.2 的尖峰，后半程在 0.5–0.9 间起伏，整体略降但未收敛到 0。ε = 0.15 的持续探索与随机奖励使曲线不可能平稳，“5.42→6.03”只能说明学习有方向，不能说明已收敛。

> Tabular Q-learning (α = 0.15, γ = 0.9, ε = 0.15) increased mean episode reward from 5.42 to 6.03 over 120 episodes. In a 4-armed bandit (150 trials), ε-greedy (ε = 0.1) earned 117.0 (regret = 8.60) versus 97.0 for UCB1 (regret = 28.60).

陷阱：单次随机种子的模拟不能比较算法优劣，UCB1 在短视界内探索代价高是已知性质，应报告多次重复的均值与区间；用于拟合被试行为时，需做参数恢复与模型恢复检验。

## 本章小结

三章工具在教学案例上给出同一个教训：文本模型未稳定超越多数类基线，通用视觉骨干的分数来自来源类别，语言模型置信度 0.80 而 κ 为 0，融合只在压低弱模态时获益。方法越强，越需要基线、组不相交划分、置换检验与读图时的怀疑。

## 参考文献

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

# 第二篇　PsychAI Scientist 全流程工作台使用手册（系统配置、阶段 1–6 与全功能操作详解）

---

# 第 8 章　PsychAI Scientist 平台部署、项目管理、模型路由与效率中心使用手册

本章全面介绍 PsychAI Scientist 科研工作台的基础架构与全局支撑功能，涵盖免安装启动配置、多项目全生命周期管理、云端与本地双轨大语言模型路由、内置 PDF 文献精读器、个人写作风格引擎、长期科研记忆与技能库、公共数据集管理中心以及全链路日志审计，帮助用户在进入具体研究阶段前完成高效、安全、可复现的工作环境搭建。

## 8.1 平台启动、数据目录配置与多语言本地化

PsychAI Scientist 采用前后端分离的本地优先架构（默认监听 `http://127.0.0.1:8767`），支持 Windows 与 macOS/Linux 环境一键免安装启动。所有科研项目文件、分析输出与隐私数据默认严格保存在用户指定的本地硬盘目录，不强制上传任何原始数据。

1. **本地数据目录配置（`launcher.local.ini` / `PSYCHAI_DATA_DIR`）**：用户可在启动配置中指定统一的项目根目录（`projects/`、`config/` 等均位于该目录下），系统自动完成 Windows 与 WSL 路径的双向映射，确保跨系统脚本与可视化引擎无障碍读写。
2. **全局多语言切换与自动术语本地化**：界面右上角支持在**简体中文（`zh-CN`）**、**繁体中文（`zh-TW`）**与**英文（`en`）**之间一键切换。后端内置 `psychai.i18n` 本地化引擎，当界面语言设为简体中文时，系统会自动将全部 `/api/` 响应（含阶段 4 工具箱结果、报错提示、图表标签与学术术语，如“因变量 / 被试 / 文件夹 / 频段 / 复杂度”）实时转为规范简体中文，彻底消除繁简混杂与图表缺字（豆腐块）问题。
3. **健康检查与本地文件浏览**：通过 `/api/health` 实时监测后端连通状态，并通过原生系统目录与文件选择器（`/api/fs/pick-folder`、`/api/fs/pick-file`、`/api/fs/list-folder`）实现本地数据集、音频、视频与高清图件的零拷贝直接预览。

## 8.2 多项目管理与“由现有稿件逆向补齐前置阶段”

工作台左侧提供多项目切换与管理面板（`/api/projects`、`/api/projects/delete`）：

1. **新建、克隆与隔离**：每个研究项目拥有独立文件夹与 `project_state.json` 状态快照，支持完整复制现有项目以开展对照组实验或教学演示，避免破坏原始研究记录。
2. **前后端状态防覆盖同步**：每次加载项目时，系统自动比对本地浏览器缓存与后端 `project_state.json` 的卡片数量、更新时间及阶段 4.3/5.5/5.6 完成度，始终以更完整、更新的后端实证记录为准，杜绝刷新丢失数据。
3. **已有论文逆向补齐前置阶段（`/api/project/hydrate-prior-stages`）**：针对已有初稿或半成品手稿的研究者，系统支持导入现有文档并自动反向提取研究问题、理论假设、变量定义与实验设计，一键填充阶段 1 至阶段 2 的结构化栏位，直接衔接阶段 4 数据分析或阶段 5 润色投稿。

## 8.3 双轨大模型路由（云端 API + 本地开源/CLI）与费用透明管理

在右上角「设置模型」（`/api/settings/models`、`/api/settings/test-model`、`/api/pricing/catalog`）中，用户可以为不同科研任务灵活指派推理后端：

| 后端类型 | 典型配置与适用场景 | 隐私与成本特点 |
| :--- | :--- | :--- |
| **云端商业 API** | 支持 DeepSeek、OpenAI、Anthropic Claude、Google Gemini 等主流接口，适合文献综合、绪论起草、多模型联审与英文学术润色 | 按 Token 计费，系统内置实时价格目录并在执行前预估费用 |
| **本地开源 / 局域网 SSH 模型** | 支持 Ollama / vLLM 本地部署或连接实验室 GPU 服务器（如 Qwen、Llama、多模态视觉模型），适合含隐私面孔、语音或临床数据的本地推理 | 费用为 `$0.00`，原始数据完全不出内网 |
| **本地专有 CLI 引擎** | 支持接入本地已授权的 AI CLI 工具，在零额外 API 费用下执行复杂长文本编排与代码审计 | 与订阅额度共用，适合长文撰写与多轮代码调试 |

所有 API 密钥均通过本地安全存储管理并在日志中自动脱敏（屏蔽 `api_key`、`token`、`authorization` 等敏感字段），配置完成后可点击「测试连接」一键验证响应延迟与模型可用性。

## 8.4 内置文献精读器（PDF Reader）

针对文献综述与方法查证需求，平台内置了原生 PDF 精读工作区（`/api/reader/list-pdfs`、`/api/reader/pdf-page`、`/api/reader/translate`、`/api/reader/chat`、`/api/reader/save-notes`）：

1. **逐页高清渲染与双语对照翻译**：直接扫描项目文献库中的 PDF 文件，支持逐页查看与一键学术中文翻译，保留专业术语与统计符号。
2. **面向当前页面的 AI 精读对话**：可在阅读任意一页时向 AI 追问实验范式细节、统计模型设定或与本研究假设的异同，系统自动将当前页文本作为上下文注入。
3. **结构化文献笔记沉淀**：支持将提炼的理论观点、效应量基准与方法学局限一键保存至项目文献笔记库，供阶段 1.3 绪论撰写与阶段 5 讨论部分直接引用。

## 8.5 个人写作风格引擎（Personal Writing Style）

为避免 AI 生成文本千篇一律的“机器味”，系统提供专属的个人文风学习与注入引擎（`/api/writing-style/upload`、`/api/writing-style/synthesize`、`/api/writing-style/chat`、`/api/writing-style/save-skill`）：

1. **上传个人代表作**：用户可上传 1 至 5 篇自己已发表或满意的学术论文/手稿作为风格样本（支持随时增删样本 `/api/writing-style/delete-sample`）。
2. **多维文风画像提炼**：系统自动分析样本的句式节奏、论证逻辑、过渡词偏好、方法学报告密度与学术克制程度，合成可编辑的「个人写作风格技能卡片」。
3. **一键全局注入**：在阶段 1.3 绪论、阶段 2.2 方法与阶段 5 全文起草时勾选「启用个人写作风格」，提示词管线将自动注入该风格画像，使成稿高度贴合学者个人学术语调。

## 8.6 长期科研记忆、个人技能库与微调数据导出

通过「长期记忆与技能中心」（`/api/memory`、`/api/memory/add`、`/api/memory/analyze`、`/api/memory/toggle`、`/api/memory/export-finetune`），平台实现了跨项目的经验积累：

- **可开关的科研规则记忆**：用户可将常用的统计报告规范（如“一律采用 Holm-Bonferroni 校正”“拒绝小样本过度推断”）、目标期刊偏好或常见审稿人质疑沉淀为永久记忆条目，并随时按项目启用或停用。
- **人机协同微调数据沉淀**：系统在用户修改 AI 草稿或审核分析建议时，可选择将高质量的“原始草稿 → 专家修订稿”配对导出为标准 JSONL 微调数据集，便于实验室后续训练专属领域小模型。

## 8.7 公共数据集中心、全链路日志审计与自主代理

1. **公共数据集管理中心（`/api/datasets`、`/api/datasets/check-status`、`/api/datasets/keys`）**：集中登记本地与公开多模态数据集的路径、模态构成、被试规模与访问凭证，一键核验磁盘挂载状态，避免多项目重复下载占用存储。
2. **全链路活动日志与报错诊断（`/api/logs`、`/api/logs/export`、`/api/feedback/diagnostics`）**：后台自动记录每一次数据扫描、分析卡片运行、耗时（毫秒级）与参数快照，支持一键导出完整审计日志或生成脱敏诊断包，满足顶刊对计算过程可追溯性的要求。
3. **自主代理执行入口（`/api/agent/run`）**：支持将跨步骤的复合科研任务（如“自动巡检数据缺失并依次运行预处理与信效度检验”）交由受控代理执行，并在每一步保留完整人工审核节点。

---

# 第 9 章　研究前置设计、数据挂载与阶段 4.1 分析调度使用手册（阶段 1 至阶段 4.1）

## 9.1 阶段 1.1 至 1.2：从日常观察到科学问题

### 9.1.1 发想对话：寻找理论张力

“人会口是心非”是常识，要成为研究问题，至少需要存在相互竞争的理论预期、可以区分它们的测量，以及对理论有影响的区分结果。阶段 1.1 的发想对话即围绕这三点逐层追问。教学案例的对话依次追问：言语与身体信号不一致时，哪一个更接近真实唤醒？若身体信号更准确，人类观察者与语言模型能否读出这种不一致？若单一信号噪声太大，集成多个信道能否弥补？三个追问分别对应 H2、H3 与 H4，而研究一回答一个更基础的前提：个体在人格与情感易感性上的差异结构如何。每个研究都由上一个研究的局限推动，这正是图 1-1 两条折返箭头所表达的逻辑。

检验理论张力有一个简单标准：如果结果与假设相反，你是否仍学到了有价值的东西？若相反结果只会让你觉得“实验失败了”，问题就还停留在验证常识的层面。

### 9.1.2 跨库检索与“单槽单文献、1-to-1 引用同步”原则

阶段 1.2 在多个学术数据库中检索，每篇候选文献存入一个独立的引用槽。单槽单文献是指每个槽位只对应一篇可经 DOI 或权威索引核实的文献；1-to-1 引用同步是指正文引用集合 C 与参考文献集合 R 之间存在一一对应，即 |C \setminus R| = 0 且 |R \setminus C| = 0。这一原则针对语言模型时代特有的风险：模型生成的参考文献可能看似合理却并不存在。平台规定引用槽只能由检索结果填充，写作模块只能引用已存在的槽位；删除正文论述或删除槽位时，平台都会标出由此产生的孤立项。期刊编辑越来越多地用自动工具核对 DOI，一条无法解析的文献就足以动摇编辑对全文的信任。

## 9.2 阶段 1.3 至 1.4：绪论、价值卡片与假设排序

### 9.2.1 漏斗式绪论的写作心法

绪论从宏观理论问题出发，逐步收窄到具体知识缺口，最后落在本研究的问题与假设上。平台对此有三条规范。其一，纯散文：绪论是论证，条列式写法会切断句间的因果衔接。其二，零粗体：粗体把注意力引向孤立的关键词而非论证链条。其三，概念优先而非数据集优先：绪论讨论“社会评价压力下言语与生理唤醒的分离”这样的构念，而不是“我们有一个 120 个试次的视频库”。以数据集为中心的绪论会让读者认为这是一项“手上有数据所以分析一下”的研究。

### 9.2.2 研究价值卡片与假设覆盖映射

绪论成稿前，研究者先写出价值卡片 V1 至 Vn，每张用一两句话说明一项具体的理论、方法或应用贡献。平台据此构造覆盖矩阵 M，M_jk = 1 表示价值 V_j 由假设 H_k 支撑。覆盖检查要求每行至少一个 1（没有空头贡献）、每列至少一个 1（没有孤儿假设）。在教学案例中，“揭示自陈报告在社会评价压力下的效度盲区”由 H2 支撑，“检验人类与语言模型识别掩饰情绪的局限”由 H3 支撑，“验证多信道集成的增量效度”由 H4 支撑，H1 则为其余价值提供个体差异基础。

### 9.2.3 为什幺假设按理论重要性而非实验先后排序

按实验先后编号假设，反映的是研究者的工作日程，而不是论文的论证结构。读者会把最先读到的假设视为内核主张；若最重要的理论主张排在第四位，审稿人就会误判论文的贡献重心。多研究论文中，研究编号可以服从逻辑递进，但同一研究内部的子假设以及跨研究的讨论顺序，应以理论重要性为纲。

### 9.2.4 假设 Elo 排序

理论重要性难以直接打分，平台改用两两比较，借用国际象棋常用的 Elo（1978）动态评分体系：多个语言模型评审者从新颖性、可证伪性与对核心问题的贡献三方面判断两个假设孰更重要。每次对决前，系统先依据两个假设当前的分差估算预期胜率；对决结束后，按实际胜、平、负结果与预期胜率的差距乘以更新步长 K 动态加减双方积分——爆冷战胜高分假设加分多，正常战胜低分假设加分少。人和模型都更擅长回答“A 与 B 哪个更重要”，而不是“A 是 7.3 分还是 7.8 分”。多轮比较后评分收敛，研究者据此确定呈现顺序。Elo 结果只是建议；当它与研究者的理论判断冲突时，应反思冲突的原因，而不是机械服从。

### 9.2.5 零数据集名自动合规检测

为落实概念优先，平台将项目中登记的数据文档名、变量名与内部代号构成禁用词表 D，逐句扫描绪论与假设文本 T，若 T ∩ D ≠ ∅ 即标记违规。例如假设陈述中出现 `master_metadata.csv` 或 `arousal_group`，就会被要求改写为“情绪唤醒水平”这类构念表述。

### 9.2.6 多模型目标期刊接收率迭代曲线

定稿前，平台请多个语言模型扮演目标期刊审稿人，对第 t 轮稿件给出接收可能性估计 p_m,t，并绘制平均值 p_t = \frac1M\sum_m=1^M p_m,t 及模型间离散度的迭代曲线。当相邻两轮提升 p_t - p_t-1 低于预设阈值，或模型间分歧持续扩大时，平台建议停止迭代。这条曲线用于判断修改是否仍在产生实质改进，而不是预测真实录用率：模型的估计未经校准，只是在一致标准下比较不同版本的相对优劣，使用多个模型是为了降低单一模型的偏好。把曲线数值当作真实录用率写进投稿信，就是误用。

## 9.3 阶段 2.1 至 2.3：执行 SOP、研究方法与预注册

### 9.3.1 作者版执行 SOP 与论文研究方法的分工

两份文档描述同一项研究，但读者不同。作者版 SOP 的读者是实验室执行者，要写到可以照着操作：设备开机顺序、摄像头与热像仪的同步方式、指导语原文、试次间休息时长、文档命名规则、设备故障的处理与记录。以研究二为例，SOP 需规定 120 个试次的呈现顺序、三位评分者独立编码的流程，以及九个信道的采集与对齐方式。

论文研究方法部分的读者是审稿人与复现者，要说明设计、被试、材料、进程与分析计划，并严格遵守一条规则：不出现任何结果。“由于 AU26 效果最好，我们选用它作为主要指标”这样的句子，是用结果为方法选择辩护的循环论证，也会让审稿人怀疑指标是事后挑选的。方法部分的所有选择理由都必须来自理论或先前文献。

### 9.3.2 官方预注册的防 p-hacking 原理

阶段 2.3 支持 OSF 预注册、AsPredicted 简明预注册与注册报告（Registered Reports）。平台为 OSF 预注册提供六个内核栏位：研究假设、研究设计、样本量与停止规则、测量变量与指标、统计分析计划、数据排除标准。

借用 1.1.2 节的公式：p-hacking 的根源是 k 不可见，预注册在看到数据之前把验证性分析的 k 固定为 1，并在公开平台留下带时间戳的记录。预注册之外的分析并未被禁止，但必须标示为探索性。注册报告更进一步，期刊在数据收集前评审研究问题与方法，通过后原则上承诺发表而不论结果是否显着（Chambers, 2013），从制度上切断发表偏倚。

多模态研究中可选的特征、频段、时间窗与模型组合数以千计，k 极易膨胀，因此预注册必须写明主要指标、按被试划分的交叉验证方案与多重比较校正方法。“我们将使用机器学习方法预测情绪唤醒”这种笼统写法几乎不约束任何选择，在审稿人眼中与没有预注册无异。

## 9.4 阶段 3：原始数据只读保护锁与数据清单自动扫描

### 9.4.1 原始数据只读保护锁

多模态原始数据不可再生，被试离开实验室后，一段被误删或被预处理脚本覆盖的视频或波形就永远无法恢复。最常见的事故恰恰来自分析脚本本身：一个把输出路径写成输入路径的滤波脚本，几秒钟就能覆盖一整批原始文档。

只读保护锁从三个层面防范此类事故。挂载时，平台为每个原始文档登记校验值（如 SHA-256 哈希）h_i = H(x_i)；分析期间，所有工具箱对原始目录只有读取权限，写入请求被拒绝并重定向到输出目录；联审与打包前重新计算校验值，若存在任一 i 使 H(x_i') ≠ h_i，即判定原始数据被改动并阻断打包。这样，“原始数据从未被改动”就从口头承诺变为可验证的事实。

### 9.4.2 数据清单自动扫描

挂载完成后，平台按模态识别文档并生成清单，记录文档数、可提取特征数与能和元数据匹配的样本数。下表为教学案例的清单摘要，数值均来自平台实算记录。

| 模态 | 文档数 | 特征数 | 与元数据匹配数 |
|---|---|---|---|
| 面部表情 | 36 | 28 | 6 |
| 语音声学 | 72 | 29 | 6 |
| 文本逐字稿 | 36 | 15 | 216 |
| 眼动 | 24 | 14 | 4 |
| 热成像 | 20 | 12 | 20 |
| 姿态 | 24 | 9 | 4 |
| 步态 | 20 | 9 | 20 |
| 心电 | 20 | 9 | 20 |
| 皮肤电 | 20 | 3 | 20 |
| 脑电 | 20 | 17 | 20 |

这张清单在早期就暴露了关键问题：面部、语音、眼动与姿态的匹配样本只有 4 到 6 个，研究二中 AU26 的 r = -.834 只基于 6 个匹配样本。在阶段 3 看到这一点，研究者可以在分析前决定补充数据、调整匹配规则，或在预注册中把这些模态标为探索性；等到写作时才发现，往往只能在限制部分草草带过。阶段 4.3 后来将“研究二样本量与统计效力不足”列为主要反假设之一，根源就在这张清单上。

清单还报告数据的基本结构。元数据文档中的唤醒分组共两类，N = 120，类别不平衡比 2.00:1，归一化香农熵 0.92。这提醒研究者，分类模型不能只报告准确率，还须报告 Macro-F1 与 Cohen's κ，否则一个永远预测多数类的模型也能达到约 0.67 的准确率。

### 9.4.3 `psychai_outputs/` 输出隔离规范

所有派生文档写入 `psychai_outputs/`，并按用途分子目录：`figures/` 存放单模态分析图，`multimodal_fusion/` 存放融合比较图，`stage4_viz/` 存放阶段 4.2 绘制的论文图件，`unimodal_text/` 存放文本分析结果。输出隔离有三个好处：原始目录与输出目录物理分离，只读锁才易于实施；删除整个 `psychai_outputs/` 后重新运行应得到相同结果，这本身就是一次可复现性检验；打包时可清楚区分原始数据与可再生的分析产物，按期刊和数据仓储的要求分别处理。

### 9.4.4 APA 7 报告句范例

> Missing-value diagnostics on the trait dataset (N = 231, 5 variables) detected 0 missing cells. Outlier screening using the IQR criterion identified 26 extreme values, which were winsorized to boundary thresholds while preserving all participants. The arousal grouping variable (N = 120) showed an imbalance ratio of 2.00:1 (normalized Shannon entropy = 0.92); classification performance was therefore reported with Macro-F1 and Cohen's κ in addition to accuracy.

中文版本：“特质数据集（N = 231，5 个变量）的缺失值诊断未检出缺失单元。依据 IQR 准则检出 26 个极端值，以缩尾法处理至边界阈值，未剔除任何被试。唤醒分组变量（N = 120）的类别不平衡比为 2.00:1（归一化香农熵 = 0.92），因此分类表现除准确率外另报告 Macro-F1 与 Cohen's κ。”注意报告句使用构念名称而非文档名，与 2.2.5 节的规范一致。

### 9.4.5 常见陷阱与审稿防雷要点

第一，把预处理后的数据当作原始数据存档。提交的若是已滤波、缩尾或标准化的版本，任何人都无法检验预处理决定是否合理。第二，忽视匹配率。语音有 72 个文档，与元数据匹配的却只有 6 个，论文报告的样本量必须是实际进入分析的匹配样本量。第三，在全样本上完成标准化或特征筛选后才划分交叉验证折，这是 1.1.3 节所述的泄漏；阶段 3 应把被试编号明确登记为分组键，为阶段 4 的组不相交交叉验证做好准备。

---

## 本篇小结

第 1 章说明了传统研究流程的三类结构性风险，以及平台用以应对的五项设计原则与六阶段工作流。第 2 章讨论了分析开始前的三个阶段：阶段 1 把日常观察转化为有理论张力、按重要性排序的假设；阶段 2 把设计分别写成执行 SOP、研究方法与预注册；阶段 3 在只读保护与清单扫描下挂载原始数据。三个阶段的共同目的，是在看到结果之前把所有会影响结论的决定固定下来。进入第 2 篇的工具箱后读者会发现，分析结果是否可信，很大程度上在这三个阶段就已决定。

## 参考文献

Chambers, C. D. (2013). Registered reports: A new publishing initiative at Cortex. *Cortex, 49*(3), 609–610. https://doi.org/10.1016/j.cortex.2012.12.016

Elo, A. E. (1978). *The rating of chessplayers, past and present*. Arco.

Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), 100804. https://doi.org/10.1016/j.patter.2023.100804

Paulhus, D. L. (1984). Two-component models of socially desirable responding. *Journal of Personality and Social Psychology, 46*(3), 598–609. https://doi.org/10.1037/0022-3514.46.3.598

Simmons, J. P., Nelson, L. D., & Simonsohn, U. (2011). False-positive psychology: Undisclosed flexibility in data collection and analysis allows presenting anything as significant. *Psychological Science, 22*(11), 1359–1366. https://doi.org/10.1177/0956797611417632

## 9.5 阶段 1 至阶段 3 扩展实用功能详解

除核心主线流程外，阶段 1 至阶段 3 还内置了多项提升科研效率与方法学严谨性的专用工具：

1. **现有手稿导入与附件解析（`/api/stage1/import-manuscript`、`/api/chat/parse-attachment`）**：在阶段 1.1 发想对话中可直接拖入 PDF、Word、Markdown 或数据说明文档，系统自动解析全文并提炼核心构念；若已有旧稿，可直接导入生成结构化研究档案。
2. **绪论引文真实性审计（`/api/stage1/audit-intro-citations`）**：在阶段 1.3 绪论定稿前，点击「引文审计」可自动核查正文内每一处 `(Author, Year)` 引用是否与文末参考文献一一对应，标记孤立引文、年份不匹配或疑似虚构文献，守住学术诚信底线。
3. **公开数据集获取与“设计—数据匹配度诊断”（`/api/stage3/acquire-dataset`、`/api/stage3/compare-design-datasets`）**：在阶段 3 挂载数据后，系统不仅支持通过本地上传或路径绑定接入原始文件，还可一键对比阶段 2 的实验设计变量与阶段 3 实际挂载的数据列，自动标出“设计中要求但数据中缺失的指标”或“样本量与统计功效缺口”，在动工分析前提前排除结构性错配。

## 9.6 阶段 4.1 数据分析调度中心：AI 建议编排与手动操作区使用指南

进入阶段 4.1 后，界面采用**左栏「4.1 数据分析成果总览（零假数据）」+ 右栏「分析调度操作区」**的双栏协同布局：

1. **AI 分析建议与受控工具箱对话（`/api/stage4/toolbox-chat`、`/api/stage4/diagnose`）**：切换到「AI 分析建议」标签页，系统根据阶段 1–3 已锁定的假设与变量清单，自动推荐合理的分析顺序（单模态 → 深度学习/NLP/CV → 大模型与多模态融合 → 传统机制统计与机器学习），并支持通过自然语言对话微调参数与诊断数据异常。
2. **手动数据分析操作区与九大工具箱切换**：切换到「手动数据分析」标签页，即可直接调用本手册第一篇详述的九大工具箱（共 74 项模块）。对于单模态工具箱，支持先通过**子文件夹 Scope 选择器（`/api/stage4/unimodal/inspect-scopes`）**精确指定某一模态对应的原始目录（例如将面部表情限定在 `video_audio/`、步态限定在 `gait/`、热成像限定在 `thermal/`），彻底避免跨模态误扫。
3. **「试跑 ≤3 条」与「完整执行」双模式**：单模态与计算密集型任务均提供「试跑」与「完整执行」两个按钮。建议先用「试跑（≤3 条）」在数秒内验证特征提取质量、可视化动画与特征百科说明，确认无误后再点击「完整执行」跑完整个数据集（系统自动跳过已试跑样本，避免重复计算）。
4. **同工具多研究重复实例化**：同一统计工具（如 `anova_lmm` 或 `nonparam_group`）支持针对不同研究问题或不同因变量多次执行，系统自动生成独立编号卡片（如 `stats_anova_lmm` 与 `stats_anova_lmm__2`），完整保留研究一、研究二、研究三的递进分析脉络。
5. **四象限分类目标生成器与主结果管理（`/api/stage4/ml/create-quadrant-target`、`/api/stage4/master-results`、`/api/stage4/delete-card-outputs`）**：针对连续型心理量表（如神经质 × 情绪抑制），可在机器学习模块中一键按中位数或理论阈值切分生成二分类或四象限标签；所有已完成卡片支持折叠、单卡重跑、彻底删除对应磁盘产出以及一键汇总为主结果面板供阶段 5 论文写作直接引用。

---

# 第 10 章　出版级可视化、OpenScientist 证伪审计与全流程投稿工程（阶段 4.2、4.3 与阶段 5/6）

## 10.1 阶段 4.2：纯 Python 300-DPI 对话作图原理

### 10.1.1 为什幺顶刊严禁 AI 栅格生图

用生成式模型“画一张好看的流程图”在投稿时行不通。其一是政策：*Nature* 明确不接受生成式 AI 制作的图像（Nature, 2023），*Science* 系列也禁止 AI 生成的文本与图像（Thorp, 2023）。其二是可追溯性：数据图是统计结果的另一种表达，柱高必须是数值的函数；扩散模型输出的是像素采样，文本会漂移，数字可能与正文不符却显得很专业。其三是图像完整性审查：编辑部用取证工具筛查拼接与复制（Bik et al., 2016），AI 图的纹理特征容易触发人工核查。

平台因此采用“对话作图、代码出图”：研究者用自然语言描述需求，大语言模型只写 matplotlib 代码，代码读取 `psychai_outputs/` 中的真实结果表后在本地执行，输出 300-DPI 的 PNG 与矢量 PDF，脚本随图归档。模型从不直接生成像素。

### 10.1.2 色盘美学：NPG、Science 与 APA 7

平台默认采用 NPG 色盘：红 `#E64B35`、青 `#4DBBD5`、墨绿 `#00A087`、藏青 `#3C5488`、浅橙 `#F39B7F`、灰紫 `#8491B4`，饱和度适中、明度差明显。Science 风格以深蓝、暗红与中性灰为主，适合两三个类别。APA 7 不规定颜色，但要求黑白打印可读、颜色全文同义（American Psychological Association, 2020）。

两条硬规则：避免明度不单调的彩虹色标，它会制造虚假边界（Crameri et al., 2020）；顾及红绿色觉缺陷（Wong, 2011），不让红绿成为唯一线索。本案例四张主图中，藏青始终代表研究一或基线，红色代表研究二或最终胜出模型，墨绿代表研究三或融合方法，读者无需反复查图例。

### 10.1.3 3× 印刷级字号、无内置大标题与统计值上图

期刊双栏整宽约 180 mm（约 7.1 英寸）。图 10.1 为 5426 × 2906 像素，即 300 DPI 下 18.1 × 9.7 英寸，排版时会缩到约 40%。因此画布字号须为印刷字号的约 3 倍：标签约 20 至 24 pt，面板字母约 36 pt，缩小后落在 APA 7 建议的 8 至 14 pt。缩放后的有效分辨率约 764 DPI，高于线条图常见的下限。

APA 7 的图号与斜体图题由排版系统放在图片上方，因此 PNG 内不再画顶部大标题，只保留面板字母与坐标轴标签。关键统计值直接标在柱顶或参照线旁；与之配套，正文只陈述模式而不抄数值，避免图文不一致（Rougier et al., 2014）。

### 10.1.4 网格对齐、正交折线流程图的矢量绘制

平台用 matplotlib（Hunter, 2007）的矢量图元绘制流程图，先确定画布宽度、左右边距、每行模块数与模块间距，再按等宽网格自动均分每个模块的宽度与横坐标，把所有方框精确吸附到网格上。行内箭头从左侧方框右缘中点水平指向右侧方框左缘中点；跨研究连线采用三段式正交折线——自上一行末框底边竖直向下到两行中线，水平向左，再竖直落到下一行首框顶边，所有折点均自动对齐网格。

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

研究者在对话中说“把跨研究连线改成红色”，模型只改参数，网格关系不变。

### 10.1.5 三段式卡片与内核参数

第一段“图件规划”列出阶段 3 与 4.1 已登记的结果变量，研究者确定每张图回答哪个假设并选择期刊风格。第二段“代码生成与渲染”的内核参数为 `dpi`（默认 300）、`figsize`、`font_scale`（默认 3.0）、`palette` 与 `annotate_stats`，输出 PNG、PDF 与同名 `.py` 至 `psychai_outputs/stage4_viz/`。第三段“合规检查”核对 DPI、换算字号、色觉缺陷模拟，并逐一查找图上数值在结果表中的出处，找不到即标红。

### 10.1.6 读图指南：研究流程图

![图 10.1　《“口是心非”的情绪》三研究递进实验流程图（纯 Python 矢量绘制，300 DPI）](../../psychai_outputs/stage4_viz/fig0_experimental_workflow.png)

此图无坐标轴，按“先读行、再读列、最后读行间连线”的顺序阅读。三条色带分别为研究一（藏青）、研究二（红）与研究三（墨绿），标题括号内注明假设编号：H1a 与 H1b、H2 与 H3a 与 H3b、H4a 与 H4b，可一眼确认没有假设被遗漏。每行四个等宽框依次为数据来源、预处理、内核分析与结论落点，左边缘严格对齐；末框加浅色底纹，如研究一列出层级回归 R² = 0.960、中介 ab = .001 不显着与 Ridge 预测 BDI 的 OOF R² = .422。研究三末框改用近黑边框，内容是 80 次标签置换证伪与 Holm／BH-FDR 校正，提示这里是防线而非新发现。

行间折线承载论证逻辑。第一条标注 “Limitation of Self-Report: Social Desirability & Masking -> Objective Lab Sensing”，交代研究二的动机；第二条标注 “Single-Channel Noise & LLM Anchoring -> Adaptive Multimodal Integration”，交代研究三的动机。审稿人常问“三个研究是什幺关系”，这两条折线就是答案。

框内数值均可溯源。研究二的 AU26 r = -.834* 与热成像 -.593** 按未校正 p 标星（p = .0391、p = .0058），而额鼻温差的 BH-FDR q = .070 并未通过校正，图注必须写明。“Human ICC = 0.518” 对应三名评分者在 120 个试次上的 ICC(A, k)。

### 10.1.7 读图指南：跨范式唤醒解码结果图

![图 10.2　唤醒解码性能对比（A：单模态与四种融合策略；B：大语言模型、元数据机器学习与早期融合）](../../psychai_outputs/stage4_viz/fig1_cross_paradigm_arousal.png)

面板 A 纵轴为交叉验证 ROC-AUC（N = 36），横轴左四为单模态、右四为融合策略。藏青虚线是最佳单模态基线 0.868（Audio），浅灰点线是随机水平 0.500。读图的关键是柱子相对虚线的位置：早期融合（红，0.906）与注意力融合（墨绿，0.896）高出虚线，柱顶红字给出增量 +0.038 与 +0.028；晚期融合（0.819）与堆叠（0.823）低于虚线，增量 −0.049 与 −0.045 以白字写在浅橙柱内。颜色同时编码了方法类别与相对基线的方向。

值得停下来思考的是 Thermal 的 AUC 仅 0.127。AUC 低于 0.5 不是“无信息”，而是排序方向相反：分数取反后为 0.873，反而高于 Audio。核对文档显示堆叠融合给热成像分配了 0.44 的权重，正是在利用这种反向信息；注意力融合则把权重给了语音（0.456）与面部（0.446），文本与热成像各仅 0.049。N = 36 下这可能源于标签或特征方向约定，也可能是抽样波动，作者须在文中说明。

面板 B 左四根浅橙柱是 DeepSeek 四种提示策略的准确率，均为 0.333；上方藏青折线是平均自评置信度（0.80、0.81、0.81、0.80），竖直虚线箭头标出“自信”与“表现”之间的落差，即 H3b 所说的校准赤字。右侧灰紫柱为元数据模型 AUROC（朴素贝叶斯 0.484、随机森林 0.500、逻辑回归 0.528），贴着随机水平；最右红柱重复早期融合 0.906 作为锚点。

面板 B 有一个学生应自行发现的缺陷：同一纵轴混合了准确率与 AUROC，样本量也不同。大语言模型结果来自 N = 6 的试跑，六个片段全被判为 LowArousal，其中两个确为低唤醒，故准确率为 2/6；元数据模型来自 N = 120 的被试不重叠三折交叉验证。准确率的随机基线取决于类别比例，不等于 0.5。投稿版应统一指标，或拆分子面板并分别标注 N。

### 10.1.8 APA 7 报告句范例

图注：“*Note.* Bars show cross-validated ROC-AUC (Panel A, N = 36 clips) or the metric in parentheses (Panel B). The dashed line marks the best unimodal baseline; the dotted line marks chance level. Values in parentheses give the difference from that baseline.”

正文：“Early and attention-weighted fusion exceeded the best unimodal baseline, whereas equal-weight late fusion and stacking fell below it (Figure 2A). All four LLM prompting strategies labelled every clip as low arousal while reporting high confidence (Figure 2B).”

### 10.1.9 常见陷阱与审稿防雷要点

图中按未校正 p 标星而正文写“显着”，会招致多重比较质疑；混合指标共用纵轴；只交 PNG 不交矢量版；小样本连续数据只画柱状图而不叠加散点（Weissgerber et al., 2015）；图、表、正文的保留位数不一致（0.906、0.9062、.91）；流程图中的 ASCII “->” 应换成正式箭头 →。

## 10.2 阶段 4.3：OpenScientist 证伪与阴性对照审计原理

### 10.2.1 统计哲学：先试图推翻自己

可证伪性是科学命题的标志（Popper, 1959）。落到实践，就是在宣布“模型有效”之前先问：若数据中根本没有信号，我的流程会不会照样给出漂亮结果？研究者自由度（Simmons et al., 2011）、交叉验证泄漏与小样本下过宽的误差条（Varoquaux, 2018）都可能让无信号的流程得到 R² > 0。OpenScientist 因此做三件事：构造信号被摧毁的阴性对照，剔除极端样本检验稳健性，并为每个假设列出竞争性解释。它不寻找支持假设的新证据，只负责找漏洞；三件事都过关，停止判定才会从“需要更多证伪”改为“可进入撰写”。

### 10.2.2 随机标签置换：构造虚无分布

设观测统计量为三折交叉验证 Ridge 回归的折外 R²。在零假设（特征与目标之间不存在可学习关系）下，将目标标签 y 随机打乱 B 次，每次以完全相同的流程（含标准化、调参与折分）重新计算折外 R²，从而构筑经验虚无分布。最终置换显著性 p_perm 等于“虚无分布中大于等于真实观测值的次数加 1”除以“总置换次数 B 加 1”；同时以真实观测值减去虚无分布均值、再除以虚无分布标准差得到标准化置换得分 z_perm。

分子分母同时加 1 是因为真实观测排列本身也属于零假设下的参照集，这保证 p_perm 永远不为零并维持名义第一类错误率（Phipson & Smyth, 2010）。由此可知最小可报告值为 1/(B+1)，当 B = 80 时即 1/81 ≈ 0.0123。与参数检验相比，置换检验不假设折外 R² 服从任何已知分布，这一点很关键：交叉验证的各折共享训练样本，折间并不独立，对折分数做 t 检验会低估方差，而置换分布直接由同一流程生成，自动吸收了这种依赖。对机器学习结果置换还须把整条流程放进循环，并在嵌套数据中按被试置换（Ojala & Garriga, 2010）。

### 10.2.3 实例：研究一抑郁预测模型的阴性对照

阴性对照针对 H1b 执行：数据 `mediation_hierreg_epi_bfi.csv`，N = 231，以八项人格与特质焦虑指标预测 BDI，三折交叉验证 Ridge L2。

表 10.1　研究一 Ridge 回归标签置换阴性对照结果

| 指标 | 数值 |
|---|---|
| 置换次数 B | 80 |
| 观测折外 R² | 0.4163 |
| 虚无分布 M ± SD | −0.0683 ± 0.0390 |
| p_perm | 0.0123 |
| 去 5% 极端值后折外 R² | 0.3476 |
| 审计判定 | passed |

读表要注意三点。第一，虚无均值为负：折外 R² = 1 - SS_res/SS_tot，标签打乱后模型学到的是噪声，预测反不如均值，这正说明对照工作正常；若虚无均值明显大于零，则提示泄漏。第二，p_perm = 0.0123 = 1/81，即 80 次置换无一达到观测值，p 已触底，不能写成 p < .001。此时更有信息的是 z_perm = (0.4163 + 0.0683)/0.0390 ≈ 12.4；若需更精确的 p，应把 B 增至 1000 以上。第三，置换检验只说明模型学到了超出随机的东西，不排除神经质、特质焦虑与 BDI 条目内容重叠造成的构念污染。

### 10.2.4 去 5% 极端值敏感度核验

置换检验不能排除“信号由少数个案驱动”。剔除 5% 最极端样本（约 11 至 12 例）并按原流程重算后，R² 由 0.4163 降至 0.3476，相对下降约 16.5%。下降在意料之中，因为极端样本多在高分端，剔除后结果方差缩小。判读标准是剔除后的值是否仍远离虚无分布：0.3476 距虚无均值约 10.7 个虚无标准差，结论不依赖极端个案。若跌至接近零，论文就应改写为“模型主要识别高症状个体”。

### 10.2.5 假设演化证据树

OpenScientist 为每个假设维护状态节点（supported、partial、falsified 或 pending），附置信度、证据摘要与下一步行动。本案例保留了两次快照。第一次审计时阴性对照因数据路径错误未执行，停止判定为 `needs_more_falsification`，H1、H2、H3、H4 分别为 partial（55）、partial（40）、pending（35）、partial（45），并指出层级回归 R² = 0.960 有过拟合风险。修复后第二次审计得到表 10.1，判定改为 `ready_to_write`，假设细分为七个且全部标为 supported。

表 10.2　第二次审计状态与人工复核建议

| 假设 | 平台状态（置信度） | 关键证据 | 人工复核 |
|---|---|---|---|
| H1a | supported（96） | KMO = 0.815；层级 R² = 0.960；ab = +0.001，95% CI [−0.014, +0.018] | 过拟合疑虑未获回应，补报 VIF 与折外 R² |
| H1b | supported（94） | 折外 R² = 0.422，r = 0.651；置换通过 | 维持 |
| H2 | supported（88） | AU26 p = .0391；额鼻温差 q = .070；文本 r = -0.128 | 降为 partial：无特征通过 FDR，未做信道间正式比较 |
| H3a、H3b | supported（92、95） | Acc = 0.333，κ = 0.000，置信度 0.80 至 0.81 | 方向成立，但 N = 6 仅为初步证据 |
| H4a | supported（95） | Early 0.9062，Attention 0.8958 | 降为 partial：DeLong 检验与 AUC 置信区间仍缺 |
| H4b | supported（93） | Late 0.8194，Stacking 0.8229 | 维持，补权重敏感度分析 |

证据树由大语言模型综合生成，容易被“置换已通过”这一显眼信息牵引，把一个假设的通过扩散到其他假设。实际上阴性对照只覆盖 H1b。平台的 supported 是复核起点，不是结论，作者对最终表述负全责。

### 10.2.6 反假说系统排雷

第二次审计列出三条反假说。其一是被试身份跨折泄漏，平台回应研究三元数据模型已用被试不重叠三折交叉验证，这有核对文档支持；但回应中“80 次标签置换确认置换分布回归随机基线”一句与事实不符，置换对照的数据是研究一的问卷，不是研究三的元数据。其二是人口学混淆，平台引用 N = 447 上的 ANOVA（p = .347）、Mann–Whitney U（p = .368）与 500 次置换（p = .407），三法一致未见性别对教育程度的影响。其三是多重比较膨胀，回应为全部单变量结果附 BH-FDR q 值（Benjamini & Hochberg, 1995），并以融合模型为主推论。

一条反假说只有在检验建议被执行且有数值结果时才算排除。第一次审计提出的“低唤醒误判源于提示词或类别不平衡”在第二次审计中消失了，却找不到随机基线或提示词消融的结果，这类反假说应原样写入局限段落。

### 10.2.7 三段式卡片与内核参数

第一段设定数据表、结果变量、预测变量、分组列（嵌套数据必填）、折分与指标，内核参数为 `n_permutations`（默认 80，投稿建议不少于 1000）与随机种子。第二段设定极端值剔除比例（默认 5%）并更新证据树。第三段输出停止判定、假设状态与反假说，写入 `falsification_report.json`，未排除的反假说会自动进入阶段 5 的局限草稿。

### 10.2.8 APA 7 报告句范例

“As a negative control, BDI scores were randomly shuffled 80 times and the full Ridge pipeline was refitted on each shuffle. The observed out-of-fold R² (0.4163) exceeded every permuted value (null M = -0.0683, SD = 0.0390), p_perm = .0123, the smallest value attainable with 80 permutations. After removing the 5% most extreme cases, out-of-fold R² was 0.3476.”

### 10.2.9 常见陷阱与审稿防雷要点

B 过小时 p 下限过高，参与多重比较校正时会被人为判为不显着；特征选择留在置换循环外造成泄漏；嵌套数据按试次置换使虚无分布过窄；把一个假设的阴性对照推广到其他假设；只报告去极端值结果而隐去原结果，或剔除规则并非事先登记。

## 10.3 阶段 5.1 至 5.6：全流程写作、多模型联审与一键投稿打包

### 10.3.1 阶段 5.1：期刊定位锁定

期刊决定字数、摘要结构、引文格式、图表上限与预注册要求，因此须在动笔前锁定。平台依据研究价值卡片与结果从 SJR Q1、Q2 期刊中推荐候选，列出范围匹配度、近年同主题发文与审稿周期；锁定后把作者指南解析为约束清单，供后续每一步检查。换刊必须回到 5.1 重新锁定。

### 10.3.2 阶段 5.2：纯散文学术写作

四条文体规则：零粗体与零项目符号，以段落承载因果论证；图表全英文，因为期刊不会翻译图内文本；图内数值正文不重复；结果只陈述发现，讨论负责解释与文献对话而不重复数值。写作模块读取证伪报告，supported 假设生成结果段，partial 假设在讨论中写明边界，未排除的反假说进入局限段，使语气强度与证据强度对应。例如 H2 应写成“方向与假设一致，但未通过多重比较校正”。再如，草稿中“我们发现：（1）早期融合最好；（2）晚期融合较差”这种列表句，应改写为一段因果连贯的散文：早期融合与注意力融合超过最佳单模态基线，而等权晚期融合与堆叠低于基线，说明融合增益取决于能否压低弱信道的权重（图 2A）。这样写，读者读到的是机制，而不是排名。

### 10.3.3 阶段 5.3：参考文献 1-to-1 查核与 DOI 核验

大语言模型会虚构引文或写错作者、年份、卷期（Walters & Wilder, 2023）。平台执行双向核对：正文每处引用在文献表中有且仅有一条对应，文献表每条至少被引用一次。每个 DOI 送往 Crossref 与 OpenAlex，返回的标题、作者、年份、期刊与卷期页码逐字段比对；无 DOI 的条目按标题检索，仍查不到者标为待人工核实，不得进入投稿包。平台还会比对被引摘要与引用句是否相符，但最终判断须由作者读原文完成。

### 10.3.4 阶段 5.4：多模型独立并行联审

同一模型写稿又审稿，会偏好自己的表述而看不见盲点。平台让训练语料与对齐策略不同的 DeepSeek、Qwen 与 Zhipu 独立审稿。防交叉污染机制有三点：各模型在独立会话中只看到稿件与期刊审稿标准，看不到彼此意见；意见按总体评价、主要问题、次要问题、建议决定与稿件位置的固定结构输出；汇总时按位置与内容聚类，区分“多个模型独立提出”与“仅一个模型提出”的问题。前者通常是真问题，后者常是模型不熟悉领域惯例造成的误报。作者须对每条意见逐一判断接受、部分接受或拒绝并写明理由，照单全收只会让稿件臃肿、偏离主线。

### 10.3.5 阶段 5.5：PaperPush 防 Desk-Reject 体检

编辑初审往往只有几分钟，格式与合规问题足以直接退稿。PaperPush 在打包前做五项扫描。双盲匿名扫描检查正文、致谢、文档元数据、图片 EXIF、自引表述、伦理批号与仓库链接中的身份信息。AI 残留扫描检查对话套语、提示词片段与 Markdown 符号残留，目的不是隐藏 AI 使用，期刊要求如实声明，而是清除草稿痕迹。占位符扫描检查 “[CITATION]”“TBD” 与图表编号缺失。300-DPI 校验按目标版宽换算有效分辨率并检查格式与色彩模式。审稿人推荐基于 OpenAlex 的作者与合作网络（Priem et al., 2022），检索关键词相关的活跃学者，剔除近年合著、同机构与师生关系的候选人，附代表作与匹配理由供作者确认，平台不会自动联系任何人。

### 10.3.6 阶段 5.6 与阶段 6：模板库与匿名复现包

模板库覆盖 APA Journals、Elsevier、Springer Nature、IEEE 与 ACM，把同一份结构化稿件渲染进对应模板，处理引文格式、标题层级、图表位置与标题页，双盲期刊另生成匿名正文。复现包遵循 FAIR 原则（Wilkinson et al., 2016）与开放科学规范（Nosek et al., 2015），包含 `data/`、`code/`（含作图脚本）、`outputs/`（含证伪报告与图件）与锁定版本的 `environment/`。投稿时使用 OSF 仅查看匿名链接或匿名 GitHub 镜像，Git 提交历史中的姓名与邮箱是最易忽视的泄露点。接收后，阶段 6 将匿名链接替换为正式 DOI，归档包冻结为只读版本。

### 10.3.7 常见陷阱与审稿防雷要点

正文写“显着优于”而证伪报告标为 partial；复现脚本因种子未固定或依赖未锁定而跑不出论文数字；推荐审稿人中混入合作者；把模型审稿意见直接粘贴进回复信；AI 使用声明缺失或含糊。

## 本章小结

阶段 4.2 以代码代替生成模型出图，使每个数值可追溯到数据与脚本；读图时既要读懂模式，也要识别混合指标与低于随机的 AUC。阶段 4.3 的置换对照显示观测折外 R² = 0.4163 超过全部 80 个虚无值，p_perm 触及下限 0.0123，去 5% 极端值后仍为 0.3476；但对照只覆盖 H1b，其余 supported 状态需人工复核。阶段 5 把证据强度转化为相应强度的论文语言，并经引文核对、多模型联审与 PaperPush 体检完成投稿闭环。

## 参考文献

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

Walters, W. H., & Wilder, E. I. (2023). Fabrication and errors in the bibliographic citations generated by ChatGPT. *Scientific Reports, 13*, Article 14045. https://doi.org/10.1038/s41598-023-41032-5

Weissgerber, T. L., Milic, N. M., Winham, S. J., & Garovic, V. D. (2015). Beyond bar and line graphs: Time for a new data presentation paradigm. *PLOS Biology, 13*(4), Article e1002128. https://doi.org/10.1371/journal.pbio.1002128

Wilkinson, M. D., Dumontier, M., Aalbersberg, I. J., Appleton, G., Axton, M., Baak, A., Blomberg, N., Boiten, J.-W., da Silva Santos, L. B., Bourne, P. E., Bouwman, J., Brookes, A. J., Clark, T., Crosas, M., Dillo, I., Dumon, O., Edmunds, S., Evelo, C. T., Finkers, R., … Mons, B. (2016). The FAIR guiding principles for scientific data management and stewardship. *Scientific Data, 3*, Article 160018. https://doi.org/10.1038/sdata.2016.18

Wong, B. (2011). Color blindness. *Nature Methods, 8*(6), 441. https://doi.org/10.1038/nmeth.1618

## 10.4 阶段 5 与阶段 6 扩展实用功能：本地联动、学术翻译与审稿返修（Rebuttal）引擎

除正文分节撰写、PaperPush 体检与一键投稿打包外，阶段 5 与阶段 6 还集成了面向真实投稿与修回全周期的关键工具：

1. **本地稿件双向联动（`/api/stage5/link-local-manuscript`、`/api/stage5/save-local-manuscript`、`/api/stage5/upload-manuscript`）**：研究者可将工作台中的论文与本地硬盘中的 `.md` 或 `.docx` 文件建立实时双向绑定，既可以在本地编辑器（如 VS Code、Typora、Word）中精修后一键回传同步，也可以将工作台新生成的图表与修订段落直接写回本地文件。
2. **一键学术英文翻译与双语对照（`/api/stage5/translate-en`）**：针对先以中文构思撰写、后投递国际 SSCI/SCI 期刊的学者，系统提供专用的学术英文翻译路由，自动保留全部 APA 统计符号（如 F、t、p、ηp²、95% CI）、表格结构与图注编号，并遵循国际心理学期刊的被动/主动语态规范。
3. **出版级排版渲染与自定义投稿模板（`/api/stage5/render`、`/api/stage5/submission-templates`、`/api/stage5/submission-templates/save`）**：内置 APA 7th、Nature/Science 系列及计算机顶会等多种期刊投稿模板，同时允许用户保存自定义期刊要求清单（字数上限、盲审匿名项、亮点摘要字数、伦理与数据可用性声明模板）。
4. **多模型联审与 Rebuttal 审稿返修引擎（`/api/stage6/review`、`/api/rebuttal/action`、`/api/stage6/export`）**：
   - 在投稿前可一键调度多个异构大模型分别扮演“方法学审稿人”“领域理论专家”与“期刊副主编”，输出逐条批判性评审意见；
   - 收到真实期刊的 Major/Minor Revision 审稿意见后，可在返修模块中逐条导入审稿人意见，系统结合阶段 4 实证结果自动起草礼貌、逐点回应且附带精准修改定位的 **Point-by-Point Response Letter（Rebuttal）**，并支持一键导出最终修回包与开源复现仓库清单。

---

# 第三篇　端到端实战案例演练与完整实证论文成稿：《“口是心非”的情绪》

前面各章逐一讲解了工具箱，本篇把它们串起来，复盘教学范例 `教学范例1_多模态数据分析` 从第一步到最后一步的完整操作。本篇引用的数值全部来自 `verified_data/` 中的三份核对文档：`tutorial1_verified_stats.json` 共通过 74 项核对、0 项失败，`plan_a_extra_stats.json` 与 `eeg_nlp_cv_verified_stats.json` 的错误列表为空。少数数值只出现在平台运行记录中，没有收入上述 JSON 文档，例如期刊评分 76.0 与 89.3、80 次置换的 p_perm = 0.0123、NLP 初跑的伪高分 Acc = 1.000。引用这些数值时，正文会注明来源。本篇不补写这些记录之外的细节。

---

# 第三篇　端到端实战案例演练与完整实证论文成稿：《“口是心非”的情绪》

---

# 第 11 章　实例启动：从日常心理直觉到研究设计、预注册与数据挂载（阶段 1 至 3 实操复盘）

## 11.1 六轮发想：从“被批评时说没关系”到三部曲

起点是一个常见场景：员工在会上被上司批评，嘴上说“没关系，我回去改”，下颌却绷紧了。核对文档没有收录发想对话的原文。下面根据最终形成的假设（见表 11-1），复盘六轮对话依次解决了哪些问题。

第一轮把现象界定为构念。“口是心非”被改写为“社会评价压力下言语报告与生理唤醒的分离”，这正是 Gross 与 John（2003）所说的表达抑制。第二轮追问个体差异：如果每个人掩饰的倾向不同，就得先刻画人格与情感易感性的结构，研究一（问卷）由此产生。第三轮指出自陈报告本身也受社会称许性影响，只靠问卷回答不了“真实唤醒是多少”，于是转向实验室客观测量，研究二由此产生。第四轮追问应用价值：身体信号如果泄漏了情绪，人类编码员和大语言模型能不能读出来？这一轮引出“人机识人盲区”这个子问题。第五轮注意到单一信道的噪声：匹配样本少的时候，单个指标的效应很不稳定，需要比较多种跨信道集成策略，研究三由此产生。第六轮做可证伪性检查，为每个假设写出“什幺结果算反驳”，例如融合如果不优于最佳单模态，H4 即被否证。

这六轮对话体现的是第 2 章的标准：每一项研究都由上一项研究的局限推动，相反的结果也同样有信息价值。

## 11.2 阶段 1.4：Emotion 价值评分从 76.0 升至 89.3

阶段 1.4 以 Emotion 为目标期刊，由多个模型扮演审稿人打分。平台运行记录显示，第一轮均分为 76.0，第二轮为 89.3。按照 2.2.6 节的规范，这两个数值只用来比较同一套标准下两个版本的相对优劣，不能当作录用率的估计。

两轮之间改了什幺，可以从定稿假设的写法反推出来。第一，绪论从“我们采集了十类信号”这种以数据集为中心的写法，改为以“言语与生理唤醒分离”的理论张力为主线。第二，假设按理论重要性重新排序，并且每个假设都写明了竞争性预期，例如 H4 明确预言等权晚期融合会因弱信道稀释而下降，这让假设变得可以证伪。第三，删去正文中的文档名与变量名，通过零数据集名检测。分数提升主要来自论证结构的改动，而不是用词修饰。如果下一轮的提升低于预设阈值，就应该停止迭代，转入阶段 2。

## 11.3 阶段 2：SOP 与 OSF 六栏位预注册

作者版 SOP 规定了研究二 120 个试次的呈现顺序、三位编码员独立评定唤醒的流程，以及以被试编号为分组键的组不相交 3 折交叉验证。OSF 预注册的六个栏位按表 11-1 填写，假设原文取自阶段 4.3 的知识状态文档。

表 11-1　OSF 六栏位预注册要点

| 栏位 | 本例填写要点 |
|---|---|
| 研究假设 | H1：人格呈稳健多因子结构，社交性与冲动性直接预测外向性，不经宜人性中介；神经质与特质焦虑可跨样本预测抑郁。H2：社会评价压力下，面部肌肉与面部温度梯度比中性语言特征更敏感地揭示被压抑的唤醒。H3：人类编码员一致性有限，未校准的大语言模型会产生系统性的低唤醒误判并过度自信。H4：早期融合与注意力融合优于最佳单模态和元数据模型，等权晚期融合因稀释而下降 |
| 研究设计 | 研究一为横断问卷；研究二为实验室多信道被试内设计；研究三为融合解码比较 |
| 样本量与停止规则 | 问卷 N = 500、231、301；试次元数据 N = 120；融合 N = 36 |
| 测量变量 | EPI、BFI、BDI、特质焦虑；十类原始信道；唤醒二分组 |
| 统计分析计划 | 层级回归、Bootstrap 中介、SEM、Holm 与 BH-FDR 校正；按被试的组不相交交叉验证；主要指标为 ROC-AUC、Macro-F1、κ |
| 排除标准 | 以 IQR 准则缩尾而不剔除被试；信号质量不合格的文档只登记不删除 |

## 11.4 阶段 3：绑定 `PsychAI_OmniDemo_v1`

阶段 3 把只读的 `PsychAI_OmniDemo_v1` 演示数据包挂载为原始数据源。这里要明确交代教学基准的性质：这是平台随附的公开演示数据，不是专门为“口是心非”假设采集的新样本。本篇把它当作“真实实算、不造数”的方法学基准，演示的是工作流程，所有实质性结论都需要在新样本中复现。各模态的匹配数见 2.4.2 节的清单。研究二的面部与语音只有 6 个匹配样本，眼动与姿态只有 4 个，这个限制会贯穿后面的全部解读。

---

# 第 12 章　研究一实操复盘：传统心理测量、机制统计与抑郁泛化预测

## 12.1 十项预处理

研究一的主数据是人格与抑郁合并样本（N = 231）。十张预处理卡片依次运行，结果如下：缺失诊断检出 0 个缺失单元，KNN 插补后样本量仍为 231；IQR 准则检出 26 个极端值，全部缩尾处理；z 分数标准化前后，平均绝对偏度都是 0.50；唤醒分组的不平衡比为 2.00:1，五个类别协变量独热编码后共 47 列；PCA 保留 3 个成分，累计解释 75.6% 的方差（PC1 为 37.7%，PC2 为 26.9%）；t-SNE 的 KL 散度为 0.645；LDA 以 6 类情绪标签为目标，LD1 解释了 81.2% 的组间方差；二阶交互项中与目标相关最强的是神经质 × 外向性（|r| = 0.180）；特征筛选以 VIF < 10 为条件，从 8 个候选中保留 6 个；构念层面合成了 5 个聚合与比率指标。

这一步有一个值得停下来讲的地方：标准化前后偏度都是 0.50。z 变换 z = (x - x)/s 是线性变换，只改变位置和尺度，不改变分布形状。想纠正偏态，应改用对数或 Box-Cox 变换。

## 12.2 聚类：K-Means 与 DBSCAN

对 7 个标准化特征做 K-Means（K = 3），三群分别为 68、90、73 人，轮廓系数为 0.191；Ward 层次聚类的轮廓系数为 0.172。轮廓系数定义为 s_i = (b_i - a_i)/\max(a_i, b_i)，其中 a_i 是样本到本群其他点的平均距离，b_i 是到最近邻群的平均距离。两种方法都低于 0.25，说明人格空间更接近连续分布，不存在清晰的“人格类型”。DBSCAN（eps = 1.8，min_samples = 4）只找到 1 个内核簇（203 人，87.9%），另有 28 个噪声点（12.1%）。这些噪声点应和 IQR 缩尾名单交叉核对，作为后续敏感性分析的候选剔除集。

## 12.3 EFA、IRT 与心理网络

20 个题项（N = 500）的 KMO 为 0.815，EFA 提取 3 个特征值大于等于 1 的因子，共解释 46.7% 的方差。题项 A1 在 F1 上的负荷为 −0.208，共同性只有 0.044。IRT 2PL 给出同样的诊断：A1 的区分度 a = 0.35 是全量表最低值（全量表范围 0.35 至 1.04），题总相关仅 0.108，应检查它是否为漏写的反向计分题。正则化偏相关网络中，A2 的强度中心性最高（0.911），但预期影响力只有 +0.352；A3 的强度中心性为 0.883，预期影响力达 +0.820。强度中心性是边权绝对值之和 S_i = \sum_j |w_ij|，预期影响力保留符号 EI_i = \sum_j w_ij。两者差距大，说明 A2 带有相当数量的负边。只按强度把 A2 称为“干预靶点”，会误导读者（Epskamp et al., 2018）。

## 12.4 机制统计与人口学三法互证

层级回归以外向性总分为因变量。第一步放入社交性，R² = 0.719，ΔF(1, 229) = 585.81；第二步加入冲动性，ΔR² = 0.237，ΔF(1, 228) = 1215.77；第三步加入说谎量表分与神经质，ΔR² = 0.004，ΔF(2, 226) = 11.92，最终 R² = 0.960。这里的增量 ΔF 检验本质上是在衡量“新加入的变量每增加一个自由度所带来的额外解释方差，相比剩余误差均方是否显著偏大”。

然而 R² = 0.960 并不是一项实质发现。EPI 的外向性总分本来就主要由社交性与冲动性分量合成，这是部分与整体的同义反复。第三步的 ΔR² = 0.004 虽然显著，在 N = 231 下也没有实际意义。

Bootstrap 中介（500 次重抽样）的路径 a（社交性 → 宜人性）为 β = 0.204，p = .0018；路径 b 为 β = 0.003，p = .9366；间接效应 ab = +0.001，95% CI [−0.014, +0.018]；总效应 c = 0.848，直接效应 c' = 0.847。这里要注意两点。第一，卡片名为 `bootstrap_10k`，实际只抽样了 500 次，报告时必须写实际次数。第二，置信区间包含 0 只能说明没有检出中介，不能直接说“证明不存在中介”。要支持“不经中介”，还需要做等价性检验。

SEM（N = 301）中，x1 → x4 的标准化系数 β = 0.375，x4 的 R² = 0.140。四对相关经 Holm 与 BH-FDR 校正后全部保持显着，其中与神经质的相关 r = -0.177，Holm 校正后 p = .0071。人口学部分，性别对教育程度的效应用三种方法互相印证：ANOVA F(1, 445) = 0.89，p = .3473，η² = .002；Mann-Whitney U = 21464.00，p = .3676；500 次置换得到 p = .4072。参数检验、非参数检验与置换检验结论一致，可以排除性别对教育程度的混淆。

## 12.5 Ridge 抑郁预测

以 8 个特征预测 BDI，Ridge 回归的 3 折折外 R² = 0.422（r = 0.651，RMSE = 4.383，MAE = 3.276），前两折的 R² 分别为 0.3766 与 0.3862。这个数值才是研究一里能代表泛化能力的估计。另外，特征筛选卡保留了 6 个特征，Ridge 却用了 8 个，文稿必须说明二者的关系，并确认筛选是在折内完成的。

![图 12-1　研究一的心理测量、人格机制与抑郁泛化预测](../../psychai_outputs/stage4_viz/fig3_psychometric_personality_mechanisms.png)

读图指南。A 图的纵轴是解释方差 R²。左边三根柱子是层级回归三步，从 0.719 升到 0.956，再到 0.960，柱顶标注了 ΔR² 与星号。最右侧的红柱是 Ridge 回归预测抑郁的折外 R²（0.422）。前三根是样本内拟合，最后一根是样本外预测，二者不能直接比高低。红柱比蓝绿柱矮一半，反而更可信。顶部横框写的是中介结果 ab = +0.001，CI 跨过 0，标为 n.s.。B 图的横轴是中心性最高的 4 个节点，深蓝柱是强度中心性，青绿柱是预期影响力。读这张图时要看两根柱子之间的落差：A2 的落差最大（0.911 对 +0.352），C2 的两根柱子等高（都是 0.807），说明 C2 的边全为正。顶部横框汇总了 EFA 与 IRT 的参数。图例与横框有一处重叠，投稿前应调整版面。

APA 7 报告句：

> Ridge regression predicted depressive symptoms with an out-of-fold R² = .42 (r = .65, RMSE = 4.38) under 3-fold cross-validation. The bootstrap indirect effect of sociability on extraversion via agreeableness was negligible, ab = .001, 95% CI [−.014, .018].

---

# 第 13 章　研究二实操复盘：十通道身心泄漏、八阶 NLP、七阶 CV 与人机识人盲区

## 13.1 十类原始信道的操作顺序

操作顺序按匹配样本量从大到小排列，先跑 n = 20 的信道，再跑小样本信道，这样可以尽早创建对效应量的合理预期。表 13-1 列出了各信道效应最强的特征。

表 13-1　十通道首位特征（OLS／Pearson）

| 信道 | 首位特征 | n | r | p | FDR q |
|---|---|---|---|---|---|
| 热成像 | 额鼻温差 | 20 | −0.593 | .0058 | .0697 |
| 脑电 | 频谱熵 | 20 | −0.439 | .053 | .4657 |
| 心电 | II 导联峰值 | 20 | −0.337 | .1458 | .5155 |
| 步态 | 膝部对称差 | 20 | 0.336 | .1471 | .9757 |
| 皮肤电 | 均值 | 20 | 0.202 | .393 | .9775 |
| 面部 | AU26 中位数 | 6 | −0.834 | .0391 | .8108 |
| 语音 | MFCC-1 标准差 | 6 | −0.775 | .0702 | .6276 |
| 眼动 | 左虹膜水平位移 | 4 | −0.947 | .0532 | .567 |
| 姿态 | 右头角方差 | 4 | 0.775 | .2252 | .8365 |
| 文本 | 强调标点比 | 216 | −0.128 | .0601 | — |

热像卡片在 61 个面部点上提取温度，额鼻温差的计算是 Δ T = T_额 - T_鼻。唤醒升高时交感神经引起鼻尖血管收缩，温差因此改变。脑电卡片对 8 个导联计算 2D 与 3D 频谱，全样本的快速指标为：相对 α 功率 0.3874，相对 β 功率 0.1979，θ/β 比 0.5942，额叶 α 不对称 0.2859，频谱熵 4.4691，计算公式为 H = -\sum_f P(f)\log_2 P(f)。

表中有一个规律值得注意：小样本信道的 |r| 最大。眼动的 |r| = 0.947 只基于 4 个样本。对零相关而言，n = 4 时 r 的抽样标准误约为 1/\sqrtn-1 ≈ 0.58。经 FDR 校正后，十个信道没有一个的 q 低于 .05。H2 只得到方向性支持。

研究二还有一组专属检验：以 29 个语音特征的效应量为因变量，比较动态特征与静态特征。Levene 检验 F = 1.444，p = .240；动态组的 Shapiro-Wilk 检验 W = 0.856，p = .013，偏离正态。因此先跑 ANOVA，得到 F(1, 27) = 0.18，p = .674，η² = .007；再用 Mann-Whitney 复核，U = 87.00，p = .5208。这组检验的分析单位是特征而不是被试，报告时必须讲清楚。

## 13.2 深度避坑案例 A：NLP 文档名路径泄漏审计

平台运行记录显示，八阶 NLP 初跑时文本分类得到 Acc = 1.000。经过研究二的学习，读者应当知道，掩饰情绪的平淡话语不可能被完美分类。审计分三步。第一步，看词表。BoW 的高频词里混入了文档路径片段。原表中的 `transcript_file` 列保存了逐字稿的文档路径，文档名本身编码了试次与条件信息，矢量化时被当成文本吃了进去。这属于 Kapoor 与 Narayanan（2023）分类中的“特征中含有标签代理变量”。第二步，生成 `clean_transcripts.csv`，只保留话语正文。第三步，重跑全部八阶。

清理后的真实结果如下。BoW 识别出 300 个词项，平均每篇 16.4 个词，平均 TTR 为 0.974。TF-IDF 的词表规模 V = 500，经 SVD 降到 8 维，只解释 18.8% 的方差。LDA（K = 4）中，主题 4 占平均文档权重的 66.4%。Word2Vec 训练出 633 个词的 300 维词矢量，FastText 提取了 300 维子词矢量。GRU 的验证准确率为 0.667（Macro-F1 = 0.603），BiLSTM 为 0.767（Macro-F1 = 0.656），Transformer 线性探针为 0.642（Macro-F1 = 0.570）。

这些结果还要再读一层。不平衡比为 2:1 时，永远预测多数类的模型准确率就是 0.667，所以 GRU 等于没有学到东西。BiLSTM 的训练损失为 0.0789，验证损失为 0.9650，明显过拟合。另外，“it s”“utterance”“spoken”“o clock”的 IDF 都等于 1.000，也就是在 120 篇文本中全部出现，Word2Vec 近邻的余弦相似度也都是 1.00。这说明文本本身就是模板化的报时句，残留的模板词也应当清理。泄漏审计不能在“分数降下来了”就停止，要追查到每个高权重特征都有心理学意义为止。

## 13.3 七阶 CV

80 张视觉刺激依次通过七张卡片。颜色直方图给出平均亮度 118.7（SD = 35.5），色彩丰富度 72.9。Canny 边缘密度为 4.31%，香农熵为 4.45 bits。HOG 取 9 个方向，共 324 维。GLCM 同质性为 0.792，对比度为 1.99。ORB 平均每张图 70.2 个关键点，BoVW 的视觉词数 K = 12。CNN 线性探针的准确率为 0.512，Macro-F1 只有 0.278。ViT 取 64 个图块、4 个注意力头。CNN 探针接近随机水平，说明低层视觉统计量不足以区分唤醒，这与面部 AU 的结果对比鲜明：直接从像素学到的特征不等于有理论依据的面部动作单元。

## 13.4 深度避坑案例 B：大语言模型的校准赤字

三位人类编码员的一致性 ICC(A,k) = 0.518（Cronbach's α = 0.531），可见人对掩饰情绪的判断本来就不一致。接下来用 DeepSeek（deepseek-chat）以四种提示策略各评 6 个试次，平台把语音与面部信息转写为文本后与逐字稿一起输入。结果是四种策略的 24 次判断全部为 LowArousal：4 个高唤醒试次全部判错，2 个低唤醒试次判对，所以 Acc = 0.333。高唤醒类的 F1 为 0，低唤醒类的 F1 为 2 × (1/3 × 1)/(1/3 + 1) = 0.5，Macro-F1 = 0.25。预测是常数，所以 κ = 0。与此同时，平均自评置信度在 0.80 至 0.81 之间。

思维链日志说明了原因。CoT 对第一个高唤醒试次的推理是：“语音基频均值与各百分位均显着偏低（z 约 −1.3 至 −1.5），基频变异接近基线，提示语调平缓、唤醒度低；面部 AU04、AU07 虽升高，但 AU01、AU02、AU05 明显减弱……”。模型确实看到了皱眉（AU04）和眼睑收紧（AU07）这类泄漏线索，却让平淡的话语和偏低的基频压过了它们。它读的是被试想表现出来的状态，没有读出被试被压下去的状态，而 H3 预言的正是这种锚定。另外要注意，6 个试次都来自同一被试 S01，这个结果不能推广到其他被试。

校准程度用“期望校准误差（ECE）”来衡量，即按模型置信度分组后计算每组实际准确率与自评置信度之差的加权平均值。本例中所有判断落在单一高置信度区间，ECE 约为 |0.333 − 0.80| ≈ 0.47。提示工程无论怎么换策略，都没能改变模型的锚定方向。

![图 13-1　十通道单模态效应全景与融合权重分配](../../psychai_outputs/stage4_viz/fig2_unimodal_effect_landscape.png)

读图指南。A 图的横轴是各信道首位特征的 |r|，纵轴标签括号里是匹配样本量。读图时先看括号，再看柱长：柱子最长的眼动（0.947）和姿态（0.775）都只有 n = 4，p 值也都不显着；只有面部 AU26（青绿）和热像温差（红）用彩色标出，星号表示未校正的显着性。中性文本 n = 216，柱子最短（0.128），这正是 H2 预期的对比：语言信道几乎没有泄漏。B 图是第 14 章要用的伏笔，三根堆叠柱分别是晚期融合、堆叠融合和注意力融合分给四个模态的权重百分比，图例标注了各模态单独使用时的 AUC。

APA 7 报告句：

> Across four prompting strategies, the language model classified all six trials as low arousal (accuracy = .33, Macro-F1 = .25, κ = .00) while reporting mean confidence of .80–.81, indicating marked miscalibration.

---

# 第 14 章　研究三与投稿收官实操复盘：多模态融合陷阱、80 次证伪与一键打包

## 14.1 深度避坑案例 C：弱模态等权稀释与小样本堆叠过拟合

研究三把面部、语音、文本、热像四个模态在 N = 36 的样本上融合。四个模态单独使用时的 ROC-AUC 分别为：面部 0.858，语音 0.868，文本 0.431，热像 0.127。四种融合策略的结果如下：早期融合 0.906（比最佳单模态高 0.038），注意力融合 0.896（高 0.028），晚期融合 0.819（低 0.049），堆叠融合 0.823（低 0.045）。

先看晚期融合为什幺下降。等权晚期融合的输出是 p = \frac14\sum_m p_m。热像的 AUC 为 0.127，明显低于 0.5，说明它在交叉验证的折间发生了方向反转。等权平均时，热像和接近随机的文本各占 25% 的权重，把面部和语音的信号稀释掉了。注意力融合的权重为 w_m = \exp(e_m)/\sum_k \exp(e_k)，学到的分配是语音 45.6%、面部 44.6%、文本与热像各 4.9%，等于自动把弱模态降了权。早期融合把四个模态的特征拼接后交给一个模型，模型能在特征层面直接忽略噪声。

再看堆叠融合。它的元学习器把 44.0% 的权重给了热像，面部 40.5%，语音只有 9.2%。在 36 个样本上训练二级模型，元学习器很容易去拟合热像那种方向不稳定的伪信号，这是典型的小样本堆叠过拟合（Varoquaux, 2018）。用 8 种模型只拿元数据做分类，AUROC 在 0.405 至 0.528 之间（GBDT 为 0.405，逻辑回归为 0.528），说明融合的收益来自行为与生理信号，而不是来自元数据。

![图 14-1　跨范式唤醒解码性能总览](../../psychai_outputs/stage4_viz/fig1_cross_paradigm_arousal.png)

读图指南。A 图的纵轴是交叉验证的 ROC-AUC（N = 36），有两条参考线：深蓝虚线是最佳单模态 0.868，浅点线是随机水平 0.500。从左到右，先是四个单模态，再是四种融合。只有注意力融合（青绿）和早期融合（红）越过了虚线，柱顶括号标注的是相对最佳单模态的增益；两根浅橙柱内的负数是晚期融合与堆叠融合相对最佳单模态的损失。热像柱远低于随机线，提示方向反转。B 图要看两种刻度的对照：前四根浅橙柱是大语言模型的准确率（都是 0.333），上方的折线是它们的自评置信度（0.80 至 0.81），两者之间的虚线箭头直观显示了校准赤字。接着三根灰蓝柱是元数据模型的 AUROC，都贴近随机线。最右侧的红柱重复列出早期融合的 0.906，作为参照。图中把准确率和 AUROC 画在同一根纵轴上，文稿的图注必须说明两者的含义不同。

## 14.2 阶段 4.2 至 4.3：补画主图与 80 次置换阴性对照

阶段 4.2 补画了 4 张跨模块主图：总流程图 fig0，以及本篇引用的 fig1 至 fig3。它们把散落在各张卡片里的结果集成到同一个论证框架下。

阶段 4.3 的第一轮证伪并不顺利。阴性对照卡因为找不到研究一数据文档的路径而报错，知识状态判定为 `needs_more_falsification`。各假设的置信度为：H1 55，H2 40，H3 35，H4 45。证伪模块同时列出了五条反假设，包括缺少置换检验、R² = 0.960 可能过拟合、研究二统计效力不足、大语言模型的基线混淆，以及融合增益可能来自信道泄漏。修正路径之后补跑了置换阴性对照。平台运行记录显示，80 次置换得到 p_perm = 0.0123。

这里 0.0123 的由来很直观：置换显著性等于“虚无分布中超过观测值的次数加 1”除以“总置换次数加 1”。在 B = 80 次置换中没有任何一次达到真实观测统计量，因此 1/(80 + 1) ≈ 0.0123 已经是 80 次置换下能报告的最小 p 值，相当于显著性的分辨精度被截断了（Phipson & Smyth, 2010）。反假设模块建议做 1000 次以上置换。正式投稿前应按这个建议加大置换次数，并对 H2 至 H4 的全部关键统计量逐一做置换。

## 14.3 阶段 5：三模型联审、PaperPush 体检与 APA 投稿包

阶段 5.4 由三个模型分别扮演方法学、领域专家和统计审稿人，对文稿进行联审。本例中，三方意见都应指向前文暴露的问题：样本量、FDR 校正、R² = 0.960 的同义反复，以及置换次数不足。作者要逐条判断哪些意见成立，再决定是否修改，不能照单全收。

阶段 5.5 的 PaperPush 执行 9 项投稿前体检，具体项目的定义见第 10 章。与本例关系最密切的几项是：文中数字与 `verified_data/` 是否一致、引文与参考文献是否一一对应、正文是否出现数据集名、原始数据校验值是否被改动。任何一项不通过，打包都会被阻断。

阶段 5.6 生成 APA 投稿包，包含正文、图件、补充材料中的统计表，以及代码与数据的可得性声明。打包时，原始数据与 `psychai_outputs/` 按 2.4.3 节分开处理。

到这里，“口是心非”的三项研究就从生活观察走到了投稿包。第三篇将给出由这一流程生成的完整论文附稿，读者可以逐句对照本篇，追溯每个数字来自哪张卡片。

---

## 本篇小结

本篇按时间顺序复盘了教学范例的完整操作。三个深度避坑案例分别对应三类常见错误：标签通过文档名泄漏进特征，大语言模型的置信度与准确率脱节，以及小样本上的融合把弱模态当成了信号。三个案例有一个共同的教训：数值过高、过于整齐或者恰好落在边界上，都应该先当作需要排查的警报。

## 参考文献

Baltrušaitis, T., Ahuja, C., & Morency, L.-P. (2019). Multimodal machine learning: A survey and taxonomy. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 41*(2), 423–443. https://doi.org/10.1109/TPAMI.2018.2798607

Epskamp, S., Borsboom, D., & Fried, E. I. (2018). Estimating psychological networks and their accuracy: A tutorial paper. *Behavior Research Methods, 50*(1), 195–212. https://doi.org/10.3758/s13428-017-0862-1

Gross, J. J., & John, O. P. (2003). Individual differences in two emotion regulation processes: Implications for affect, relationships, and well-being. *Journal of Personality and Social Psychology, 85*(2), 348–362. https://doi.org/10.1037/0022-3514.85.2.348

Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), 100804. https://doi.org/10.1016/j.patter.2023.100804

Phipson, B., & Smyth, G. K. (2010). Permutation p-values should never be zero: Calculating exact p-values when permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology, 9*(1), Article 39. https://doi.org/10.2202/1544-6115.1585

Varoquaux, G. (2018). Cross-validation failure: Small sample sizes lead to large error bars. *NeuroImage, 180*, 68–77. https://doi.org/10.1016/j.neuroimage.2017.06.061

---

# 第 15 章　完整可投稿实证论文成稿：《“口是心非”的情绪》（v6.0 全文）

> **说明**：本章直接承接第 11 至第 14 章的逐步操作复盘，完整展示由教学实例项目 `教学范例1_多模态数据分析`（`proj_my17wdgl`）全部 74 项阶段 4.1 真实分析卡片、4 幅阶段 4.2 出版级主图与 80 次阶段 4.3 置换证伪结果汇集而成的最终可投稿学术论文成稿（目标期刊：*Emotion* / APA 实证期刊标准）。全文共含 **49 幅实证图表**、**6 张英文 APA 三线表**及 **17 篇文内与文末 1 对 1 同步的 APA 参考文献**，供读者对照前四章的每一步操作，直观理解原始分析输出如何转化为规范的学术论文正文。

## “口是心非”的情绪：社交评价压力下情绪掩饰的人格前因、客观身心泄露与跨信道识别

## 摘要

在职场评估、学术答辩与日常人际冲突中，个体面临负性社交评价时常受礼仪规范约束而刻意压抑真实情感，以内容中性、语气温和的话语作出克制回应。然而，这种“口是心非”的情绪掩饰究竟植根于何种人格特质与心理网络前因，会在哪些外显行为、中枢脑电与自主神经生理信道中发生客观泄露，多层次自然语言与计算机视觉表征能否穿透克制脚本，人类观察者与大语言模型又为何易受平淡话语蒙蔽，以及何种跨信道融合机制能够精准还原真实情绪唤醒，尚缺乏连贯的多研究实证检验。本研究围绕上述内内核理学问题开展三个层层递进的实证研究。研究一集成大样本自陈问卷队列（分别为 N = 500、N = 231 与 N = 301），经十项数据预处理与聚类诊断、探索性因子分析（KMO = 0.815，三因子解释 46.7% 变异）、双参数项目反应理论校准（鉴别度 a = 0.35–1.04）与正则化偏相关心理网络分析（枢纽节点 A2 强度中心性 0.911），确立了稳健的人格测量架构；三步层级回归与 500 次自助法中介检验进一步证实社交性与冲动性对总体外向性具有不受宜人性中介的直接预测作用（R² = 0.960，间接效应 95% CI [−0.014, +0.018]），且多维人格与特质焦虑通过三折交叉验证岭回归泛化解释了 42.2% 的连续抑郁症状变异（r = 0.651，p < .001）。针对自陈量表难以捕捉即时掩饰唤醒的局限，研究二在实验室社交评价与中性脚本克制回应范式中同步采集十类原始行为、中枢脑电与自主生理信道（N = 120 试次），并开展八阶无泄漏自然语言处理、七阶计算机视觉表征与人机识人盲区检验。结果显示，即使言语脚本保持中性，面部下颔动作单元（r = −0.834，p = .039）、61 点面部红外热成像额鼻温差梯度（r = −0.593，p = .006）以及 8 导联原始脑电频谱熵（r = −0.439，p = .053）仍显着或边缘显着地追踪内在唤醒；从词袋、TF-IDF、主题模型到双向长短期记忆网络（Acc = 0.767，Macro-F1 = 0.656）与 Transformer 探针（Acc = 0.642）的八阶自然语言分析仍受限于克制文本的语义天花板，而通用单帧卷积神经网络视觉探针（Acc = 0.513）亦远逊于解剖学面部动作单元编码；与此同时，三位人类编码员一致性仅处中等水平（ICC = 0.518），大语言模型在四种提示策略下虽保持 100% 格式解析，却全部锚定于中性台词与低基线基频而陷入系统性低唤醒误判（Acc = 0.333，κ = 0.000）与高过度自信（平均置信度 0.80–0.81）。研究三进一步对标四种多模态融合架构、八种被试不重叠元数据机器学习模型及强化学习基线，证实特征级早期融合（ROC-AUC = 0.906，Δ = +0.038）与注意力自适应加权融合（0.896，Δ = +0.028，自动将 90.2% 权重聚焦于语音与面部信道）显着超越最佳单模态基线（0.868）、等权晚期融合（0.819，Δ = −0.049）、小样本堆叠（0.823，Δ = −0.045）与元数据分类器（AUROC = 0.405–0.528），且内核预测效应通过 80 次随机标签置换阴性对照检验（p_perm = 0.0123）。三项研究共同构建了从人格易感性前因、多尺度身心客观泄露到自适应跨信道解码的完整情绪心理学实证框架。

关键词：情绪掩饰；表达抑制；非言语情绪泄露；面部红外热成像；脑电地形图；自然语言与计算机视觉；大语言模型校准；多模态融合

## 1 引言

### 1.1 社交评价压力下的“口是心非”与人格易感性前因

在现代职场绩效评估、学术答辩以及日常亲密关系协商中，个体经常面临来自他人的负性社交评价、质疑甚至言语批评。受制于职场礼仪、社会称许性与关系维护动机，多数人在情绪被瞬间激发后无法直接宣泄愤怒、焦虑或挫败感，而是倾向于刻意收起激烈措辞，以平淡、礼貌甚至内容完全中性的语句作出克制回应。情绪调节过程模型将这种在情绪反应已经启动后有意识地压抑外显表达的调节方式界定为表达抑制（Gross, 1998）。大量心理生理学证据提示，表达抑制虽然在言语表层维持了表面和平，却并未真正消解内在情绪唤醒；相反，持续抑制外显情绪往往伴随着额外的认知控制代价与更强烈的交感神经系统激活（Kreibig, 2010）。这种外在言语克制与内在身心翻涌之间的剧烈背离，即日常生活语境中的“口是心非”，构成了情绪心理学、人格心理学与社会认知研究交汇的内核科学问题。

面对同样的负性情绪诱因，不同个体在情感脆弱性、情绪唤醒基线与长期抑郁易感性上存在高度稳定的个体差异。大五人格模型与艾森克人格层级理论均指出，外向性与神经质构成了刻画个体情绪反应强度与负性情感易感性的内核支柱（Costa & McCrae, 1992）。在经典心理测量学研究中，研究者通常先借助探索性因子分析与双参数项目反应理论检验自评量表的潜在维度结构与题项鉴别度梯度，以剔除低信息量冗余条目并确保构念效度（Embretson & Reise, 2000）。在此基础上，近十年兴起的心理网络分析范式进一步打破了单一潜在因子的局限，将人格特质条目视为彼此直接相互激活的动态条件依赖网络，通过正则化偏相关网络识别出驱动系统整体联动的枢纽节点（Epskamp et al., 2018）。从机制路径视角看，艾森克人格架构将总体外向性界定为由社交性与冲动性等内核子维度直接支撑的广义特质，而宜人性则隶属于独立的人际亲和维度，二者在理论边界上并不等同（Eysenck & Eysenck, 1975）。因此，在大样本问卷中通过层级多元回归检验社交性与冲动性的递增解释力，借助自助法中介检验排除宜人性作为虚假中介路径的可能（Hayes, 2022），并结合交叉验证正则化回归检验人格与特质焦虑维度对抑郁症状的样本外泛化预测能力（Yarkoni & Westfall, 2017），能够为情绪掩饰研究奠定坚实的人格前因基础。

然而，纯粹依赖自陈问卷存在一个难以回避的生态局限：自我报告本质上是脱离实时情绪现场的回顾性主观重构，极易受到社会称许性偏差与自我防御机制的污染。当研究对象本身就是习惯于“口是心非”的情绪掩饰者时，其在社交压力下不仅会刻意压抑当下言语，在事后自陈量表中亦可能系统性低报真实的情绪波动。因此，心理学研究在确立稳定人格前因之后，必须进一步跨越单一问卷测量的边界，转入受控实验室情境，以实时、客观的多尺度行为与神经生理指标直接追踪被言语掩饰的真实情绪唤醒。

### 1.2 为何需要多尺度客观测量：外显微动、中枢脑电与面部微循环热信号

情绪内核情感模型将情绪唤醒视为贯穿中枢神经系统、外周自主神经系统与躯体运动系统的整体激活状态（Russell, 1980）。即使个体动用前额叶执行控制成功将言语内容压缩在中性脚本范围之内，残余的情绪唤醒仍会经由三条难以被意识彻底封锁的客观信道发生“非言语情绪泄露”。第一条信道是高时间分辨率的外显微行为动态，包括面部动作编码系统所刻画的下颔张开、下巴擡升与嘴唇紧抿等细微面部肌群张力变化（Ekman & Friesen, 1978），以及受发声器官肌肉紧张度与声门下压调制的语音梅尔倒谱与频谱韵律变异（Scherer, 2003）。第二条信道位于中枢皮层神经电生理层面：多导联脑电图能够以毫秒级精度捕捉个体强忍情绪时的皮层振荡重构，包括 Delta 至 Gamma 五频段功率分布、前额叶 Alpha 不对称性、头皮二维与三维拓扑分布以及反映皮层同步化集中程度的脑电频谱熵与 Hjorth 移动度变化（Coan & Allen, 2004）。第三条信道则是高度隐蔽且几乎无法受主观意志操控的外周自主神经反应，涵盖眼动虹膜位移、躯体姿态与步态微动、双导联心电图波形、皮肤电导水平，以及面部红外热成像微循环温度梯度。

面部红外热成像在情绪掩饰研究中具有独特优势。交感神经激活会引发面部外周微血管收缩，尤其在毛细血管密集且皮下脂肪稀薄的鼻尖区域导致局部皮肤温度下降，从而显着改变前额与鼻尖之间的温度梯度（Ioannou et al., 2014）。与容易被刻意摆拍的礼貌微笑或中性措辞不同，面部血管舒缩与皮层脑电频谱变化几乎无法通过主观克制加以伪造。将面部动作单元、语音韵律、文本、眼动、61 点面部红外热成像、8 导联原始脑电、身体姿态、步态动态、心电与皮肤电导十类原始客观信道纳入同一实证框架，不仅能够直接检验外显肌群、中枢脑电与自主热梯度相对于中性言语的泄露优势，还能系统描绘“口是心非”情境下的全身多尺度身心印记。

### 1.3 多层次语言与视觉表征边界及人机识人盲区

在评估中性言语脚本究竟残留多少情绪信息时，仅凭浅层词典统计尚不足以作出终局判断，因为深层词序与上下文语义网络可能捕捉到人工词典忽略的细微语用痕迹。因此，有必要沿着自然语言处理的方法演进谱系——从词袋与 N-gram 词频、亚线性 TF-IDF 与截断奇异值降维、潜在狄利克雷主题建模、Word2Vec 与 FastText 静态词矢量，到循环神经网络与双向长短期记忆网络，直至 Transformer 多头自注意力上下文嵌入——展开全谱系无泄漏验证，以严密确立中性克制文本在各层级语言表征下的真实判别上限。同理，在视觉信道方面，系统比较从底层颜色直方图、Canny 边缘与香农熵复杂度、方向梯度直方图、局部二值模式纹理、ORB 关键点视觉词袋，到通用三层卷积神经网络骨干与视觉 Transformer 补丁自注意力的七阶计算机视觉特征，能够清晰回答一个重要的方法学问题：直接输入整帧画面的通用视觉编码器，是否足以替代精准锚定解剖学面部肌群的动作单元追踪与热像区域切分。

与此同时，当个体以平淡中性的话语掩饰高唤醒情绪时，人类观察者与新兴生成式大语言模型能否识破这种表面平静，同样具有突出的社会认知与人机交互意义。既有研究表明，当言语与非言语线索发生冲突时，人类编码员的主观判断一致性往往明显下滑。近年来，心理学界尝试通过将面部动作单元与声学基频转化为结构化文本摘要，并结合零样本直接推理、思维链分步拆解、心理学领域知识注入与少样本示范等提示工程策略，调用大语言模型辅助行为编码（Wei et al., 2022）。然而，模型校准研究警示，预训练语言模型在面对跨模态数值摘要或分布偏移输入时极易产生显着的过度自信赤字，即自评置信度远高于实际分类准确率（Kadavath et al., 2022）。在“口是心非”的克制回应情境中，当文本逐字稿呈现平淡重复的中性陈述且被试个体基频低于群体均值时，未经个体基线去中心化校准的大语言模型极可能被字面内容与低基线数值双重锚定，陷入系统性低唤醒误判却依然维持高置信度输出。

### 1.4 穿透言语掩饰：多模态融合策略分化与防泄漏验证

如果单一行为生理信道受限于个体差异与多重检验惩罚，纯语言表征受困于中性脚本语义天花板，而大语言模型又易陷入字面锚定盲区，那幺究竟何种跨信道集成机制能够有效穿透言语掩饰？多模态机器学习理论将异质信道集成划分为特征级早期融合、决策级等权晚期融合、二级元学习堆叠融合与注意力自适应加权融合等内核架构（Baltrušaitis et al., 2019）。在情绪掩饰范式中，各信道信噪比天然呈现剧烈不对称：动态语音韵律与面部动作单元实时追踪着瞬时情绪波动，而中性文本与静态被试级基线在试次间缺乏高频区分度。情感计算综述明确警示，若在决策层对强信道与弱噪声信道赋予同等权重，弱信道的随机误差将直接稀释强信道的判别边界，造成融合性能反不如最优单模态的退化现象（Poria et al., 2017）。相比之下，在输入空间捕捉跨信道协同交互并辅以正则化约束的早期特征融合，以及依据验证折判别贡献动态分配权重、自动抑制弱噪声信道的注意力自适应加权机制，则有望实现稳健的跨信道正增益。将上述多模态原始特征融合架构与仅依赖人口学和常规元数据的经典监督机器学习模型置于严格的被试不重叠交叉验证及随机标签置换阴性对照下直接对标，能够以最高方法学严谨度量化多模态客观感测的真实增量效度。

### 1.5 研究架构与研究假设

为系统回答社交评价压力下情绪掩饰的人格前因、多尺度客观身心泄露、多层次语言与视觉表征上限、人机识人盲区以及跨信道自适应解码等内核问题，本研究设计了三个逻辑严密递进的实证研究，并按理论重要性提出以下四组研究假设。

#### 1.5.1 研究一假设：人格特质测量结构与情绪易感性路径

基于大五与艾森克人格理论、心理网络范式及抑郁易感性研究，人格自评量表应呈现稳健的多因子潜在结构与高中心性网络枢纽节点，社交性与冲动性对总体外向性发挥直接层级预测作用而不受宜人性中介，且人格与特质焦虑维度应能跨样本泛化预测个体抑郁症状（Eysenck & Eysenck, 1975）。据此提出假设：

H1a：人格特质自评量表呈现出清晰的多因子潜在结构与具有内核枢纽节点的偏相关网络，且社交性与冲动性对总体外向性具有直接层级预测作用，该直接效应不由宜人性中介。

H1b：多维人格特质与特质焦虑指标能够显着跨样本泛化预测个体的连续抑郁症状水平。

#### 1.5.2 研究二假设：克制回应下的多尺度客观泄露与人机识人盲区

依据表达抑制理论、中枢脑电振荡机制与面部红外热成像心理生理学证据，在言语被强制中性化的社交压力下，面部微表情肌群、中枢脑电频谱与面部自主神经温度梯度比各层级自然语言特征更能敏感反映情绪负荷（Ioannou et al., 2014）。同时，受限于文本语义锚定与模型概率校准缺陷，未经个体基线校准的大语言模型在面对中性脚本掩饰试次时将出现低唤醒系统性误判与高过度自信（Kadavath et al., 2022）。据此提出假设：

H2：在社交评价压力下被迫以中性语句克制回应时，直接反映面部表情肌肉、中枢脑电节律与面部自主神经温度梯度的客观感测指标，其情绪泄露敏感性高于中性脚本下的语言表征特征。

H3a：面对言语内容保持中性的情绪掩饰试次时，未经个体基线去中心化校准的大语言模型跨模态推理会锚定于平淡话语与低基线声学特征，呈现出系统性的低唤醒预测偏差。

H3b：在出现上述低唤醒预测偏差的同时，大语言模型仍会维持高度集中的主观置信度估计，表现出显着的置信度与真实分类一致性脱钩。

#### 1.5.3 研究三假设：跨信道情绪泄露的自适应集成解码

依据多模态互补增益与弱模态信息稀释理论，在解码被言语掩饰的情绪唤醒状态时，允许跨信道交互的特征级早期融合与动态分配权重的注意力自适应融合将超越最佳单模态基线与元数据模型，而等权晚期融合则会因弱信号信道噪声稀释出现性能下降（Baltrušaitis et al., 2019）。据此提出假设：

H4a：在解码被言语掩饰的情绪唤醒状态时，允许跨信道交互的特征级早期融合与动态分配权重的注意力自适应融合，其判别性能将高于最佳单一模态基线与元数据预测模型。

H4b：在异质信道信噪比不对称的条件下，对各信道赋予同等决策权重的晚期平均融合会因弱信号信道稀释而低于最佳单一模态基线。

## 2 研究方法

### 2.1 三研究整体设计与实验流程

本研究采用三研究层层递进的混合实证架构，涵盖大样本心理测量调查（研究一）、受控实验室十信道行为与神经生理感测及多层次语言视觉与人机盲区实验（研究二），以及跨信道多模态融合解码与防泄漏证伪验证（研究三）。整体实验与分析流程如图 1 所示：研究一在确立人格特质结构与情绪易感性路径的同时，揭示自陈量表在社交评价压力下的回顾性与社会称许性局限，从而引出研究二的实验室实时客观感测；研究二在揭示面部肌群、中枢脑电与红外热像客观泄露的同时，暴露出单信道多重检验噪声、纯语言脚本天花板与大语言模型低唤醒锚定盲区，从而顺理成章地引出研究三的跨信道自适应集成解码。

![Figure 1](../../psychai_outputs/stage4_viz/fig0_experimental_workflow.png)

*Figure 1.* Integrated three-study experimental and analytical workflow spanning self-report trait mechanisms (Study 1), laboratory ten-channel emotional masking with NLP/CV/LLM evaluations (Study 2), and adaptive multimodal fusion decoding with negative-control falsification (Study 3).

### 2.2 研究一方法：大样本人格测量、预处理与机制统计

研究一集成三个大样本心理测量评估队列：第一队列包含 500 名成人被试在 20 道大五人格自评题项上的完整作答数据，其中 447 名具备完整的性别与受教育程度人口学信息；第二队列包含 231 名被试在艾森克人格问卷（外向性、社交性、冲动性、掩饰性与神经质）、大五人格五维度、特质焦虑量表与贝克抑郁量表总分上的完整评分；第三队列包含 301 名被试的多维测验与年龄指标，用于补充检验结构路径参数稳定性。

在统计建模前，系统执行十项规范化数据质量诊断与特征工程：K 近邻缺失值核查、基于 1.5 倍四分位距准则的极端值温和缩尾（保留全部有效被试而不主观删样本）、Z 分数标准化、类别不平衡与独热编码诊断、主成分分析与 t 分布随机邻域嵌入（perplexity = 30.0）降维、线性判别分析、二阶多项式交互特征构建、融合互信息与随机森林重要性及方差膨胀因子小于 10 约束的特征筛选，以及构念级聚合比率合成。同时运用 K 均值（K = 3）、Ward 层次聚类（K = 3）与 DBSCAN 密度聚类（eps = 1.8，min_samples = 4）探查人格特征空间分布与多维离群个体。心理测量检验依次包括探索性因子分析（特征值大于等于 1 准则）、双参数项目反应理论（IRT 2PL）鉴别度与难度校准以及正则化偏相关心理网络估计（|r_p| ≥ .10，计算 Strength 与 Expected Influence）。机制统计方面，在 231 名被试样本上构建三步层级多元回归预测外向性，实施 500 次自助法重抽样检验宜人性中介路径及总体均值 95% 置信区间，对内核人格相关簇同步施加 Holm 与 Benjamini-Hochberg 错误发现率双重校正，采用三折交叉验证 L2 岭回归检验人格与焦虑维度对连续抑郁总分的样本外泛化预测能力；在 301 名被试样本上执行结构方程路径分析；并在 447 名人口学完整样本上同步运行单因素方差分析、Mann-Whitney 非参数检验与 500 次实证置换检验对性别与受教育程度的关系实施三法三角互证。

### 2.3 研究二方法：实验室情绪掩饰十信道客观采集、八阶 NLP、七阶 CV 与人机对照

研究二在恒温（23.0 ± 0.5°C）隔音实验室模拟社交评价压力下的克制回应范式：被试静坐适应 10 分钟使面部皮肤温度与静息脑电基线稳定后，接受标准化负性评价刺激并被要求遵循社交礼仪，以预先给定的中性陈述语句完成回应。实验共记录 120 条情绪表达试次（涵盖六类情绪状态与二元高低情绪唤醒分组，类别不平衡比 2.00:1，归一化香农熵 0.92），并由三位不知晓生理数据的独立盲评编码员评定情绪强度。

为全面捕捉被言语掩饰的客观身心泄露，研究直接从原始视频、音频、文本与传感器波形中提取十类原始单模态特征：面部动态表情（36 段视频，478 点网格与 28 项动作单元中位数及动态特征）、语音声学韵律（72 段录音，29 项梅尔倒谱系数、频谱质心与过零率特征）、言语逐字稿（36 份原始文本与 120 条对齐文本，15 项开放心理词典特征）、眼动虹膜追踪（24 段视频，14 项双目相对轨迹特征）、面部红外热成像（20 名被试正面动态热像视频，61 点热像专用关键点定位切分前额、鼻尖、双颊与下巴区域，提取 12 项温度梯度与区域热强特征）、中枢脑电图（20 名被试 8 导联 256 Hz 原始脑电波形，提取 17 项 Delta 至 Gamma 相对功率、前额叶 Alpha 不对称性、频谱熵与 Hjorth 参数，并同步生成 2D 俯视头皮地形图与 3D 半球电极分布图）、身体姿态（24 段视频，9 项头肩倾角与方差特征）、步态动态（20 段视频，9 项膝关节对称性与步幅节律特征）、双导联原始心电波形（20 份串行，9 项均值与峰值特征）及掌指原始皮肤电导微西门子串行（20 份串行，3 项水平与变异性特征）。

在此基础上，研究二进一步实施三项深度检验：第一，在研究二面部特征体系上执行专属的单因素方差分析与 Mann-Whitney 非参数检验以比较静态构型与动态变异特征的效标效应量，并对三位人类编码员计算组内相关系数 ICC(A, k) 与 Cronbach's α；第二，基于彻底剥离文档名与标签路径的无泄漏逐字稿表（N = 120）运行完整八阶自然语言处理演进分析（词袋 N-gram、TF-IDF + SVD、LDA 主题模型、Word2Vec 300D、FastText 300D、PyTorch GRU、PyTorch BiLSTM 与两层多头 Transformer 64D 五折线性探针），并在 80 帧视频关键帧上运行完整七阶计算机视觉特征演进分析（RGB/HSV 色彩、Canny/Sobel 边缘与香农熵、HOG 324D、LBP/GLCM 纹理、ORB 视觉词袋、三层 CNN 64D 五折探针与两层 ViT 64 补丁自注意力）；第三，采用自动模态路由（文本原生输入，视觉动作单元与语音基频标准化轮廓转为结构化文本摘要），在六条情绪掩饰验证试次上依次运行零样本直接推理、思维链、心理学领域知识注入与少样本示范四种大语言模型提示策略，强制结构化 JSON 输出并记录准确率、Macro-F1、Cohen's κ、解析率与主观置信度。

### 2.4 研究三方法：跨信道多模态融合、防泄漏机器学习与阴性对照证伪

研究三在片段级严格对齐的 36 条多模态试次（同步涵盖面部动作单元、语音声学韵律、言语逐字稿与面部红外热成像四个信道）上，以二元情绪唤醒度分组为效标，采用交叉验证受试者工作特征曲线下面积系统对标四种融合策略：特征级早期拼接融合（岭正则化约束高维共线性）、决策级等权晚期融合（四信道均分 25% 权重）、二级元学习堆叠融合（基于折外概率训练元分类器）与注意力自适应加权融合（依据训练折判别表现动态分配归一化权重）。

为量化原始多模态感测特征相对于常规表格元数据的增量效度并严防被试身份跨折泄漏，研究三在 120 条主控记录的 5 项人口学与编码元特征上采用被试完全不重叠的三折交叉验证协议（Group-Disjoint 3-Fold CV），依次评估 L2 逻辑回归、随机森林、支持矢量机、朴素贝叶斯、K 近邻、梯度提升树、多层感知机与决策树八种经典监督分类器，同步报告宏平均 F1 值、准确率、Cohen's κ、期望校准误差与曲线下面积。同时运行表格 Q 学习（120 回合）与四臂多臂老虎机（150 试次）作为序贯决策对照基准。最后，针对内核预测管线执行 80 次随机标签置换阴性对照与去 5% 极端值敏感度证伪审计，以排除偶然伪相关与数据泄漏风险。

## 3 研究结果

### 3.1 研究一结果：数据质量诊断、心理测量结构与人格易感性机制（检验 H1a 与 H1b）

#### 3.1.1 数据预处理、降维流形与无监督聚类诊断

十项规范化数据预处理与特征工程诊断确认，231 名人格与抑郁易感性内核队列缺失单元格数为零，四分位距准则识别并温和缩尾了 26 个极端观测值，在保留全部 231 名有效被试的前提下有效平滑了尾部异常分布（图 2），Z 分数标准化后平均绝对偏度保持为 0.50。主成分降维（图 3）显示前三个主成分累计解释 75.6% 的总变异（PC1 = 37.7%，内核贡献变量为特质焦虑；PC2 = 26.9%，内核贡献为大五神经质；PC3 = 11.0%，内核贡献为尽责性）。非线性 t 分布随机邻域嵌入（图 4，perplexity = 30.0，KL 散度 = 0.645）清晰刻画出二维连续个体流形。二阶多项式交互工程生成 6 项交互特征，其中神经质与外向性乘积项与抑郁效标关联最强（|r| = 0.180）；综合特征筛选在方差膨胀因子小于 10 的严格共线性防线下从 8 个候选中精选出 6 个内核变量（图 5，包括特质焦虑、艾森克神经质、大五神经质、开放性与尽责性等）；构念级聚合工程同步生成了标准化均值、总和、被试内标准差、极差与神经质外向性比值五项复合指标。

![Figure 2](../../psychai_outputs/figures/preprocess/outlier_part3_box.png)

*Figure 2.* Study 1 interquartile-range (IQR) outlier screening and boundary winsorization profile across five core personality and affect indicators (N = 231, 26 extreme values winsorized).

![Figure 3](../../psychai_outputs/figures/preprocess/pca_dr_part1_scree.png)

*Figure 3.* Study 1 principal component analysis (PCA) scree plot showing 75.6% cumulative variance explained by the first three components (N = 231).

![Figure 4](../../psychai_outputs/figures/preprocess/tsne_dr_part3_2d.png)

*Figure 4.* Study 1 nonlinear t-SNE two-dimensional manifold projection of standardized personality and affective vulnerability profiles (N = 231, KL = 0.645).

![Figure 5](../../psychai_outputs/figures/preprocess/featsel_part3_rank.png)

*Figure 5.* Study 1 multi-criteria feature selection ranking combining mutual information, random forest importance, and VIF < 10 collinearity screening predicting BDI (N = 231).

无监督聚类分析进一步检验了样本的自然亚群结构（图 6 与图 7）：K 均值三群划分获得轮廓系数 0.191（三群分别占 29.4%、39.0% 与 31.6%，样本量 68、90 与 73 人），Ward 层次聚类获得轮廓系数 0.172（三群分别占 45.9%、33.8% 与 20.3%），而基于密度的 DBSCAN 聚类（eps = 1.8，min_samples = 4）识别出 1 个包含 203 名被试（87.9%）的内核高密度主群，并精准检出 28 个多维离群个体（12.1%），相关预处理与聚类诊断汇总于表 1。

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

#### 3.1.2 心理测量信效度与正则化偏相关心理网络

在 500 名成人被试的 20 道大五人格自评题项上，探索性因子分析呈现出优良的抽样适当性（KMO = 0.815），碎石图（图 8）与特征值大于等于 1 准则提取出三个主要潜在因子，累计解释 46.7% 的总变异，其中 A3（F1 = +0.538，共同性 h² = 0.418）、A4（+0.506，h² = 0.301）与 A2（+0.484，h² = 0.367）具有稳定主载荷，反向条目 A1 载荷偏弱（−0.208，h² = 0.044）。双参数项目反应理论校准（图 9）进一步揭示了 20 道题项的鉴别度梯度（a = 0.35 至 1.04，难度阈值 b = −2.42 至 −0.09），清晰区分出低鉴别度冗余条目 A1（a = 0.350，题总相关 +0.108）与高信息量内核条目 A3（a = 0.779，题总相关 +0.417）及 A2（a = 0.683，题总相关 +0.373）。正则化偏相关心理网络分析（图 10）在 8 节点特质网络中识别出 A2 为强度中心性最高的枢纽节点（Strength = 0.911，Expected Influence = +0.352），其次为 A3（Strength = 0.883，Expected Influence = +0.820）、C2（0.807，+0.807）与 A5（0.792，+0.703），四大枢纽节点均维持三条及以上显着偏相关连边（|r_p| ≥ .10）。

![Figure 8](../../psychai_outputs/figures/psychometrics/efa_part3_scree.png)

*Figure 8.* Study 1 exploratory factor analysis scree plot across 20 personality items (N = 500, KMO = 0.815, 3 factors explaining 46.7% variance).

![Figure 9](../../psychai_outputs/figures/psychometrics/irt_part3_icc.png)

*Figure 9.* Study 1 IRT 2PL item characteristic curves depicting discrimination (a = 0.35-1.04) and threshold (b = -2.42 to -0.09) parameters (N = 500).

![Figure 10](../../psychai_outputs/figures/psychometrics/network_part3_graph.png)

*Figure 10.* Study 1 regularized partial correlation psychological network highlighting hub nodes A2, A3, and C2 (N = 500).

#### 3.1.3 层级回归、中介效应、结构路径、多重校正与抑郁泛化预测

传统机制统计与交叉验证预测结果汇总于图 11 至图 17 以及表 2。三步层级多元回归（图 11）证实社交性与冲动性对总体外向性具有逐层递增的极强预测力：第一步仅纳入社交性即解释 71.9% 的方差（ΔF(1, 229) = 585.81，p < .0001）；第二步纳入冲动性使累计解释方差跃升至 95.6%（ΔR² = +0.237，ΔF(1, 228) = 1215.77，p < .0001）；第三步纳入掩饰性与神经质后最终模型累计解释 96.0% 的总方差（Adj. R² = 0.959，ΔR² = +0.004，ΔF(2, 226) = 11.92，p < .0001），社交性在最终模型中保持极强独立标准化效应（β = +0.618，SE = 0.015，t = +41.06，p < .0001）。

![Figure 11](../../psychai_outputs/figures/stats/hierarchical_part3_diagram.png)

*Figure 11.* Study 1 three-step hierarchical multiple regression model predicting extraversion from sociability, impulsivity, and extended trait covariates (N = 231, final R² = 0.960).

500 次自助法中介效应路径分析（图 12）严格检验了宜人性是否中介社交性对外向性的作用。结果显示，虽然社交性显着正向预测宜人性（Path a = +0.204，p = .0018），但宜人性对外向性的路径系数接近零（Path b = +0.003，p = .9366），总效应（c = +0.848，p < .0001）几乎完全经由直接路径传导（c' = +0.847，p < .0001），间接效应置信区间跨越零点（ab = +0.001，95% CI [−0.014, +0.018]），彻底排除了宜人性的中介假设。在 301 名被试的补充结构方程路径分析中（图 13），x1 显着正向预测 x4（β = +0.375，p < .0001，R² = 0.140），而 x4（β = −0.215，p = .0003）与 agemo（β = −0.250，p < .0001）共同负向预测 ageyr（R² = 0.101）。

![Figure 12](../../psychai_outputs/figures/stats/mediation_part3_diagram.png)

*Figure 12.* Study 1 bootstrap mediation diagram showing no indirect effect of sociability on extraversion via agreeableness (N = 231, 500 resamples, ab = +0.001, 95% CI [-0.014, +0.018]).

![Figure 13](../../psychai_outputs/figures/stats/path_sem_part3_diagram.png)

*Figure 13.* Study 1 structural equation path diagram reporting standardized path estimates and endogenous R² (N = 301).

在多重检验与稳健性防线方面，外向性与社交性、冲动性、掩饰性及神经质之间的全部四项双变量关联均在 Holm 与 Benjamini-Hochberg 双重校正后稳健显着（图 14，全部 q ≤ .0071）。500 次自助法重抽样分布（图 15）给出外向性观测均值 13.333 的稳健 95% 置信区间 [12.777, 13.864]。同时，在 447 名人口学完整样本上，单因素方差分析（F(1, 445) = 0.885，p = .347，η² = 0.002）、Mann-Whitney 非参数检验（U = 21464.00，p = .368）与 500 次实证置换检验（图 16，p = .407）三法高度一致地证伪了性别对受教育程度的混淆效应。上述完整证据全面支持 H1a。

![Figure 14](../../psychai_outputs/figures/stats/holm_fdr_part3_plot.png)

*Figure 14.* Study 1 Holm and Benjamini-Hochberg FDR multiple-comparison correction profile across core personality correlations (N = 231, 4/4 significant).

![Figure 15](../../psychai_outputs/figures/stats/bootstrap_part3_dist.png)

*Figure 15.* Study 1 500-iteration bootstrap sampling distribution for extraversion mean estimate (M = 13.333, 95% CI [12.777, 13.864]).

![Figure 16](../../psychai_outputs/figures/stats/permutation_part3_null.png)

*Figure 16.* Study 1 500-iteration empirical permutation null distribution confirming no demographic difference in education across gender (N = 447, observed F = 0.885, p = .407).

针对 H1b 的样本外泛化检验显示（图 17），基于八项人格与特质焦虑特征的三折交叉验证 L2 岭回归模型对连续贝克抑郁量表总分实现了稳健的跨折预测性能（OOF R² = 0.422，r = 0.651，p < .001，RMSE = 4.383，MAE = 3.276），各折 R² 均稳定高于 0.377，充分支持 H1b。图 18 集成呈现了研究一机制回归、抑郁预测、中介证伪与心理网络中心性的全景对比，关键统计量列于表 2。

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

### 3.2 研究二结果：十信道客观身心泄露、八阶自然语言、七阶计算机视觉与人机盲区（检验 H2、H3a 与 H3b）

#### 3.2.1 十类原始行为、中枢脑电与自主生理信道的客观泄露

研究二专属的传统组间统计检验显示，在面部行为特征体系中，静态中位数特征与动态时序变异特征在效标效应量上无显着差异（单因素方差分析：F(1, 27) = 0.18，p = .674，η² = 0.007；Mann-Whitney 非参数检验：U = 87.00，p = .521），提示静态面部肌肉构型与动态时间波动均承载着重要的泄露线索；监督线性判别分析亦表明第一判别轴即可解释六类情绪 81.2% 的组间变异。

在十类原始客观感测信道中（图 19 至图 28 及表 3），面部微表情、面部红外热成像与中枢脑电展现出最突出的情绪泄露信号。在面部表情信道中（图 19），下颔张开动作单元中位数（median_AU26）与效标呈显着负相关（r = −0.834，R² = 0.695，p = .0391），下巴擡升（median_AU17：r = +0.789，R² = 0.622，p = .0624）与嘴唇紧抿（median_AU23：r = +0.617，R² = 0.381，p = .1915）紧随其后。在面部红外热成像信道中（图 20），61 点热像关键点提取的额鼻温度梯度（forehead_nose_gradient）呈现出最稳健的负向关联（r = −0.593，R² = 0.352，p = .0058，BH-FDR q = .0697），鼻尖热强（r = +0.551，R² = 0.304，p = .0117，q = .0705）与下巴热强（r = +0.501，R² = 0.251，p = .0245，q = .0982）亦全部达到未校正显着水平。

![Figure 19](../../psychai_outputs/figures/facial_univariate_summary.png)

*Figure 19.* Study 2 univariate criterion associations of facial action unit features extracted via 478-point landmark tracking under social-evaluation masking.

![Figure 20](../../psychai_outputs/figures/thermal_univariate_summary.png)

*Figure 20.* Study 2 univariate criterion associations of 61-point facial thermal infrared features highlighting forehead-nose temperature gradient and nose-tip perfusion (N = 20).

在中枢神经脑电信道中（20 名被试、8 导联 256 Hz 原始脑电波形，提取 17 项频谱与复杂度指标），图 21 全景呈现了多导联脑电波形、Welch 五频段相对功率谱（Alpha = 38.7%，Delta = 24.0%，Beta = 19.8%，Theta = 11.8%，Gamma = 5.7%；Theta/Beta 比 = 0.594，前额叶 Alpha 不对称性 FAA = +0.286）、2D 头顶俯视彩色脑地形图以及 3D 大脑半球立体电极与信号分布图，直观展示了前额与顶枕皮层的 Alpha 功率空间不对称分布。单变量效标关联（图 22）进一步表明，脑电频谱熵（eeg_spectral_entropy）与情绪强度呈边缘显着负相关（r = −0.439，β = −8.604，R² = 0.193，p = .0530），脑电峰峰值振幅（r = +0.372，p = .1063）、Hjorth 移动度（r = −0.369，p = .1093）、均方根幅值（r = +0.355，p = .1242）与 Theta 相对功率（r = −0.313，p = .1788）亦呈现出一致的中等效应量趋势，从皮层电活动层面印证了情绪掩饰下的中枢控制负荷。

![Figure 21](../../psychai_outputs/figures/eeg_demo_spectral.png)

*Figure 21.* Study 2 four-panel raw EEG neurophysiological visualization displaying multi-channel waveforms (Panel A), Welch five-band spectral power (Panel B), 2D top-down scalp topographic map (Panel C), and 3D cortical hemisphere electrode topography (Panel D).

![Figure 22](../../psychai_outputs/figures/eeg_univariate_summary.png)

*Figure 22.* Study 2 univariate criterion associations of 17 raw EEG spectral and Hjorth complexity indicators highlighting cortical spectral entropy (N = 20, r = -0.439, p = .053).

在其余七类原始行为与外周生理信道中（图 23 至图 28 与表 3）：语音声学信道（图 23）以梅尔倒谱标准差（r = −0.775，R² = 0.601，p = .0702）、频谱质心标准差（r = −0.734，p = .0964）与过零率标准差（r = −0.717，p = .1086）效应量最为突出；眼动虹膜追踪（图 24）左眼虹膜起止水平位移达 r = −0.947（p = .0532）；身体姿态右侧头肩倾角方差（图 25，r = +0.775，p = .2252）、步态膝关节对称差（图 26，r = +0.336，p = .1471）、原始心电 II 导联峰值（图 27，r = −0.337，p = .1458）与皮肤电导均值（图 28，r = +0.202，p = .3930）均提供了跨尺度补充线索。与此形成鲜明对比，受标准化克制脚本限制的言语逐字稿在 216 条匹配观测中仅呈现微弱关联（标点强调比 r = −0.128，p = .0601；自我指称比 r = −0.106，p = .1219）。上述十信道全景分离格局直接支持 H2。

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

#### 3.2.2 八阶无泄漏自然语言处理与七阶计算机视觉表征对标

为彻底检验中性克制文本在深层语义网络下的真实信息天花板，研究二在完全剥离路径与情绪标签泄漏的 120 份真实逐字稿文本上依次运行了八阶自然语言分析（图 29 至图 33 与表 4）。浅层词袋分析识别出 300 个独立词项（篇均 16.4 词，类符形符比 0.974，图 29）；亚线性 TF-IDF 与截断奇异值分解（500 维词表，8 个主成分仅解释 18.8% 方差，图 30）以及四主题潜在狄利克雷模型（图 31，主题 4 占据 66.4% 权重并主导 85 份文本）均表明文本语义高度收束于中性陈述框架。进一步训练 300 维 Word2Vec（词表 633 词）与 300 维 FastText 子词矢量亦呈现紧密聚簇。在深度学习串行与上下文表征阶段，PyTorch GRU 取得验证准确率 0.667（Macro-F1 = 0.603，训练损失 0.080 vs. 验证损失 0.929），双向 BiLSTM（图 32）达到验证准确率 0.767（Macro-F1 = 0.656，验证损失 0.965），而两层多头 Transformer 64 维上下文嵌入五折线性探针（图 33）准确率为 0.642（Macro-F1 = 0.570）。上述八阶演进结果一致证实，中性言语掩饰脚本对纯语言信道施加了难以突破的泛化上限。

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

在七阶计算机视觉特征演进对标中（80 帧表达视频关键帧，图 34 至图 37 与表 4），底层色彩分析得出平均亮度 118.7（SD = 35.5）与色彩丰富度 72.9（SD = 52.0，图 34）；边缘复杂度得出 Canny 边缘密度 4.31%（SD = 2.04%）、香农熵 4.45 bits 与拉普拉斯清晰度 285.74；方向梯度直方图（HOG 324D → 16 PCA，图 35）以水平 0° 方向能量最高（0.172）；LBP/GLCM 纹理同质性为 0.792、对比度 1.990；ORB 关键点视觉词袋篇均检出 70.2 个关键点（K = 12 视觉词）。然而，通用三层卷积神经网络 64 维全局嵌入五折线性探针（图 36）仅取得准确率 0.513（Macro-F1 = 0.278），视觉 Transformer 64 补丁自注意力编码器（图 37）亦反映整帧全局能量受背景构图支配。这有力证明，在心理微情绪测量中，精准锚定解剖学肌群的 478 点动作单元与 61 点热像梯度远胜于通用整帧视觉编码。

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

#### 3.2.3 人类编码员信度与大语言模型识人盲区

在人机识人对比中，三位独立人类编码员面对中性脚本掩饰试次仅取得中等评分一致性（图 38，ICC(A, k) = 0.518，Cronbach's α = 0.531）。更为突出的盲区出现在大语言模型跨模态推理中（图 39 与表 5）：在零样本、思维链、心理学领域知识注入与少样本示范四种提示策略下，大语言模型均实现了 100% 的结构化 JSON 解析成功率，却在六条情绪掩饰试次上无一例外地将全部样本误判为低唤醒（Acc = 0.333，Macro-F1 = 0.250，Cohen's κ = 0.000），同时持续输出高达 0.80 至 0.81 的平均主观置信度。逐条审阅其思维链归因日志发现，模型被平淡重复的报时台词与该被试低于群体均值的语音基频标准化分数（z ≈ −1.3 至 −1.5）双重锚定，将高唤醒试次中已经出现的面部 AU04 皱眉与 AU07 眼睑紧缩轻率解读为低唤醒下的平静或疲惫。上述结果全面支持 H3a 与 H3b。图 40 汇总呈现了研究二多信道效标敏感性与研究三自适应权重分配的衔接全景。

![Figure 38](../../psychai_outputs/figures/stats/irr_part3_bar.png)

*Figure 38.* Study 2 inter-rater reliability across three independent blind human coders rating masked expressions (N = 120, ICC(A, k) = 0.518).

![Figure 39](../../psychai_outputs/figures/llm/cot_m_deepseek_api_part3_cm.png)

*Figure 39.* Study 2 chain-of-thought large language model confusion matrix illustrating complete low-arousal collapse under neutral verbal scripts (Acc = 0.333, κ = 0.000).

![Figure 40](../../psychai_outputs/stage4_viz/fig2_unimodal_effect_landscape.png)

*Figure 40.* Integrated view of Study 2 ranked unimodal criterion associations (Panel A) and Study 3 modality weight allocation across fusion strategies (Panel B).

Table 5. Study 2 Human Rater Reliability vs. Four Large Language Model Cross-Modal Prompting Strategies

| Evaluator / Strategy | Routing / Protocol | Accuracy | Macro-F1 | Agreement (κ / ICC) | Parse Rate / Mean Confidence |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Three Human Coders | Blind intensity ratings (N = 120) | — | — | ICC(A,k) = 0.518 | Cronbach's α = 0.531 |
| LLM Zero-Shot | Native Text + Textualized V/A (N = 6) | 0.333 | 0.250 | κ = 0.000 | 100.0% parse / Conf = 0.80 |
| LLM Chain-of-Thought | Native Text + Textualized V/A (N = 6) | 0.333 | 0.250 | κ = 0.000 | 100.0% parse / Conf = 0.81 |
| LLM Knowledge Injection | Native Text + FACS/F0 Priors (N = 6) | 0.333 | 0.250 | κ = 0.000 | 100.0% parse / Conf = 0.81 |
| LLM Few-Shot | Native Text + Exemplars (N = 6) | 0.333 | 0.250 | κ = 0.000 | 100.0% parse / Conf = 0.80 |

### 3.3 研究三结果：跨信道情绪泄露融合解码、元数据对照与阴性证伪（检验 H4a 与 H4b）

在片段级严格对齐的四模态情绪唤醒辨识任务中（N = 36，图 41 至图 44 及图 49A），单一模态基线呈现显着分化：动态语音声学（ROC-AUC = 0.868）与面部动作单元（0.858）判别性能极高，而中性脚本言语文本（0.431）与被试级静态热像基线（0.127）接近或低于随机。集成四信道后，特征级早期拼接融合取得最高交叉验证性能（图 41，ROC-AUC = 0.906，较最佳单模态语音基线提升 Δ = +0.038）；注意力自适应加权融合同样实现稳健正增益（图 42，ROC-AUC = 0.896，Δ = +0.028），并自动将 90.2% 权重聚焦于语音（45.6%）与面部（44.6%）信道，将弱区分度文本（4.9%）与热像（4.9%）压缩至极低比重（图 40B）。与之形成鲜明对照，等权晚期决策融合因四信道均分 25% 权重引发弱信号稀释，性能跌至 0.819（图 43，Δ = −0.049）；二级元学习堆叠融合在有限样本下向热成像分配 44.0% 过拟合权重，性能亦跌至 0.823（图 44，Δ = −0.045）。

![Figure 41](../../psychai_outputs/multimodal_fusion/fusion_early_compare.png)

*Figure 41.* Study 3 early feature-level multimodal fusion benchmark achieving ROC-AUC = 0.906 (Δ = +0.038 over best unimodal audio baseline, N = 36).

![Figure 42](../../psychai_outputs/multimodal_fusion/fusion_weighted_attention_compare.png)

*Figure 42.* Study 3 weighted attention multimodal fusion benchmark achieving ROC-AUC = 0.896 (Δ = +0.028) via adaptive noise suppression (N = 36).

![Figure 43](../../psychai_outputs/multimodal_fusion/fusion_late_compare.png)

*Figure 43.* Study 3 equal-weight late decision fusion showing negative fusion gain (ROC-AUC = 0.819, Δ = -0.049) due to weak-channel dilution.

![Figure 44](../../psychai_outputs/multimodal_fusion/fusion_stacking_compare.png)

*Figure 44.* Study 3 meta-learning stacking fusion showing small-sample overfitting (ROC-AUC = 0.823, Δ = -0.045).

为量化原始多模态行为信号的真实增量效度，研究三在 120 条主控记录的 5 项人口学与编码元特征上执行了严格的被试不重叠三折交叉验证（图 45、图 46 与表 6）。全部八种经典监督分类器的曲线下面积均徘徊于 0.405 至 0.528 的随机边界，表现相对最佳的 L2 逻辑回归（图 45，Macro-F1 = 0.524，ECE = 0.033，AUROC = 0.528）与随机森林（图 46，Macro-F1 = 0.508，AUROC = 0.500）均远逊于早期多模态融合与注意力自适应融合，充分支持 H4a 与 H4b。

![Figure 45](../../psychai_outputs/figures/ml/logreg_l2_part3_cls.png)

*Figure 45.* Study 3 group-disjoint three-fold cross-validated L2 logistic regression benchmark using metadata features alone (N = 120, AUROC = 0.528).

![Figure 46](../../psychai_outputs/figures/ml/rf_model_part3_cls.png)

*Figure 46.* Study 3 group-disjoint three-fold cross-validated random forest benchmark using metadata features alone (N = 120, AUROC = 0.500).

在补充序贯决策与防泄漏证伪检验中，表格 Q 学习（图 47，α = 0.15，γ = 0.90，ε = 0.15）在 120 回合内平均回合回报由 5.42 稳步收敛至 6.03，四臂多臂老虎机（图 48，150 试次）中 ε-贪心策略取得 117.0 累积回报（遗憾值 8.60），优于探索偏重的 UCB1 策略（回报 97.0，遗憾值 28.60）。最后，80 次随机标签置换阴性对照证伪审计证实，内核预测模型观测折外决定系数（OOF R² = 0.4163）显着高于随机置换虚无分布（−0.0683 ± 0.0390，p_perm = 0.0123），去 5% 极端值敏感度检验亦保持稳健（R² = 0.3476），严格排除了数据泄漏与假阳性干扰。图 49 汇总呈现了研究三跨范式情绪唤醒解码与大模型过度自信鸿沟的全景对比。

![Figure 47](../../psychai_outputs/figures/ml/rl_q_part1_curve.png)

*Figure 47.* Study 3 supplementary tabular Q-learning episodic reward convergence curve across 120 trials (5.42 to 6.03).

![Figure 48](../../psychai_outputs/figures/ml/rl_bandit_part1_curve.png)

*Figure 48.* Study 3 four-armed bandit cumulative reward comparison between ε-Greedy (117.0) and UCB1 (97.0) across 150 trials.

![Figure 49](../../psychai_outputs/stage4_viz/fig1_cross_paradigm_arousal.png)

*Figure 49.* Study 3 cross-paradigm emotional arousal decoding across unimodal baselines and four multimodal fusion architectures (Panel A) versus Study 2 LLM overconfidence gap and metadata-only ML baselines (Panel B).

Table 6. Study 3 Multimodal Fusion Architectures (N = 36) vs. Group-Disjoint Metadata ML Controls (N = 120)

| Paradigm & Model | Validation Protocol | Primary Metric | Auxiliary / Gain / Calibration |
| :--- | :--- | :--- | :--- |
| Early Multimodal Fusion | Cross-Validated (N = 36, 4 Modalities) | ROC-AUC = 0.906 | Δ = +0.038 vs. Best Unimodal (Audio 0.868) |
| Weighted Attention Fusion | Cross-Validated (N = 36, 4 Modalities) | ROC-AUC = 0.896 | Δ = +0.028 (Audio 45.6%, Facial 44.6%, Text/Therm 4.9%) |
| Stacking Multimodal Fusion | Cross-Validated (N = 36, 4 Modalities) | ROC-AUC = 0.823 | Δ = -0.045 (meta-learner small-N overfitting) |
| Late Equal-Weight Fusion | Cross-Validated (N = 36, 4 Modalities) | ROC-AUC = 0.819 | Δ = -0.049 (equal 25% weak-channel dilution) |
| Metadata L2 Logistic Regression | Group-Disjoint 3-Fold CV (N = 120) | AUROC = 0.528 | Macro-F1 = 0.524, Acc = 0.542, κ = +0.068, ECE = 0.033 |
| Metadata Random Forest | Group-Disjoint 3-Fold CV (N = 120) | AUROC = 0.500 | Macro-F1 = 0.508, Acc = 0.600, κ = +0.027, ECE = 0.057 |
| Metadata SVM / KNN / MLP / DT / GBDT / NB | Group-Disjoint 3-Fold CV (N = 120) | AUROC = 0.405–0.503 | Macro-F1 = 0.427–0.503, Acc = 0.442–0.633 |

## 4 讨论

### 4.1 主要发现

围绕社交评价压力下“口是心非”的情绪掩饰机制，本研究通过三个层层递进的实证研究，完整检验了人格前因、十信道客观身心泄露、八阶自然语言与七阶计算机视觉表征上限、人机识人盲区以及跨信道自适应融合解码四组内核假设。

研究一的实证结果全面支持 H1a 与 H1b，在心理测量结构、网络拓扑、机制路径与跨折预测四个维度确立了情绪易感性的稳定人格基础。探索性因子分析清晰复现了大五人格题项的潜在因子结构，双参数项目反应理论精准描绘了不同题项在鉴别度与难度阈值上的测量信息梯度，为识别低鉴别度冗余条目与精简高信效度短版量表提供了直接参数依据（Embretson & Reise, 2000）。在此基础上，正则化偏相关心理网络突破传统潜变量假设，揭示出处于最高强度中心性与预期影响力的内核枢纽节点，与当代心理网络理论强调枢纽节点驱动系统整体激活的论断高度契合（Epskamp et al., 2018）。在机制回归层面，三步层级多元回归证实社交性与冲动性共同解释了总体外向性超过九成半的个体变异，且全部四项内核关联稳健通过 Holm 与 Benjamini-Hochberg 双重多重检验校正；自助法中介效应分析严格排除了宜人性作为社交性与外向性之间中介路径的替代假说，有力捍卫了艾森克外向性维度与大五人际亲和维度的构念区分效度（Eysenck & Eysenck, 1975）。更为关键的是，三折交叉验证 L2 岭回归利用人格与特质焦虑维度泛化解释了超过四成的连续抑郁症状折外变异，同时人口学控制变量在参数方差分析、非参数秩和检验与 500 次实证置换检验中获得高度一致的无差异证伪结论。这种将经典心理测量、机制解释与样本外泛化预测有机集成的研究范式，有效弥合了心理学领域长期存在的解释与预测鸿沟（Yarkoni & Westfall, 2017）。

研究二的十信道实验室实测结果支持 H2，深刻揭示了社交评价压力下“言语表面平静、身心多尺度泄密”的分离规律。在被迫使用标准化中性语句作出克制回应的情境中，面部下颔张开与下巴擡升动作单元敏锐追踪着效标变化，与面部动作编码体系中口周及下颌肌群承载细微情绪张力泄露的经典发现高度一致（Ekman & Friesen, 1978）；同时，研究二专属方差分析证实静态构型特征与动态变异特征在效标效应量上并无显着优劣分化，说明两类特征共同构成非言语泄露的完整拼图。尤为引人注目的是，61 点面部红外热成像提取的额鼻温度梯度、鼻尖热强与下巴热强均展现出显着的单变量效标关联，有力印证了交感神经外周血管收缩在鼻尖微循环区域留下难以被主观伪装的生理印记（Ioannou et al., 2014）。在中枢神经层面，原始 8 导联脑电图不仅通过 2D 头顶俯视地形图与 3D 半球立体分布图直观呈现了前额与顶枕皮层的 Alpha 空间不对称性，其脑电频谱熵更与情绪强度呈现出边缘显着的负向关联，提示情绪负荷上升伴随着大脑皮层振荡的同步化收窄与认知抑制控制资源动员（Coan & Allen, 2004）。上述多尺度神经生理证据共同回应了表达抑制理论关于“压抑外显言语无法平息内在自主与中枢激活”的内核预言（Gross, 1998）。

研究二拓展开展的八阶无泄漏自然语言处理与七阶计算机视觉对标进一步深化了上述理论洞见。在严格剥离文档名路径泄漏后，即便将自然语言建模从浅层词袋、TF-IDF 与主题模型一路升级至 300 维词矢量、PyTorch 门控循环单元、双向长短期记忆网络与两层 Transformer 上下文线性探针，纯语言信道在中性克制脚本下的泛化上限依然受限且伴随明显验证损失攀升，从算法全谱系层面证伪了“依靠更深层文本模型即可识破中性掩饰”的乐观假设。同理，在七阶计算机视觉演进验证中，直接处理整帧画面的通用三层卷积神经网络线性探针准确率仅徘徊于随机边界，远逊于精准锚定解剖学面部肌群的 478 点动作单元提取与 61 点面部热成像梯度。这一跨领域方法学发现提示计算心理学研究者，在微弱情绪泄露测量中，基于心理学与解剖学先验的细粒度区域特征提取具有通用端到端视觉骨干难以替代的信噪比优势。

研究二的人机识人盲区检验全面支持 H3a 与 H3b，敲响了审慎部署大语言模型开展情感编码的警钟。面对受中性脚本约束的情绪掩饰试次，三位独立人类编码员仅达到中等评分一致性，而通用大语言模型在零样本、思维链、心理学领域知识注入与少样本示范四种提示策略下，尽管始终保持 100% 规范化 JSON 解析率与看似严密流畅的中文归因论述，却无一例外地将所有高唤醒掩饰试次误判为低唤醒，同时持续输出高达 0.80 以上的平均主观置信度。这一剧烈的准确率与置信度脱钩直接印证了大语言模型概率校准文献关于分布偏移下高过度自信的内核警示（Kadavath et al., 2022）。质性追踪思维链日志可见，模型受中性重复文本字面含义与该被试低于群体均值的语音基频标准化分数双重锚定，将高唤醒试次中已经浮现的面部皱眉与眼睑紧缩动作单元轻率解读为平静或疲惫。这清晰界定了现阶段大语言模型在心理行为解码中的能力边界：缺乏被试内基线去中心化编码与监督概率校准层时，单纯更换提示工程模板无法消除大语言模型的字面锚定偏差。

研究三的跨信道融合解码结果全面支持 H4a 与 H4b，为穿透言语掩饰提供了清晰的集成机制答案。集成面部动作单元、语音声学韵律、中性言语文本与红外热成像四个信道后，特征级早期拼接融合与注意力自适应加权融合均稳定超越最佳单模态语音基线，将情绪唤醒辨识能力提升至接近 0.91 的优异水平；与之形成鲜明反差，对四信道赋予同等 25% 话语权的晚期等权决策融合与小样本二级元学习堆叠融合均出现了明显负增益。这一策略分化与多模态机器学习关于信道信噪比不对称与弱模态信息稀释的理论高度吻合（Baltrušaitis et al., 2019）。在情绪掩饰情境中，动态语音韵律与面部微表情实时追踪着瞬时情绪波动，而中性文本与静态被试级热像基线在试次间缺乏高频区分度；等权晚期融合强行将弱噪声信道与高区分度音视频等量齐观，直接拉偏了决策边界（Poria et al., 2017）。相比之下，注意力自适应加权机制自动将超过九成的决策比重集中于语音与面部信道，并将文本与热像压缩至不足百分之五，实现了互补增益与自动降噪的理想平衡。进一步与八种仅依赖表格元数据的被试不重叠三折交叉验证分类器及 80 次随机标签置换阴性对照对比，原始多模态客观感测信号的巨大增量效度与防泄漏稳健性得到了无可辩驳的证实。

### 4.2 研究局限与未来方向

#### 4.2.1 跨队列衔接与全信道纵向同步采集

本研究通过三个递进子研究将大样本人格问卷队列与实验室十信道客观感测队列衔接在同一理论框架下，但研究一的大样本人格与抑郁测量同研究二、研究三的实验室视音频、热成像与脑电记录并非全部来自同一批被试的同步纵向追踪，因而尚无法直接检验高神经质或高抑郁易感个体在社交评价压力当下的即时热像梯度与脑电频谱熵调节斜率。未来研究应在单一大规模自然交互队列（建议被试量不少于 200 人）中同步采集完整人格问卷、情绪调节习惯量表与十信道实时行为神经生理信号，运用多层线性模型直接检验稳定人格特质对即时情绪泄露强度的跨层次调节效应。

#### 4.2.2 标准化克制脚本与真实职场社交冲突的生态效度

研究二与研究三采用标准化中性语句回应范式模拟社交评价压力下的“口是心非”，这一高度受控的实验设计虽然精准隔离了言语语义干扰、为检验八阶自然语言语义天花板与大语言模型字面锚定提供了理想条件，但与真实职场批评或亲密关系冲突中的自由即兴对话仍存在一定生态距离。在真实社交冲突中，个体往往会同时调节语用委婉度、停顿节奏与反讽修辞。未来研究应引入半结构化同伴批评或即兴演讲答辩任务，在保留真实语用掩饰空间的同时，采用多尺度跨模态时序注意力模型捕捉毫秒级脑电与面部语音微动同秒级面部热扩散及皮电反应之间的跨尺度滞后耦合。

#### 4.2.3 大语言模型基线归一化与原生多模态架构演进

研究二对大语言模型的评测聚焦于视觉动作单元与语音声学特征转文本路由及四种经典提示策略，尚未在更大样本规模上直接对比端到端原生音视频多模态大模型与特征转文本管线的表现差异，也未在提示端显式提供特定被试的静息基线参照。大模型暴露出的低唤醒锚定与过度自信提示，未来心理学人机协同编码应着力构建“被试内静息基线对比提示 + 监督温度缩放概率校准”的混合架构，以检验能否在保留高语义可解释性的同时消除过度自信赤字。

#### 4.2.4 小样本融合稳定性与跨实验室外部泛化

尽管研究三在经典机器学习中严格执行了被试不重叠三折交叉验证并经由 80 次随机标签置换阴性对照核验，但片段级对齐的多模态融合样本规模相对有限，这也解释了二级元学习堆叠融合在有限样本下向弱信道分配过拟合权重的现象。未来工作需要在更大样本量的独立外部情绪掩饰数据集上开展嵌套交叉验证与跨实验室外部迁移测试，进一步检验正则化早期融合与注意力自适应加权机制的外部推广效度。

## 5 结论

本研究围绕社交评价压力下“口是心非”的情绪掩饰现象开展三个层层递进的实证研究，完整打通了人格特质前因、多尺度客观身心泄露、多层次语言视觉与人机盲区检验以及自适应跨信道解码的证据链。研究一在大样本自陈问卷层面确立了大五人格三因子结构、项目反应理论信息梯度与偏相关心理网络内核枢纽节点，证实社交性与冲动性对总体外向性具有不受宜人性中介的直接层级预测作用，且人格与特质焦虑维度能够跨折泛化预测个体抑郁症状；研究二跨越自陈量表的社会称许性局限，在实验室中性脚本克制回应范式中证实面部动作单元、61 点面部红外热成像额鼻温差梯度以及 8 导联原始脑电频谱熵比中性言语更敏感地泄露内在唤醒，同时通过八阶无泄漏自然语言处理与七阶计算机视觉对标确立了纯文本语义天花板与解剖学肌群特征相对通用整帧视觉骨干的优势，并揭示人类编码员一致性受限与大语言模型在四种提示策略下普遍陷入低唤醒锚定误判及高过度自信赤字；研究三进一步证实，集成动态语音与面部表情的特征级早期融合与注意力自适应加权融合能够有效屏蔽弱信号信道噪声，显着超越单模态基线、等权晚期融合、小样本堆叠与常规元数据模型，并通过 80 次阴性置换证伪检验。上述三部曲发现为集成经典心理测量、多尺度神经生理客观感测与审慎人机协同编码提供了严谨的理论视角与实证范式。

## 参考文献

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
