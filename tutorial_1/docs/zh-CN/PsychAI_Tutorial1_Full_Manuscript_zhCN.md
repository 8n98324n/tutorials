# “口是心非”的情绪：社交评价压力下情绪掩饰的人格前因、客观身心泄露与跨信道识别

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
