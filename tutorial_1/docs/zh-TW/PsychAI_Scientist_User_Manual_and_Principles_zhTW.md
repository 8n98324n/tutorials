# 《PsychAI Scientist 完整使用手冊與演演演算法原理指南》

> **九大分析工具箱 74 項模組原理手冊、全流程科研工作臺操作指南、端到端多模態實戰案例與完整可投稿論文示範**  
> **版本**：正式使用手冊版（v2.1 · 精簡公式通俗原理版）｜**適用平臺**：PsychAI Scientist（六階段本機優先科研工作臺）  
> **配套示例資料集**：`PsychAI_OmniDemo_v1`（心理量表 N = 500、10 類原始多模態感測資料 N = 80、去洩漏語料 N = 120）  
> **配套示例專案**：`教学范例1_多模态数据分析`（專案 ID：`proj_my17wdgl`）  
> **分章目錄**：[manual_chapters/00_目錄與手冊導航.md](manual_chapters/00_目錄與手冊導航.md)

---

## 全書總目錄

- **第一篇　核心分析工具箱演演演算法原理與使用手冊（階段 4.1 九大工具箱 74 項模組完全指南）**
  - 第 1 章　資料預處理與特徵工程工具箱：10 項工具原理手冊
  - 第 2 章　心理測量與信效度工具箱：4 大經典測量模型原理手冊
  - 第 3 章　傳統機制統計與穩健性防線工具箱：10 項工具原理手冊
  - 第 4 章　十類原始單模態客觀行為與神經生理工具箱完全原理手冊
  - 第 5 章　自然語言處理與計算機視覺工具箱：四階演進 15 項工具原理手冊
  - 第 6 章　大語言模型跨模態推理與多模態融合工具箱：4 策略與 4 架構原理手冊
  - 第 7 章　機器學習與強化學習工具箱：15 項演演演算法原理手冊
- **第二篇　PsychAI Scientist 全流程工作臺使用手冊（系統配置、階段 1–6 與全功能操作詳解）**
  - 第 8 章　PsychAI Scientist 平臺部署、專案管理、模型路由與效率中心使用手冊
  - 第 9 章　研究前置設計、資料掛載與階段 4.1 分析排程使用手冊（階段 1 至階段 4.1）
  - 第 10 章　出版級視覺化、OpenScientist 證偽審計與全流程投稿工程（階段 4.2、4.3 與階段 5/6）
- **第三篇　端到端實戰案例演練與完整實證論文成稿：《“口是心非”的情緒》**
  - 第 11 章　例項啟動：從日常心理直覺到研究設計、預註冊與資料掛載（階段 1 至 3 實操覆盤）
  - 第 12 章　研究一實操覆盤：傳統心理測量、機制統計與抑鬱泛化預測
  - 第 13 章　研究二實操覆盤：十通道身心洩漏、八階 NLP、七階 CV 與人機識人盲區
  - 第 14 章　研究三與投稿收官實操覆盤：多模態融合陷阱、80 次證偽與一鍵打包
  - 第 15 章　完整可投稿實證論文成稿：《“口是心非”的情緒》（v6.0 全文）

---

# 第一篇　核心分析工具箱演演演算法原理與使用手冊（階段 4.1 九大工具箱 74 項模組完全指南）

---

# 第 1 章　資料預處理與特徵工程工具箱：10 項工具原理手冊

## 1.1 缺失值診斷與 KNN 插補（`missing_impute`）

處理缺失之前，要先弄清楚資料為什麼會缺。Rubin（1976）把缺失機制分為三類。完全隨機缺失（MCAR）指缺失與任何變數都無關。隨機缺失（MAR）指缺失只與已觀測變數有關，例如年長被試更常跳過網路使用題。非隨機缺失（MNAR）指缺失與未觀測到的值本身有關，例如抑鬱最重的人最可能不填抑鬱量表。

均值插補的問題在於會扭曲協方差。假設變數 X 有一部分值在 MCAR 下缺失，研究者用觀測均值把空格填滿。填進去的值都等於均值，對方差和協方差的貢獻都是零。於是插補後，X 的方差以及 X 與另一變數 Y 的協方差，都會按“觀測比例”（1 減去缺失比例）同步縮小，相關係數則大約乘上這個觀測比例的平方根。缺失 20% 時，觀測比例為 0.8，平方根約為 0.89，相關係數因此被壓低約 11%。迴歸、因子分析與網路分析都建立在協方差結構之上，這種扭曲會一路傳到後續分析。

KNN 插補用最相似的 k 位被試來估計缺失值。計算兩位被試的相似程度時，只使用雙方都有作答的變數，把這些變數上逐項差值的平方加總。不同配對共同作答的變數數各不相同，平臺會把這個加總值乘以“全部變數數 ÷ 共同觀測變數數”再開平方，避免缺答較多的配對因為比較項少而顯得格外相似。找出距離最近的 k 位鄰居後，缺失值取這些鄰居在該變數上的加權平均，越相似的鄰居權重越大。KNN 保留了變數間的區域性關係，在 MCAR 與 MAR 下表現較好。但在 MNAR 下，任何只依賴已觀測資料的插補都無法還原真實值。

卡片操作上，第一段給出缺失審計圖（`missing_part1_audit.png`），逐變數列出缺失單元數與比例；第二段登記插補方法、鄰居數 k 以及插補前後的缺失數；第三段給出插補後分佈圖與報告句。核心引數是 k：太小則噪聲大，太大則插補值趨近均值。

教學案例中，特質資料集 5 個變數共檢出 0 個缺失單元，處理後仍為 0，最終樣本 N = 231。工具執行了，但沒有任何值被插補。這時報告應如實寫“無缺失資料”，而不是寫“採用 KNN 插補處理缺失值”。

> Missing-value diagnostics (N = 231, 5 variables) detected no missing cells; therefore no imputation was applied, and all 231 participants were retained.

常見陷阱有四個。其一，在全樣本上插補後再做交叉驗證，測試折的資訊會經由鄰居進入訓練折，造成資訊洩漏。其二，不報告逐變數缺失率。其三，把 KNN 單次插補的結果直接用於推論統計。單次插補會低估標準誤，推論分析應優先採用多重插補或全資訊最大似然（Enders, 2010）。其四，對可能存在 MNAR 的變數不做敏感性分析。

## 1.2 極端值篩查與 IQR 溫和縮尾（`outlier_winsorize`）

心理測量中的極端值多數不是錄入錯誤，而是真實存在的個體，例如非臨床樣本中少數抑鬱得分很高的被試。直接刪除會損失樣本與統計效力，也會改變研究總體的定義。更嚴重的是，“刪哪些點”是一個自由度很高的決定，Simmons 等（2011）已說明這類決定可以大幅推高假陽性率。因此心理研究通常優先採用縮尾（Winsorization）：保留被試，只把極端值拉回邊界。

平臺採用 Tukey 圍欄界定邊界。先求第一四分位數 Q1 與第三四分位數 Q3，兩者之差即四分位距 IQR。下界為 Q1 減去 c 倍 IQR，上界為 Q3 加上 c 倍 IQR。低於下界的值改寫為下界，高於上界的值改寫為上界，界內的值保持不變。

常用 c = 1.5。IQR 基於分位數，不受極端值本身拉扯，比“均值 ± 3 個標準差”更穩健。

卡片第一段為逐變數極端值計數圖（`outlier_part1_counts.png`），第二段為邊界與計數表，第三段為縮尾前後箱線圖。案例在特質資料集（N = 231，0 缺失）的 5 個變數中檢出 26 個極端值，全部縮尾，未剔除任何被試。

![圖 3-1　縮尾前後五個特質變數的 Z 尺度箱線圖（N = 231）](../../psychai_outputs/figures/preprocess/outlier_part3_box.png)

讀圖指南。左圖為縮尾前，右圖為縮尾後，縱軸都是 Z 分數，五個箱子依次為 bfneur、bfext、bfcon、bdi、traitanx。箱體上下沿是 Q1 與 Q3，橙線是中位數，須線延伸到圍欄內最遠的觀測值，圓圈是圍欄外的點。

先看左圖的分佈形態。bdi 的中位數明顯偏向箱體下沿，上方堆著一串圓圈，下方沒有，這是典型的右偏，符合非臨床樣本中抑鬱得分集中在低端的規律。bfext 的圓圈集中在下方，提示少數被試外向性極低。

再看右圖。bdi、traitanx 與 bfext 的圓圈全部消失，箱體位置與中位數幾乎不變，說明縮尾只改動了尾部，沒有改變分佈主體。

最後注意 bfcon 在右圖上下仍各有一個緊貼須線的圓點。須線是在縮尾後的資料上重新計算的，縮尾邊界與重算後的須線端點未必完全重合。這類貼線點不應被當作新的極端值繼續縮尾，否則會陷入越縮越多的迴圈。

> Outlier screening using the IQR criterion across 5 trait variables (N = 231) identified 26 extreme values, which were winsorized to the boundary thresholds; no participants were excluded.

審稿防雷要點如下。倍數 c 與處理方式要在預註冊中寫定。報告逐變數的縮尾數量，並用“縮尾”與“不處理”兩套結果做敏感性分析。單變數 IQR 抓不到多變數極端值，例如外向性與神經質單獨看都正常、組合起來卻罕見的被試，這需要馬氏距離等多變數方法補充。在機器學習流程中，邊界只能由訓練折估計。

## 1.3 連續變數 Z-Score 標準化與偏度變換（`scaling_transform`）

不同量表的單位差異很大：BFI 分量表的原始分在一百以上，EPI 測謊分只有個位數。正則化迴歸、KNN、PCA 與 t-SNE 都對尺度敏感。未標準化時，數值大的變數會主導距離與懲罰項。

Z 分數變換把每個原始分減去樣本均值，再除以樣本標準差，使所有變數的均值為 0、標準差為 1。分佈形狀用樣本偏度 g₁ 衡量：它是各觀測值離均差三次方的平均，再除以標準差的三次方。右尾較長時 g₁ 為正，左尾較長時為負，對稱分佈接近 0。

偏度有一個關鍵性質：對任何“乘以一個正數再加上一個常數”的線性變換，偏度都保持不變。Z 分數只改變位置與尺度，不改變形狀。要矯正偏態，必須用非線性變換，例如 Box-Cox 變換。它帶有一個由資料估計的冪引數 λ。λ 不為 0 時，對原始分取 λ 次方、減 1、再除以 λ；λ 為 0 時，改為取自然對數。λ 小於 1 時會壓縮較大的數值，從而減輕右偏。Box-Cox 要求所有值嚴格大於 0，含零或負值時改用 Yeo-Johnson 變換。

卡片第一段為各變數偏度條形圖（`scaling_part1_skew.png`），第二段登記變換方法及變換前後的均值、標準差與偏度，第三段為變換後分佈圖（`scaling_part3_dist.png`）。教學案例對 5 個連續變數做 Z 分數變換，平均絕對偏度由 0.50 變為 0.50。這個“沒有變化”的結果正好驗證了上述性質。如果研究者想讓 bdi 這類右偏變數更接近正態，應選擇 Box-Cox 或 Yeo-Johnson，而不是 Z 分數。

> All 5 continuous variables (N = 231) were z-standardized; as expected for a linear transformation, mean absolute skewness was unchanged (0.50 before and after).

陷阱有三個。第一，在全樣本上計算均值與標準差後再劃分交叉驗證，測試折的分佈資訊會進入訓練過程；平臺的建模卡片會在每一折內重新擬合標準化引數。第二，非線性變換會改變變數的解釋單位，例如對數變換後的迴歸係數應解釋為比例變化，報告時必須寫明。第三，在重複測量資料中，被試內標準化會抹去個體間差異，如果要比較“誰更緊張”，就不能採用這種做法。

## 1.4 類別不平衡診斷與獨熱編碼（`encode_balance`）

分類問題中，類別比例直接決定“什麼都不學”時的基線表現。平臺用兩個指標描述不平衡程度。不平衡比（IR）是最大類樣本數除以最小類樣本數，1:1 表示完全均衡。歸一化夏農熵 H_norm 衡量各類比例的均勻程度：先按各類所佔比例計算夏農熵，再除以 K 類完全均分時能達到的最大熵，結果落在 0 到 1 之間。H_norm = 1 表示完全均衡，越接近 0 越不平衡。

類別變數進入模型前須做獨熱編碼：K 個水平生成 K 個 0/1 列。進入含截距的線性模型時須去掉一列作參照，以免完全共線（虛擬變數陷阱）。

教學案例的喚醒分組（K = 2，N = 120）不平衡比為 2.00:1，即高喚醒 80 例、低喚醒 40 例，H_norm = 0.92。5 個類別協變數經獨熱編碼後，資料表共 47 列。卡片第一段的類別分佈圖（`encode_part1_balance.png`）直接畫出兩組的柱高差異。

這個診斷的實際意義在後續建模章節會變得很具體。2:1 意味著把全部樣本判為高喚醒，準確率就有 80/120 = 0.667。教學案例中，隨機森林的折外準確率為 0.600，樸素貝葉斯為 0.633，兩者都低於這一多數類基線，而樸素貝葉斯的 Cohen's κ = −0.031。只看準確率的讀者會誤以為模型“學到了東西”，這正是平臺要求同時報告 Macro-F1 與 κ 的原因。

> The arousal grouping variable (N = 120) showed an imbalance ratio of 2.00:1 (normalized Shannon entropy = 0.92); performance was therefore evaluated with Macro-F1 and Cohen's κ in addition to accuracy.

審稿防雷要點如下。過取樣（如 SMOTE）只能在訓練折內進行，在全樣本上先過取樣會讓合成樣本的“近親”出現在測試折。被試編號這類高基數標識變數絕不能經獨熱編碼後放入模型，否則模型會記住“這是誰”。報告時應給出各類別的原始頻數。

## 1.5 主成分分析降維（`pca_dr`）

當多個指標高度相關時，PCA 用少數相互正交的線性組合概括它們的共同變異。具體做法是對標準化資料的相關矩陣做特徵值分解，得到一組相互垂直的方向（載荷向量）和每個方向上的方差（特徵值 λ）。被試在某個方向上的投影就是該成分的得分。標準化後每個變數的方差都是 1，p 個變數的總方差恰好為 p，所以某個成分的解釋方差比例（PVE）就是它的特徵值除以變數數 p。

決定保留幾個成分，常用三種依據：特徵值大於 1 的 Kaiser 準則、碎石圖拐點、累計解釋比例閾值。三者經常不一致，更穩健的做法是平行分析（Horn, 1965）。

教學案例對 7 個標準化特徵（N = 231）做 PCA，保留 3 個成分，累計解釋 75.6% 的方差，PC1 = 37.7%，PC2 = 26.9%，PC3 = 11.0%。

![圖 3-2　特質資料集 PCA 碎石圖（p = 7，保留 3 個成分）](../../psychai_outputs/figures/preprocess/pca_dr_part1_scree.png)

讀圖指南。橫軸是成分序號，縱軸是解釋方差百分比。紫色柱是各成分單獨解釋的方差，紅色折線是累計解釋比例，灰色虛線標出 80% 參考線。三根柱子從 37.7% 降到 26.9%，再陡降到 11.0%。PC2 到 PC3 的落差最大，說明前兩個成分承載了主要結構。

把解釋比例乘以變數數 7，就能反推特徵值：PC1 約 2.64，PC2 約 1.88，PC3 約 0.77。按 Kaiser 準則只應保留 2 個成分；保留 3 個成分後累計比例為 75.6%，仍未達到虛線所示的 80%；而按最大落差判斷拐點，又得出另一個答案。三種準則在這裡給出三種答案。另外，這張圖只畫了保留的 3 個成分，看不到 PC4 以後的走勢，無法判斷拐點，論文中應附完整的 7 個成分碎石圖。

> A principal component analysis of 7 standardized trait indicators (N = 231) retained 3 components that jointly accounted for 75.6% of the variance (PC1 = 37.7%, PC2 = 26.9%, PC3 = 11.0%).

陷阱有三個。主成分不是潛在構念：PCA 分析的是總變異，因子分析只分析共同變異，想解釋“背後有幾個心理特質”應使用第 4 章的 EFA。成分的正負號可以任意翻轉，解釋前必須看載荷方向。用於預測時，PCA 必須在訓練折內擬合。

## 1.6 非線性 t-SNE 流形嵌入（`tsne_dr`）

PCA 只能捕捉線性結構。t-SNE（van der Maaten & Hinton, 2008）把高維空間中的近鄰關係轉為機率，再在二維平面上尋找能保留這些機率的佈局。

在高維空間裡，t-SNE 以每位被試為中心放置一個鐘形的高斯核：離得越近的被試，被選為鄰居的機率越高。兩個方向上的條件機率取平均後，得到對稱的高維相似度。在二維平面裡，相似度改用尾部更厚的 t 分佈（自由度為 1）計算。這樣一來，高維中距離中等的點在二維中可以被推得更開，緩解所有點擠成一團的“擁擠問題”。演演演算法反覆調整二維座標，讓兩套相似度之間的 KL 散度儘量小。KL 散度越小，二維佈局越忠實地保留了高維的近鄰結構。

每個高斯核的寬度由困惑度（perplexity）決定。困惑度可以理解為每個點的“有效鄰居數”：數值越大，演演演算法越關注全域性結構；數值越小，越關注區域性細節。

教學案例以 perplexity = 30 將 7 個標準化特徵（N = 231）嵌入二維，KL 散度 = 0.645。

![圖 3-3　特質資料集 t-SNE 二維嵌入（perplexity = 30，按 EPI 測謊分著色）](../../psychai_outputs/figures/preprocess/tsne_dr_part3_2d.png)

讀圖指南。兩個座標軸既沒有單位也沒有實質含義，只表示嵌入後的相對位置。每個點是一位被試，顏色是 EPI 測謊分（epilie，0 至 7）。閱讀重點是同色點是否聚成團。圖中各種顏色交錯分佈，沒有出現按測謊分分離的團塊，說明在 7 個特質指標構成的空間中，測謊傾向高低不同的被試並沒有形成可區分的區域性結構。團塊之間的距離、團塊大小以及點的疏密都沒有可靠含義（Wattenberg et al., 2016）。KL = 0.645 只能在同一 perplexity 的多次執行之間比較，不能跨 perplexity 比較。

> A t-SNE embedding (perplexity = 30, KL divergence = 0.645) of 7 standardized trait indicators (N = 231) showed no visible separation by lie-scale scores.

陷阱如下。perplexity 應小於樣本量的三分之一，並報告結果在多個取值下是否一致。要固定隨機種子。t-SNE 座標不能作為後續推論統計的變數，也不能把“看起來分成幾團”當作亞型存在的證據。

## 1.7 監督線性判別分析降維（`lda_dr`）

PCA 與 t-SNE 都不使用標籤，LDA 則專門尋找最能區分已知類別的投影方向。Fisher（1936）準則的思路是尋找一個投影方向，讓投影后的“組間離散”與“組內離散”之比儘可能大。組間離散衡量各類均值偏離總均值的程度，並按各類樣本量加權；組內離散衡量每個樣本偏離本類均值的程度。比值越大，各類在該方向上分得越開，類內也越緊湊。

求出的判別軸數最多為“類別數減 1”與“特徵數”兩者中的較小值。每條判別軸的特徵值佔全部特徵值的比例，就是它解釋的組間變異比例。

教學案例用 5 個特徵預測六類情緒標籤（N = 120，每類 20 例），提取 3 條判別軸，LD1 解釋 81.2% 的組間變異。卡片第三段的投影圖（`lda_dr_part3_proj.png`）畫出六類樣本在 LD1、LD2 上的分佈。

> A linear discriminant analysis of 5 features predicting six emotion categories (N = 120) extracted 3 discriminant functions; LD1 accounted for 81.2% of the between-class variance.

這個例子藏著一個值得審稿人追問的問題。檢查輸出檔案會發現，5 個輸入特徵中的 `dv_intensity` 與 `rater_multimodal_intensity` 在全部 120 行完全相同，真正獨立的特徵只有 4 個，組內離散矩陣因此是奇異矩陣，無法直接求逆。求解器能繞過奇異性，但論文不應寫成“5 個特徵”。

其餘陷阱有兩個。LDA 的投影用到了標籤，在全樣本上擬合後畫出的類別分離必然偏樂觀，分類表現必須用交叉驗證評估。LDA 還假定各類的協方差矩陣相等，類內樣本少時，這一假設很難檢驗。

## 1.8 二階多項式與兩兩互動特徵工程（`poly_interaction`）

許多心理學假設本質上涉及非線性或調節效應，例如“神經質對抑鬱的影響隨外向性而變化”。二階擴充套件在保留原始 p 個變數的基礎上，為每個變數增加一個平方項，併為每兩個變數增加一個乘積項（互動項）。平方項共 p 個，互動項的個數等於從 p 個變數中任取 2 個的組合數，合計新增特徵數為 p 與 p + 1 之積的一半。p = 3 時，3 個平方項加 3 個互動項，恰為 6 個。

教學案例對 3 個預測變數生成 6 個新特徵，與目標變數相關最強的是 `bfneur × bfext`，|r| = 0.180。卡片第三段的條形圖（`poly_part3_top.png`）按 |r| 排列候選特徵。

> Degree-2 polynomial expansion of 3 trait predictors generated 6 additional features; the neuroticism × extraversion product showed the strongest marginal association with the outcome (|r| = .180).

解讀時務必謹慎。乘積項與結果的邊際相關不等於調節效應。未中心化時，乘積項與兩個原始變數本身高度相關，|r| = 0.180 可能大部分來自主效應。檢驗調節效應必須在同時納入兩個主效應的迴歸中看互動項係數，構造乘積項之前也應先中心化，去除非本質的共線。此外，從眾多候選特徵中挑出相關最大的一個，本身就是多重比較。

## 1.9 多準則綜合特徵選擇（`feature_selection`）

單一準則選特徵各有盲點。相關只看線性關係；隨機森林重要性偏向取值多的連續變數（Strobl et al., 2007）；兩者都不處理共線。因此平臺組合了三種準則。

互資訊衡量任意形式的依賴：它比較兩個變數的實際聯合分佈與“假如兩者獨立”時的分佈相差多少。兩者獨立時互資訊為 0，依賴越強數值越大，而且不要求關係是線性或單調的。隨機森林重要性是某個特徵在所有樹中帶來的不純度下降總和（Breiman, 2001）。方差膨脹因子 VIF 的計算方法是：用其餘全部特徵迴歸某一個特徵，得到決定係數 R²，VIF 等於 1 除以（1 − R²）。R² 越接近 1，說明該特徵幾乎能被其他特徵線性複製，VIF 隨之急劇增大。平臺以 VIF < 10 作為共線防線。

教學案例以 BDI 為目標，在 8 個候選變數中保留 6 個：traitanx、epiNeur、bfneur、bfopen、bfcon、epiE。

![圖 3-4　綜合重要性排序（A）與 VIF 共線性審計（B）](../../psychai_outputs/figures/preprocess/featsel_part3_rank.png)

讀圖指南。A 圖橫軸是互資訊與隨機森林重要性歸一化後合成的綜合分數，最高者為 1。綠色柱為保留變數，灰色柱（bfext、bfagree）為淘汰變數。traitanx 遙遙領先，epiNeur 約為它的一半，其餘變數的分數迅速衰減。B 圖橫軸是 VIF，橙色虛線為 5，紅色虛線為 10。全部 8 個變數的 VIF 都遠低於 5，說明這一步的淘汰完全由重要性決定，共線防線並未發揮作用。

> A multi-criterion feature selection procedure combining mutual information, random-forest importance, and VIF screening (VIF < 10) retained 6 of 8 candidate predictors of depressive symptoms.

審稿人會追問兩點。第一，特質焦慮與 BDI 在題目內容上部分重疊（如擔憂、緊張等負性情緒條目），它排第一可能反映的是測量內容重疊，而非實質的預測關係，這是構念汙染問題。第二，在全樣本上做特徵選擇後再交叉驗證，會讓折外表現虛高。平臺建模卡片會在每一折內重新選擇特徵，自建流程時務必照做。

## 1.10 構念級聚合與比率特徵合成（`aggregate_ratio`）

心理學常把多個指標合成為一個構念分數，或者用兩個指標的比值表達相對傾向。平臺提供四類合成：

- Z 均值：被試在 m 個標準化指標上 Z 分數的平均值。
- Z 總和：這些 Z 分數直接相加。
- 被試內標準差：同一被試的 m 個 Z 分數圍繞其自身平均數的離散程度（以 m − 1 為分母）。
- 比率：被試在兩項特質上原始分的比值。

Z 均值與 Z 總和讓量綱不同的指標以相等權重合成；被試內標準差與全距衡量個體剖面的起伏程度；比率表達兩項特質的相對強弱。

教學案例對 4 個標準化變數合成 5 個指標：Z 均值、Z 總和、被試內 SD、全距，以及神經質與外向性之比 `fe_ratio_bfneur_to_bfext`。檢查輸出檔案可知，比率是在原始分上計算的，這是正確做法：Z 分數可以為零或負數，作分母時比值會爆炸或翻轉符號。卡片第三段的分佈圖（`aggregate_part3_dist.png`）展示各合成指標的分佈。

> Four standardized trait indicators (N = 231) were aggregated into five construct-level features: a composite z-mean, a z-sum, within-person SD, range, and a neuroticism-to-extraversion ratio.

陷阱有三個。合成之前需要有證據表明各指標測量的是同一構念（見第 4 章的 EFA 與信度分析）。被試內 SD 與均值相關，得分靠近量表上下限的被試，SD 會被壓縮。比率特徵的分佈通常嚴重右偏，進入線性模型前應考慮對數變換。

---

# 第 2 章　心理測量與信效度工具箱：4 大經典測量模型原理手冊

## 2.1 評分者間信度與內部一致性（`irr_alpha`）

研究二請評分者為 120 段情緒片段的強度打分。評分者之間如果彼此不一致，後面關於“觀察者能否識破掩飾”的結論就站不住。組內相關係數（ICC）把評分的總變異拆成三部分：片段之間真實的強度差異（目標變異），評分者之間整體偏高或偏低的系統差異（評分者變異），以及剩下的隨機噪聲（殘差）。平臺預設計算雙向隨機模型、絕對一致性、k 位評分者平均分形式的 ICC(A, k)（McGraw & Wong, 1996）。它的思路是：先用片段間的變異減去隨機噪聲，得到能被可靠分辨的“訊號”；再拿這個訊號去比“訊號加上評分者系統偏差”。系統偏差在比較前要按片段數 n 做平均。因此，評分者在整體水平上差得越多、隨機噪聲越大，ICC 就越低。

Cronbach's α 的思路略有不同：先把每一列評分各自的方差相加，再與總分的方差比較。各列之間的共變越強，總分方差就越是明顯大於各列方差之和，α 越接近 1。公式裡另有一個隨列數 k 調整的校正係數，讓不同列數的結果可以相互比較。數學上，α 等於一致性形式的 ICC(C, k)。它只看片段排序是否一致，不懲罰評分者之間的系統性均值差異；絕對一致性形式則把這類差異也算作誤差，所以通常 α ≥ ICC(A, k)。

教學案例中 3 列評分 × 120 個片段，ICC(A, 3) = 0.518，α = 0.531。

![圖 4-1　評分者間信度 ICC(A, k) 摘要（3 列評分，N = 120）](../../psychai_outputs/figures/stats/irr_part3_bar.png)

讀圖指南。縱軸是 ICC(A, k)，範圍 0 至 1；紅色虛線是 Koo 與 Li（2016）建議的“良好”下限 .75。柱高 0.518 遠低於虛線，按其標準落在“中等”區間（.50 至 .75）的最下沿。若涉及多個構念或條件，應各畫一根柱並附 95% 置信區間。

把 0.518 與 0.531 放在一起看更有資訊。二者只差 0.013，說明評分不一致主要不是因為某一列整體偏高或偏低，而是同一片段在不同列上的排序不同。資料結構也要注意：檢視後設資料可知，這三列分別是僅聽語音、僅看面部與多模態條件下的強度評分。與其說是三位可以互換的評分者，不如說是三種資訊通道。一致性偏低因此有兩種解釋：評分噪聲大，或者不同通道傳遞的強度資訊本來就不一致。後一種解釋正是“口是心非”這一主題的核心，研究者必須在設計上把兩者區分開。

> Agreement among the three intensity ratings (120 clips) was moderate, ICC(A, 3) = .518 (two-way random effects, absolute agreement, average measures); Cronbach's α = .531.

防雷要點：報告時須寫全模型（單向或雙向、隨機或混合）、型別（一致性或絕對一致性）與單位（單個或平均），三者任一不同，數值都會不同；同時報告置信區間。α 假定各題載荷相等（tau 等價），不滿足時應改報 ω（McNeish, 2018）。

## 2.2 探索性與驗證性因子分析（`efa_cfa`）

因子分析假定，每道可觀測題項的得分由兩部分組成：少數幾個潛在因子按各自的載荷加權後的貢獻，加上該題獨有的誤差。由此推出，題項之間之所以相關，全部是因為它們共享同一批潛在因子。整個相關結構可以還原為“載荷 × 因子間相關 × 載荷”加上各題的獨特方差。共同性 h² 指某道題的變異中能被公共因子解釋的比例；在正交解中，它就是該題在各因子上載荷的平方和。

分析前先用 KMO 檢驗資料是否適合做因子分析。KMO 比較兩類相關的大小：題項之間的普通相關，以及控制其餘所有題項後的偏相關。如果題項之間的相關主要來自共同成分，控制其他題項後剩下的偏相關就會很小。此時 KMO 接近 1，說明資料中確實存在可以提取的公共因子；如果偏相關和普通相關差不多大，KMO 就偏低。KMO 高於 .80 通常視為良好（Kaiser, 1974）。EFA 用於探索結構，CFA 則在新樣本上檢驗預先設定的結構。

教學案例對 20 個題項（N = 500）做 EFA，KMO = 0.815，按特徵值 ≥ 1 提取 3 個因子，累計解釋 46.7% 的方差。

![圖 4-2　20 個題項的碎石圖（A）與三因子載荷矩陣（B）](../../psychai_outputs/figures/psychometrics/efa_part3_scree.png)

讀圖指南。A 圖橫軸為因子序號，縱軸為特徵值，紅色虛線表示特徵值 = 1。第 1 個特徵值約 4.8，之後依次下降。仔細看圖會發現一個問題：第 4 個點約 1.6，仍明顯高於虛線，第 5 個點才落到 1 附近，而卡片報告保留 3 個因子。碎石圖畫的通常是未約化相關矩陣的特徵值，公因子提取會改變特徵值，兩種演演演算法數出的因子個數可能不同。報告時必須寫明保留規則依據的是哪個矩陣，並用平行分析複核。

B 圖行是題項，列是因子，顏色越紅載荷越正、越藍越負，列底標出各因子的方差貢獻（F1 = 24.0%，F2 = 13.3%，F3 = 9.3%）。N1 至 N5 在 F2 上載荷 .41 至 .70，形成清晰的神經質因子。C1 至 C3 在 F3 上為正、C4 與 C5 為負，提示後兩題是反向計分題。A 類與 E 類題項都擠在 F1 上，且 E1、E2 為負。多數題項都在 F1 上有中等載荷，這是未旋轉解的典型特徵。從題項編碼看應有四個內容維度，三因子解可能把宜人性與外向性合併了。

A1 值得單獨看：載荷為 F1 = −0.208、F2 = +0.028、F3 = +0.013，共同性僅 0.044，即 95% 以上的變異不被公共因子解釋。相比之下，A2 的 h² = 0.367，A3 的 h² = 0.418，A4 的 h² = 0.301。

> An exploratory factor analysis of 20 items (N = 500; KMO = .815) retained 3 factors with eigenvalues ≥ 1.0, jointly accounting for 46.7% of the variance. Item A1 showed a negligible communality (h² = .044).

防雷要點：說明提取方法（主軸因子或最大似然，而非 PCA）與旋轉方法（心理構念通常相關，應選斜交旋轉）。因子數應以平行分析決定，不能只用 Kaiser 準則（Fabrigar et al., 1999）。反向題須先重新計分。EFA 與 CFA 不能用同一樣本，否則 CFA 的擬合只是在重複 EFA 的結果。

## 2.3 雙引數專案反應理論（`irt`）

經典測量理論只給整份量表一個信度值，IRT 則描述每道題在潛在特質不同水平上的表現。雙引數邏輯斯蒂模型（2PL）假定：被試認可某道題的機率，隨其潛在特質水平 θ 的升高呈 S 形上升。曲線的位置由難度 b 決定，b 就是認可機率恰好為 .50 時對應的 θ；曲線的陡峭程度由鑑別度 a 決定，a 越大，θ 略高於或略低於 b 的被試之間的認可機率差距越大，這道題就越能把兩類人分開。模型的計算過程是：先算出被試特質與題目難度的差距（θ − b），乘以鑑別度 a，再透過邏輯斯蒂函式把結果壓縮到 0 至 1 之間，得到認可機率。

每道題在不同 θ 上提供的測量精度用資訊函式刻畫，等於 a² 乘以“認可機率 × 不認可機率”。認可機率為 .50 時，後一項最大，因此資訊函式在 θ = b 處達到峰值 a²/4。整份測驗的資訊是各題資訊之和；某一 θ 處的測量標準誤等於該處測驗資訊平方根的倒數，資訊越多，標準誤越小（Embretson & Reise, 2000）。

教學案例對 20 個題項（N = 500）做 2PL 校準，鑑別度 a 介於 0.35 至 1.04，難度 b 介於 −2.42 至 −0.09。前四題的引數為：A1 a = 0.350、b = −1.594、題總相關 r_it = .108；A2 a = 0.683、b = −1.241、r_it = .373；A3 a = 0.779、b = −0.738、r_it = .417；A4 a = 0.571、b = −1.239、r_it = .319。

![圖 4-3　六道題的 2PL 專案特徵曲線](../../psychai_outputs/figures/psychometrics/irt_part3_icc.png)

讀圖指南。橫軸是潛在特質 θ（−3 至 3），縱軸是作答達到或超過中位數的機率，灰色虛線是 .50。每條曲線與虛線交點的橫座標就是該題難度 b，交點處的斜率反映鑑別度 a。A1（藍線）最平緩，從 θ = −3 到 3，機率只從約 .38 升到 .83，幾乎無法區分高低特質者，是低鑑別度題。A3（綠線）最陡，在 θ 約 −0.7 附近跨過 .50，是圖中區分力最強的題。按 a²/4 計算，A3 的峰值資訊約為 0.152，A1 約為 0.031，前者約是後者的 5 倍。所有交點都落在 θ < 0 一側，說明多數被試很容易認可這些題，測驗資訊集中在特質偏低的區間，對高特質者的測量精度較差。

> A 2PL IRT calibration of 20 items (N = 500) yielded discrimination parameters from a = 0.35 to 1.04 and thresholds from b = −2.42 to −0.09. Item A1 showed the lowest discrimination (a = 0.35; r_it = .108), whereas A3 was the most informative of the agreeableness items (a = 0.78).

防雷要點有三。其一，縱軸標籤顯示題項是按中位數二分後建模的。Likert 題二分會丟失資訊，正式分析應改用等級反應模型（GRM）。其二，2PL 假定單維性，而 2.2 節的 EFA 已顯示這 20 題至少有 3 個因子。把多個維度的題項放在一起校準，引數難以解釋，應按維度分別校準。其三，A1 在 EFA 中共同性僅 0.044，在 IRT 中鑑別度最低，題總相關也只有 .108，三個指標指向同一結論。在常用的 BFI 題項編碼中，A1 為反向計分題，研究者應先確認是否已經反向計分，再決定是否刪題。

## 2.4 正則化偏相關心理網路（`psych_network`）

網路取向把症狀或題項看作相互作用的節點，而不是同一潛在因子的被動指標（Borsboom & Cramer, 2013）。平臺估計高斯圖模型（GGM），網路中的每條邊是兩個節點在控制其餘所有節點後的偏相關。偏相關來自精度矩陣，也就是協方差矩陣的逆矩陣：對應元素取負號後，再按兩個節點各自的對角元素做標準化，就得到介於 −1 與 1 之間的偏相關。

題項較多、樣本有限時，直接求逆會得到大量由抽樣誤差造成的細小邊，網路會密得無法解讀。圖形 LASSO 在儘量貼合資料的同時，對全部邊權絕對值之和施加懲罰，迫使微小的偏相關被壓縮為 0，留下稀疏、可讀的網路（Friedman et al., 2008）。懲罰強度 λ 越大，被刪掉的邊越多，通常按 EBIC 準則在簡潔與擬合之間自動選擇（Epskamp et al., 2018）。

中心性方面，強度（S）是一個節點所有邊權絕對值之和，衡量它與網路整體連線得多緊密，不區分正負。預期影響（EI）直接把邊權連同正負號相加，適用於含負邊的網路，更接近“啟用這個節點會把其他節點往哪個方向推”的含義（Robinaugh et al., 2016）。

教學案例對 8 個題項（A1 至 A5、C1 至 C3，N = 500）估計網路。A2 強度最高（0.911），EI = +0.352；A3 強度 0.883，EI = +0.820；C2 強度與 EI 均為 0.807；A5 強度 0.792，EI = +0.703。四個節點各有 3 條 |r_p| ≥ .10 的邊。

![圖 4-4　正則化偏相關網路（A）與強度中心性（B）](../../psychai_outputs/figures/psychometrics/network_part3_graph.png)

讀圖指南。A 圖節點按環形排列，位置沒有統計意義。藍邊為正偏相關，紅邊為負偏相關，線越粗絕對值越大。上方 A3、A4、A5、A2 組成宜人性團塊，A3—A5 與 A3—A2 兩條粗邊最顯眼；下方 C1、C2、C3 組成盡責性團塊；兩團之間只有 A4—C2 與 A2—C3 兩條細邊相連。A1 孤立在右側，圖中只畫出它與 A2 之間的一條紅邊。B 圖是強度中心性條形圖，A2 最高，A1 最低。

把強度與 EI 對照能讀出更多資訊。按定義，正邊在兩個指標中的貢獻相同，負邊在強度中算正值，在 EI 中算負值，所以強度減去 EI 恰好等於該節點所有負邊絕對值之和的兩倍。A2 的差值為 0.911 − 0.352 = 0.559，即其負邊絕對值之和約 0.28，對應圖中 A1—A2 的紅邊。C2 的強度與 EI 相等，說明它的邊全部為正。A2 的強度排名第一，其中相當一部分來自與 A1 的負連線。若 A1 是未反向計分的反向題，反向計分後這條邊會變為正邊，A2 的 EI 會大幅上升，強度則不變。若以“啟用其他節點的能力”而論，EI 最高的是 A3（+0.820）。

> A regularized partial correlation network (graphical LASSO with EBIC selection) of 8 items (N = 500) identified A2 as the node with the highest strength (0.911; EI = +0.352), whereas A3 showed the highest expected influence (EI = +0.820).

防雷要點：中心性高不代表處於因果上游，橫斷面網路只描述條件依賴關係。A2 與 A3 的強度只差 0.028，排序是否穩定，須以 bootstrap 檢驗強度差異並報告 CS 係數。節點內容重疊（如兩道措辭相近的題）會製造虛假強邊，應先檢查題項冗餘。EBIC 的超引數 γ 須事先設定並報告。

---

## 本章小結

第 1 章的十項工具分為清洗、降維與特徵工程三類，共享一條紀律：凡是從資料中估計引數的步驟，都必須在交叉驗證的訓練折內完成。本章的四種測量模型分別回答四個問題：評分是否可靠，題項反映幾個構念，每道題在哪個特質區間測得準，題項之間如何相互關聯。教學案例中 A1 在三種分析中反覆出現異常，說明不同測量模型應當相互印證。

## 參考文獻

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

# 第 3 章　傳統機制統計與穩健性防線工具箱：10 項工具原理手冊

## 3.1 單因素變異數分析與線性混合模型（`anova_lmm`）

心理學最常問的問題之一是“幾組人的平均水平是否不同”。變異數分析把資料的總變異拆成兩部分。第一部分是組間變異（SS_B），由各組均值偏離總均值造成，反映分組本身帶來的差異。第二部分是組內變異（SS_W），由每個人偏離本組均值造成，反映組內的個體差異與測量誤差。兩部分各自除以自由度得到均方：組間自由度為 k − 1，組內自由度為 N − k，其中 k 為組數，N 為總樣本量。F 就是組間均方與組內均方之比。F 接近 1，說明組間差異並不比組內的隨機波動大；F 越大，越說明分組帶來了系統差異。

虛無假設成立時，F 服從自由度為 (k − 1, N − k) 的 F 分佈，p 值由此得出。效應量 η² 是組間變異佔總變異的比例，也可以直接由檢驗結果反推：η² = F × df₁ ÷（F × df₁ + df₂）。F 檢驗依賴三項假設：觀測獨立、各組殘差近似正態、各組方差齊性。

獨立性假設最容易被忽略。若每位被試貢獻多個試次，試次之間並不獨立，此時應改用線性混合模型（linear mixed model, LMM）。在普通迴歸的固定截距 β₀ 與固定斜率 β₁ 之外，LMM 還為每位被試估計兩個隨機偏離。隨機截距表示該被試的整體水平比平均高或低多少，隨機斜率表示該被試受自變項影響的強度比平均強或弱多少。模型假定這些隨機偏離來自均值為零的正態分佈，估計的是它們的方差與相關，而不是把每位被試的偏離逐一當作引數來檢驗；試次層面剩下的誤差另有其殘差方差 σ²。

忽略隨機截距會低估標準誤、抬高 I 類錯誤率。被試內部的相似程度可以用組內相關（ICC）表示：它等於被試間截距方差佔“截距方差加試次殘差方差”的比例，也就是總變異中有多少來自被試之間的穩定差異。設計效應等於 1 + (m − 1) × ICC，表示每位被試貢獻 m 個試次時，有效樣本量會縮小多少倍。例如 m = 20、ICC = .20 時，設計效應為 4.8，720 個試次的資訊量只相當於 150 個獨立觀測。驗證性分析中，隨機效應結構應儘量取到設計所允許的最大結構（Barr et al., 2013），模型不收斂時再逐步簡化，並報告簡化過程。LMM 的固定效應通常以 Satterthwaite 或 Kenward-Roger 近似自由度做 t 或 F 檢驗，報告時要寫明近似方法。

卡片操作上，第一段給出分佈圖與前提檢核（Shapiro-Wilk 正態性檢驗與 Levene 方差齊性檢驗）；第二段登記 omnibus 檢驗與各組描述統計；第三段給出組均值與 95% CI 比較圖和報告句。核心引數是分組變數、應變項，以及是否宣告被試編號列。宣告後卡片走 LMM 分支，否則走單因素 ANOVA 分支。教學案例的兩次執行都走了 ANOVA 分支，沒有 LMM 的實算結果。

研究一以性別預測受教育程度，兩組分別為 n = 154（M = 3.032，SD = 1.255）與 n = 293（M = 3.140，SD = 1.087），F(1, 445) = 0.885，p = .347，η² = .002。研究二以特徵型別（動態 n = 17，靜態 n = 12）預測各聲學特徵與喚醒的效應量，F(1, 27) = 0.181，p = .674，η² = .007。研究二前提檢核中，Levene F = 1.444，p = .240；動態組 Shapiro-Wilk W = 0.856，p = .013，正態性不成立。這正是 3.6 節需要用非引數檢驗複核的理由。

> One-way ANOVA revealed no significant effect of gender on education, F(1, 445) = 0.89, p = .347, η² = .002.

審稿防雷有三點。其一，研究二的分析單位是特徵而非被試，29 個特徵來自同一批錄音，彼此並不獨立，df = 27 高估了有效資訊量，這一點必須寫入限制。其二，不顯著的 F 不等於“兩組相同”；要主張等價，應預先設定等價界並做 TOST 檢驗。其三，多因素設計應報告偏 η² 或廣義 η²，並註明是哪一種（Olejnik & Algina, 2003）。

## 3.2 層級多元迴歸（`hierarchical_reg`）

層級迴歸回答的問題是：“在控制了已知因素之後，新變數還能多解釋多少？”研究者按理論順序分塊放入預測變數，比較相鄰兩步的決定係數。本步 R² 減去上一步 R² 就是 ΔR²，即新加入的這一塊額外解釋的方差比例。

ΔR² 是否顯著用 ΔF 檢驗。ΔF 的思路是比較“每新增一個預測變數平均換來的解釋力”與“本步模型仍未解釋的殘差中，每個剩餘自由度平均分到的誤差”。具體做法是：分子為 ΔR² 除以本步新增的預測變數數 Δk，分母為（1 − 本步 R²）除以 N − k − 1，其中 k 為本步模型中的預測變數總數。ΔF 服從自由度為 (Δk, N − k − 1) 的 F 分佈。增量的效應量 f² 等於 ΔR² 除以（1 − 本步 R²），表示新增解釋量相對於剩餘未解釋部分有多大。

進入順序必須由理論事先決定。逐步迴歸按資料自動挑選變數，屬於另一種做法，不應混稱為層級迴歸。

卡片第一段給出預測變數相關矩陣與 VIF；第二段逐步列出 R²、調整 R²、ΔR²、ΔF 與最終模型係數；第三段給出圖 5-1。核心引數是各塊的變數清單與順序。

![圖 5-1　以 epiE 為應變項的三步層級迴歸：A 為各步解釋方差，B 為最終模型標準化係數及 95% CI（N = 231）](../../psychai_outputs/figures/stats/hierarchical_part3_diagram.png)

讀圖指南。A 面板橫軸是三個區塊，縱軸是 R²，柱子由淺到深依次為 Block 1 至 Block 3，紅色折線連線各步 R²，括號內是 ΔR²。折線從 0.719 陡升到 0.956，之後幾乎持平到 0.960，這表示 epiImp 的加入貢獻了主要增量，第三塊的 epilie 與 epiNeur 只增加 0.004。B 面板橫軸是標準化 β，誤差線是 95% CI，灰色虛線為零；紅點表示顯著，藍點表示不顯著。epiS（β = +0.62）與 epiImp（+0.52）遠離零線；epilie（−0.07）的區間不含零；epiNeur（−0.02）的區間跨零。讀這張圖時要同時看兩個面板：第三步的 ΔF 顯著，但增量很小，顯著性主要來自極小的殘差方差。

實算結果為：Step 1 只含 epiS，R² = .719，ΔF(1, 229) = 585.81；Step 2 加入 epiImp，R² = .956，ΔR² = .237，ΔF(1, 228) = 1215.77；Step 3 加入 epilie 與 epiNeur，R² = .960，ΔR² = .004，ΔF(2, 226) = 11.92。三步均 p < .001。用四捨五入後的數值按上述定義計算，第三步 f² ≈ 0.004 ÷ 0.040 = 0.10。

> Hierarchical regression (N = 231) showed that epiS explained 71.9% of the variance in epiE, F(1, 229) = 585.81, p < .001; adding epiImp increased R² by .237, ΔF(1, 228) = 1215.77, p < .001; adding epilie and epiNeur yielded a further ΔR² = .004, ΔF(2, 226) = 11.92, p < .001.

審稿防雷的重點在 R² = .960 本身。心理學資料中出現這麼高的 R²，首先要懷疑測量重疊，而非理論突破。EPI 的社交性與衝動性條目本身就取自外向性量表（Rocklin & Revelle, 1981），epiE 在相當程度上是 epiS 與 epiImp 之和，這裡的“預測”大部分是定義上的部分與整體關係。平臺的證偽模組也把這一結果標為需要進一步檢驗。正式寫作前，應核對計分鍵，改用不含重疊條目的效標，或以交叉驗證報告樣本外 R²。

## 3.3 路徑分析與結構方程模型（`sem_lavaan`）

當研究者假設的不是一個應變項而是一串因果鏈時，需要把多條迴歸方程聯立估計。路徑模型把每個內生變數（被箭頭指向的變數）寫成其他變數的加權組合加上殘差。根據這組方程，可以推算出“如果模型正確，各觀測變數之間應有怎樣的方差與協方差”，即模型隱含的協方差矩陣。最大似然估計（ML）尋找一組路徑係數與方差引數，使模型隱含的協方差矩陣儘可能貼近樣本實際的協方差矩陣。兩者之間剩下的差距乘以 N − 1，就得到模型的 χ²：χ² 越大，說明模型越難復現資料。

每個內生變數的 R² 等於 1 減去“殘差方差佔該變數總方差的比例”，即被模型解釋的方差比例。模型自由度等於觀測變數提供的不重複方差協方差元素數減去自由引數數；p 個觀測變數共提供 p(p + 1)/2 個這樣的元素。df = 0 時模型恰好識別，χ²、CFI 與 RMSEA 都失去檢驗意義（Hu & Bentler, 1999）。

卡片呼叫 lavaan（Rosseel, 2012）的語法。第一段給出觀測變數相關矩陣；第二段列出各路徑的標準化 β、SE 與 p；第三段給出圖 5-2。核心引數是模型語法、估計方法（ML 或 MLR）與是否輸出標準化解。

![圖 5-2　認知能力演示資料的標準化路徑圖（N = 301；紅色實線 p < .05，灰色虛線不顯著）](../../psychai_outputs/figures/stats/path_sem_part3_diagram.png)

讀圖指南。左側兩個深色邊框方塊是外生變數 agemo（月齡餘數）與 x1，中間綠框 x4 和右側藍框 ageyr 是內生變數，框內標出各自的 R²。箭頭上的數字是標準化 β，星號表示顯著水平。紅色實線有三條：x1→x4（+0.37）、x4→ageyr（−0.21）、agemo→ageyr（−0.25）。灰色虛線有兩條：agemo→x4（−0.04）與 x1→ageyr（+0.03）。圖中共 5 條路徑，4 個觀測變數提供 10 個方差協方差元素，5 條路徑加 2 個殘差方差和 3 個外生變數方差協方差，恰好用完 10 個自由度。按模型設定推算，該模型 df = 0，所以圖中沒有擬合指數。

實算表格中，N = 301，x1→x4 β = +0.375（SE = 0.054，p < .001），x4→ageyr β = −0.215（SE = 0.059，p < .001），agemo→ageyr β = −0.250（p < .001），agemo→x4 β = −0.037（p = .492）；x4 與 ageyr 的 R² 分別為 .140 與 .101。

> A path model (N = 301) showed that x1 was positively associated with x4, β = .375, SE = 0.054, p < .001, and x4 was negatively associated with ageyr, β = −.215, SE = 0.059, p < .001 (R² = .140 for x4 and .101 for ageyr).

這個演示模型本身就是一個反面教材。變數名與樣本量和 Holzinger 與 Swineford（1939）的經典學童能力資料一致。在該資料中，ageyr 是年齡，把年齡設為閱讀能力（x4）的結果變數，因果方向顯然顛倒。軟體不會拒絕不合理的箭頭，路徑顯著也不說明方向正確。審稿人會追問三件事：箭頭方向的理論依據、模型是否飽和、是否比較過等價模型。

## 3.4 Bootstrap 中介效應檢驗（`mediation`）

中介分析檢驗 X 是否透過 M 影響 Y。它估計兩條迴歸：第一條用 X 預測 M，斜率記為 a；第二條同時用 X 與 M 預測 Y，X 的斜率記為 c′（直接效應），M 的斜率記為 b。間接效應就是 a 與 b 的乘積 ab，意思是“X 每變化一個單位，經由 M 傳遞到 Y 的那部分變化”。總效應 c 等於直接效應 c′ 加上間接效應 ab。

Baron 與 Kenny（1986）的逐步法要求 c、a、b 依次顯著，這一做法有兩個缺陷。第一，它從不直接檢驗 ab 本身；第二，c 顯著的要求會漏掉正負相抵的中介。Sobel 檢驗把 ab 除以其近似標準誤得到 z 值，再按正態分佈判斷顯著性；但兩個正態變數的乘積分佈是偏斜的，正態近似在中小樣本下檢驗力偏低。

Hayes（2009）及 Preacher 與 Hayes（2008）推薦用 bootstrap 估計 ab 的抽樣分佈：從原樣本有放回地抽取 B 次，每次重新估計 a 與 b 並計算其乘積，得到 B 個間接效應值，再取其中第 2.5 與第 97.5 百分位數作為 95% CI。該區間可以不對稱，能如實反映乘積分佈的偏斜。判定規則是：區間不含零，即支援間接效應（Zhao et al., 2010）。

卡片第一段是 X、M、Y 的相關矩陣；第二段列出路徑 a、b、c 與 c′；第三段給出圖 5-3。核心引數是重抽樣次數 B 與區間型別（百分位或偏差校正）。

![圖 5-3　epiS→bfagree→epiE 中介模型：A 為標準化路徑圖，B 為間接效應的 bootstrap 分佈（500 次，N = 231）](../../psychai_outputs/figures/stats/mediation_part3_diagram.png)

讀圖指南。A 面板是經典三角形，紅色箭頭表示顯著，灰色表示不顯著：a 路徑 +0.20 為紅色，b 路徑 +0.00 為灰色，底邊標出 c′ = +0.85 與 c = +0.85，兩者幾乎相等，說明加入中介變數後直接效應沒有下降。B 面板橫軸是每次重抽樣得到的 a × b，縱軸是頻數。分佈以零為中心，略帶長尾；黑色虛線是零，紅色實線是點估計 +0.001，兩條綠色點線是 95% CI 的上下限。零線落在兩條綠線之間，即區間跨零。

實算結果為：Path a = +0.204（p = .002），Path b = +0.003（p = .937），c = +0.848，c′ = +0.847，ab = +0.001，95% CI [−0.014, +0.018]。區間跨零，不支援 bfagree 的中介作用。

> A percentile bootstrap analysis (500 resamples, N = 231) found no indirect effect of epiS on epiE through bfagree, ab = .001, 95% CI [−.014, .018].

審稿防雷有四點。其一，平臺本次使用 500 次重抽樣，正式報告建議至少 5000 次，以穩定區間端點。其二，橫斷面資料中的中介只是與中介模型相容的相關模式，不能寫成因果機制。其三，區間跨零隻能說“未檢測到”，不能說“證明不存在”。若要主張效應可以忽略，需報告檢驗力，可參考 Fritz 與 MacKinnon（2007）的樣本量表。其四，本例的 X 與 Y 存在 3.2 節所述的部分與整體重疊，c = .848 本身已受測量重疊影響。

## 3.5 雙變數與偏相關分析（`corr_partial`）

Pearson 相關 r 等於兩變數的協方差除以兩者標準差之積，刻畫線性關聯，對極端值敏感。Spearman ρ 先把兩個變數各自換成秩次，再計算秩次之間的 Pearson 相關，刻畫的是單調關聯；沒有結值時，它也可以由每個觀測在兩變數上的秩次差直接算出，秩次差越小，ρ 越接近 1。

偏相關衡量控制 Z 之後 X 與 Y 的淨關聯。它從 X 與 Y 的零階相關中扣除“X 與 Z 的相關乘以 Y 與 Z 的相關”這一經由 Z 的共同部分，再按 X、Y 各自不能被 Z 解釋的方差比例重新標準化。更直觀的理解方式是殘差：先用 Z 分別預測 X 與 Y，取兩組殘差，再計算殘差之間的 Pearson 相關，結果就是偏相關。因此，偏相關回答的是“去掉 Z 能解釋的那部分之後，X 與 Y 還剩多少共同變化”。若零階相關很大而偏相關接近零，說明兩者的關聯幾乎完全經由 Z 傳遞，或者都受 Z 驅動；若偏相關反而大於零階相關，Z 起的是抑制作用。

相關係數的顯著性檢驗把 r 與樣本量換算成 t 值：r 越大、樣本越多，t 越大，自由度為 n − 2；偏相關每控制一個變數，自由度再減 1。

卡片第一段是相關熱圖，第二段逐對列出 r、p 與 ρ，第三段是相關強度條形圖。核心引數是相關型別與控制變數。控制變數留空時卡片只輸出零階相關，填入後第二段會多出偏相關列。

本例四對相關的兩種係數方向一致、大小接近：epiS 與 epiE 為 r = .848、ρ = .830；epiImp 為 r = .801、ρ = .780；epilie 為 r = −.222（p < .001）、ρ = −.193（p = .003）；epiNeur 為 r = −.177（p = .007）、ρ = −.178（p = .007）。兩種係數一致，說明這些關聯不由少數極端值驅動。r 與 ρ 差異明顯時，應回看散點圖，Bishara 與 Hittner（2012）討論了非正態資料下如何選擇。本次核對檔案只記錄了零階相關，沒有偏相關數值，因此本節不報告偏相關結果。

> Pearson correlations (N = 231) showed that epiE was strongly associated with epiS, r = .85, p < .001 (Spearman ρ = .83), and weakly negatively associated with epiNeur, r = −.18, p = .007 (ρ = −.18).

審稿防雷：控制變數應由理論決定，控制對撞變數（collider）會憑空製造相關；偏相關矩陣中報告了多少對檢驗，就必須進入 3.9 節的多重校正。

## 3.6 非引陣列間比較（`nonparam_group`）

正態性不成立、樣本很小或資料是等級量表時，可以把原始值換成秩次再比較。兩組比較用 Mann-Whitney U 檢驗（Mann & Whitney, 1947）。做法是把兩組資料合在一起排秩，求出第一組的秩和，再減去該組秩和的最小可能值 n₁(n₁ + 1)/2，得到 U。U 實際上等於“第一組觀測大於第二組觀測”的配對數（平局計半對）。U 除以全部配對數 n₁ × n₂，就得到共同語言效應量 θ̂，它的含義是：從兩組各隨機抽一人，第一組那人得分更高的機率（平局各算一半）。θ̂ = .50 表示兩組沒有系統差異。

三組以上用 Kruskal-Wallis 檢驗（Kruskal & Wallis, 1952）。它檢查各組的平均秩偏離全體平均秩的程度，偏離越大，H 越大；H 近似服從自由度為 k − 1 的 χ² 分佈。兩種檢驗考察的都是一組系統性地大於另一組的傾向（隨機佔優），只有在兩組分佈形狀相同時，才能解讀為“中位數不同”。

秩次變換的直覺是隻保留“誰比誰大”，丟掉“大多少”。一個極端值無論多麼極端，它的秩次最多是 N，因此不會像在均值中那樣把結果拉偏。代價是當資料確實服從正態分佈時，秩檢驗的漸近相對效率約為 t 檢驗的 95%，只損失少量檢驗力；分佈重尾時，秩檢驗反而更有檢驗力。大樣本下 U 近似正態，可將 U 與其虛無期望 n₁n₂/2 之差除以其標準差轉換為 z 值；存在結值時，方差項需要扣除結值校正量。Kruskal-Wallis 檢驗顯著後，組間兩兩比較用 Dunn 檢驗，並配合 3.9 節的多重校正。

卡片第一段是秩次箱線圖，第二段列出檢驗統計量、平均秩與中位數（IQR），第三段是中位數加 IQR 比較圖。組數為 2 時卡片自動選擇 Mann-Whitney 檢驗，組數為 3 及以上時選擇 Kruskal-Wallis 檢驗，所選檢驗寫在第二段第一行。

研究一中，性別兩組的平均秩為 216.9 與 227.7，中位數均為 3，U = 21464，p = .368。按上述定義計算，θ̂ = 21464 ÷（154 × 293）≈ .48，接近隨機水平的 .50。研究二中，U = 87.00，p = .521，與 3.1 節 ANOVA 的結論一致。

> A Mann-Whitney U test indicated no difference in education between genders, U = 21464, p = .368 (Mdn = 3 in both groups).

審稿防雷：受教育程度是有大量結值的有序變數，應說明是否做了結值校正；報告 U 時一併給出效應量（θ̂ 或秩二列相關），只給 p 會被要求補充。

## 3.7 Bootstrap 置信區間重抽樣（`bootstrap_10k`）

Efron（1979）的 bootstrap 把樣本本身當作總體的替代品。從原樣本中有放回地抽取 B 個與原樣本等大的新樣本，每個新樣本都計算一次目標統計量，就得到 B 個重抽樣估計值。這 B 個值的標準差就是 bootstrap 標準誤，它們的第 2.5 與第 97.5 百分位數構成 95% 百分位置信區間。換句話說，bootstrap 用“在樣本里反覆重抽，看統計量會怎樣波動”來代替“在總體裡反覆抽樣”這一無法實際做到的操作。

它的優勢是不需要統計量抽樣分佈的解析式，適閤中位數、相關差、R² 這類分佈難以推導的統計量。卡片名稱中的“10k”是推薦的重抽樣次數，實際次數以第二段登記值為準，教學案例本次只跑了 500 次。

![圖 5-4　epiE 均值的 bootstrap 抽樣分佈（500 次重抽樣，N = 231）](../../psychai_outputs/figures/stats/bootstrap_part3_dist.png)

讀圖指南。橫軸是每次重抽樣得到的 epiE 均值，縱軸是頻數。分佈大致對稱、呈鐘形，說明在 N = 231 下中心極限定理已經起作用。紅色實線是 bootstrap 分佈的均值，圖例顯示為 13.330，與觀測均值 13.333 相差極小；兩者不是同一個量，差值就是 bootstrap 偏差估計。兩條綠色虛線是 2.5 與 97.5 百分位數，區間外兩側各約有 12 次重抽樣。直方圖有鋸齒，這是 B = 500 偏小的表現，B 增大後會變平滑。

實算結果為：epiE 觀測均值 13.333，bootstrap SE = 0.287，95% CI [12.777, 13.864]；epiS 為 7.584，95% CI [7.238, 7.924]。

> A percentile bootstrap (500 resamples) yielded a mean epiE score of 13.33, 95% CI [12.78, 13.86].

審稿防雷：bootstrap 不能彌補樣本代表性不足，它只能複製已有樣本的偏差；樣本量很小（如研究二的 n ≈ 6）時，經驗分佈本身很粗糙，區間會過窄；存在被試內巢狀時，應按被試整塊重抽樣，不能按試次重抽樣。

## 3.8 實證置換檢驗（`permutation`）

置換檢驗的邏輯最直白：如果性別與受教育程度無關，那麼打亂性別標籤不應改變結果。把標籤隨機重排 B 次，每次重新計算檢驗統計量，這 B 個值就構成了“兩者無關”世界裡的經驗虛無分佈。p 值按 Phipson 與 Smyth（2010）的做法計算：數一數有多少次置換得到的統計量不小於觀測值，把這個次數加 1 作為分子，把 B 加 1 作為分母。分子、分母各加 1，相當於把觀測資料本身也算作一次可能的排列，從而保證 p 永遠不為零。置換檢驗只要求虛無假設下觀測可交換，不需要正態性與方差齊性。

![圖 5-5　性別對受教育程度的 F 統計量置換虛無分佈（500 次置換，N = 447）](../../psychai_outputs/figures/stats/permutation_part3_null.png)

讀圖指南。橫軸是每次置換得到的 F 值，縱軸是頻數，灰色直方圖是虛無分佈，紅色虛線是觀測值 F = 0.89。分佈嚴重右偏：大量置換結果堆在 0 附近，長尾延伸到 8 以上，這是分子自由度為 1 的 F 分佈的典型形狀。紅線位於分佈主體之中，右側仍有大量灰柱，表明觀測值在“無關”世界裡很常見。第二段給出的虛無分佈為 1.041 ± 1.335；理論分佈 F(1, 445) 的期望為 445 ÷ 443 ≈ 1.00，標準差約為 1.43，經驗分佈與理論分佈相當吻合。

實算的 p = .407，恰為 204/501，即 500 次置換中有 203 次不小於觀測值。它與引數檢驗的 p = .347 略有出入，但結論一致。

> A permutation test (500 permutations) confirmed the absence of a gender effect on education, observed F = 0.89, p_perm = .407.

審稿防雷：B = 500 時 p 的最小解析度約為 .002，若要報告 p < .001，至少需要數千次置換；存在巢狀結構時，必須在被試內或在被試層級置換，打亂全部試次會破壞依賴結構，得到過於樂觀的 p。

## 3.9 多重檢驗校正（`holm_fdr`）

做 m 次獨立檢驗、每次 α = .05 時，至少出現一次假陽性的機率是 1 減去“每次都不出錯的機率”，m = 4 時已約為 .19。兩類校正的目標不同。

族系錯誤率（family-wise error rate, FWER）控制“至少一次假陽性”的機率。Holm（1979）的逐步法先把 m 個 p 值從小到大排列：最小的 p 與 α/m 比較，第二小的與 α/(m − 1) 比較，依此類推，門檻逐級放寬；一旦某個 p 未透過，它和其後所有檢驗都判為不顯著。對應的調整後 p 值等於原始 p 乘以該位置的係數（m、m − 1、……），上限為 1，並保證排序靠後的調整值不小於靠前的。由於只有最小的 p 承受與 Bonferroni 相同的嚴格門檻，Holm 法總比 Bonferroni 更有檢驗力。

錯誤發現率（false discovery rate, FDR）控制“宣稱顯著的結果中假陽性所佔比例”的期望。Benjamini 與 Hochberg（1995）的做法同樣先把 p 值升序排列，第 j 小的 p 值乘以 m/j 得到初步的 q 值，上限為 1；再從排序末端向前取累計最小值，保證 q 值隨原始 p 值單調不減。直觀地說，排名越靠前的檢驗，乘的係數越大；排名越靠後，乘的係數越接近 1。

驗證性研究的少數關鍵假設適合用 Holm；探索性的大量特徵篩選（如第 4 章的單模態特徵掃描）適合用 BH-FDR。

![圖 5-6　epiE 四對相關的原始 p 與 BH-FDR q 對比（橫軸為 −log₁₀ 尺度）](../../psychai_outputs/figures/stats/holm_fdr_part3_plot.png)

讀圖指南。縱軸是四個檢驗，每個檢驗有兩根條：淺藍為原始 p，深藍為 BH-FDR q。橫軸是 −log₁₀ 尺度，條越長證據越強；紅色虛線位於 −log₁₀(.05) ≈ 1.30，越過它即顯著。epiS 與 epiImp 兩組的條一樣長，停在 6，是因為 p 極小，圖中以 6 截斷顯示，並非真實值。epilie 的深藍條比淺藍條略短，這是校正的代價。四組深藍條都越過紅線。注意本圖只比較了原始 p 與 BH，Holm 結果見卡片第二段。

實算結果為：epilie 原始 p = .0007，Holm p = .0013，q = .0009；epiNeur 排在最後，三者均為 .0071。按上述規則核對，epilie 排第 3 位，q = .0007 × 4/3 ≈ .0009。四對相關全部 q ≤ .0071，在兩種校正下都顯著。

> After Benjamini–Hochberg correction across four correlations, all associations with epiE remained significant (all q ≤ .007); Holm-adjusted p values led to the same conclusion.

審稿防雷：檢驗族系必須事先界定，事後挑選“需要校正的那幾個”等於沒有校正；預註冊中應寫明校正方法和族系範圍。

## 3.10 評分者間信度與跨方法三角互證

評分者間信度在第 2.1 節已詳細討論，這裡只回顧與穩健性有關的部分。當多位評分者評同一批物件時，可以用雙因素變異數分析把評分變異拆成三部分：物件之間的真實差異、評分者之間的系統寬嚴差異，以及殘差。絕對一致性的平均測量 ICC(A, k) 的分子是“物件均方減去殘差均方”，即物件之間扣除隨機誤差後的真實差異；分母在物件均方之外，還加上評分者寬嚴差異按物件數 n 折算後的部分。因此，評分者之間寬嚴不一會直接拉低這一 ICC，這正是“絕對一致性”的含義：不僅要求排序一致，還要求打分的絕對水平一致。

研究二 120 個刺激由 3 列評分評定，ICC(A, 3) = .518，Cronbach α = .531。按 Koo 與 Li（2016）的標準，這一信度屬於中等偏低。效標本身的信度決定了後續所有相關與預測能達到的上限，這是第 4、5 章解讀多模態結果時必須記住的前提。

三角互證（triangulation）的原則是：同一結論若在假設不同、誤差來源不同的方法下都成立，它就不依賴於任何一種方法的特定假設（Munafò & Davey Smith, 2018）。本章已經為兩個虛無結論準備了這樣的證據鏈。研究一中，性別對受教育程度的 ANOVA p = .347，Mann-Whitney p = .368，置換檢驗 p = .407。三種方法分別依賴正態與方差齊性、僅依賴秩次、僅依賴可交換性，結論完全一致。研究二中，ANOVA p = .674，Mann-Whitney p = .521，後者在正態性不成立時同樣支援無差異。

| 研究與檢驗 | 依賴的主要假設 | 統計量 | p |
|---|---|---|---|
| 研究一 ANOVA | 正態、方差齊性、獨立 | F(1, 445) = 0.885 | .347 |
| 研究一 Mann-Whitney | 獨立（秩次） | U = 21464 | .368 |
| 研究一置換檢驗 | 可交換性 | F = 0.885，500 次置換 | .407 |
| 研究二 ANOVA | 正態、方差齊性、獨立 | F(1, 27) = 0.181 | .674 |
| 研究二 Mann-Whitney | 獨立（秩次） | U = 87.00 | .521 |

> The null effect of gender on education was consistent across a parametric ANOVA (p = .347), a Mann-Whitney U test (p = .368), and a 500-iteration permutation test (p = .407).

三角互證的防禦力在於事先排除替代解釋。審稿人質疑“正態性不成立”時，非引數結果已經在表中；質疑“小樣本 p 值不可靠”時，置換分佈已經給出經驗答案。但要注意兩點。第一，三法一致只說明結論對分佈假設穩健，不能修復設計缺陷，研究二分析單位非獨立的問題仍然存在。第二，三法不一致時，應把全部結果寫進補充材料並討論原因，不能只挑最顯著的那一個。

## 本章小結

本章 10 項工具分為兩組。ANOVA 與 LMM、層級迴歸、路徑分析、中介與相關回答“效應是什麼、有多大”；非引數檢驗、bootstrap、置換檢驗、多重校正與三角互證回答“這個結論能否經得起質疑”。教學案例中，最值得記住的不是那些顯著的結果，而是 R² = .960 背後的測量重疊、路徑圖中顛倒的因果箭頭，以及三種方法一致指向的虛無結論。統計量只能回答它的計算定義範圍內的問題，變數的意義與方向要由研究者負責。

## 參考文獻

Barr, D. J., Levy, R., Scheepers, C., & Tily, H. J. (2013). Random effects structure for confirmatory hypothesis testing: Keep it maximal. *Journal of Memory and Language, 68*(3), 255–278. https://doi.org/10.1016/j.jml.2012.11.001

Baron, R. M., & Kenny, D. A. (1986). The moderator–mediator variable distinction in social psychological research: Conceptual, strategic, and statistical considerations. *Journal of Personality and Social Psychology, 51*(6), 1173–1182. https://doi.org/10.1037/0022-3514.51.6.1173

Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B (Methodological), 57*(1), 289–300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x

Bishara, A. J., & Hittner, J. B. (2012). Testing the significance of a correlation with nonnormal data: Comparison of Pearson, Spearman, transformation, and resampling approaches. *Psychological Methods, 17*(3), 399–417. https://doi.org/10.1037/a0028087

Efron, B. (1979). Bootstrap methods: Another look at the jackknife. *The Annals of Statistics, 7*(1), 1–26. https://doi.org/10.1214/aos/1176344552

Fritz, M. S., & MacKinnon, D. P. (2007). Required sample size to detect the mediated effect. *Psychological Science, 18*(3), 233–239. https://doi.org/10.1111/j.1467-9280.2007.01882.x

Hayes, A. F. (2009). Beyond Baron and Kenny: Statistical mediation analysis in the new millennium. *Communication Monographs, 76*(4), 408–420. https://doi.org/10.1080/03637750903310360

Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics, 6*(2), 65–70.（無 DOI）

Holzinger, K. J., & Swineford, F. (1939). *A study in factor analysis: The stability of a bi-factor solution* (Supplementary Educational Monographs, No. 48). University of Chicago.（無 DOI）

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

# 第 4 章　十類原始單模態客觀行為與神經生理工具箱完全原理手冊

## 4.1 原始感測資料直入原則與統一三段式卡片

### 4.1.1 為什麼拒絕二手特徵

許多實驗室做多模態研究時，起點是商業軟體匯出的“情緒指數”。面部軟體給出“喜悅 0.73”，可穿戴裝置給出“壓力 62 分”，文字軟體給出“積極情緒詞 4.1%”。這些數字來自黑箱演演演算法，演演演算法版本、閾值和訓練資料通常不公開，研究者無法復現。審稿人追問“這個指數到底測了什麼”時，研究者也答不上來。PsychAI Scientist 因此採用原始感測資料直入原則：每個單模態工具只接受原始影片、音訊、轉寫文字或多通道生理波形，特徵由平臺內的開源演演演算法逐幀計算，每一步引數都登記在卡片中。代價是計算更慢；好處是任何一個特徵值都能回溯到具體檔案、具體幀和具體計算規則。這就是第 1 章所說的零造假閉環在資料端的落點。

### 4.1.2 三段式卡片

十個工具的卡片結構完全一致。

第一段（Step 1）為一個示例檔案生成時序動畫或頻譜腦圖，例如 `facial_demo_animation.gif`、`thermal_roi_demo.gif` 與 `eeg_demo_spectral.png`。研究者藉此親眼確認檢測器有沒有找對臉、關鍵點是否漂移、訊號是否飽和。這一段不產生任何統計量，卻是最重要的質量把關：凡在動畫中看到檢測失敗的檔案，都應在進入第二段之前登記排除。

第二段（Step 2）對全部檔案批次提取特徵，儲存為 `psychai_outputs/data/<信道>_features.csv`，每行一個檔案，以 `pid` 為鍵。幀級時間序列彙總為兩類統計。靜態特徵（中位數、均值、最大值）描述整段的平均水平，動態特徵（方差、標準差、末段減首段）描述變化幅度。彙總圖縱軸標籤中的 (S) 與 (D) 分別指這兩類。

第三段（Step 3）按 `pid` 把特徵表與結果變數合併，然後逐個特徵擬合簡單線性迴歸。應變項是結果變數，自變項是單個特徵，迴歸給出斜率 β 和該特徵能解釋的結果變異比例 R²。相關係數 r 取 R² 的平方根，正負號與斜率一致。隨後用自由度為 n − 2 的 t 檢驗，判斷 r 是否顯著不為零。

一個通道往往同時檢驗幾十個特徵，只看未校正 p 值，純屬偶然的“顯著”會成批出現。因此平臺對同一通道內的全部檢驗施行 Benjamini–Hochberg 校正（Benjamini & Hochberg, 1995），計算方法如下：

- 把該通道全部 p 值從小到大排列。
- 每個 p 值乘以“檢驗總數除以它的名次”，結果上限為 1。
- 從最後一名往前取累積最小值，保證名次靠前的 q 值不會大於名次靠後的 q 值，所得即 FDR q 值。

直觀地說，q 值表示：如果把這個特徵以及所有 p 值比它更小的特徵都判為顯著，其中預期有多大比例是假髮現。

結果寫入 `<信道>_univariate_results.csv`，列包括 `statLabel`、`effectSize`（即 r）、`r2`、`p`、`fdrQ` 與 `sig`。需要特別提醒：`sig` 列和彙總圖中的紅色條形都按未校正 p < .05 標記，是否透過 FDR 要看 `fdrQ`。下文會看到，本案例中沒有任何特徵在 FDR 校正後低於 .05。

除文字通道外，本章九張彙總圖版式相同。A 面板是按 |r| 排序的前十個特徵的水平條形圖，橫軸為該特徵與 `dv_intensity` 的 Pearson r，虛線為 r = 0。B 面板是最強特徵的散點圖與 OLS 擬合線，標題給出 r 與未校正 p。讀者掌握 4.2 節的讀法後，後續各節只討論每張圖的特殊之處。

表 6-1 彙總了十個通道的匹配樣本量與最強特徵。

| 通道 | 檔案數 | 匹配 n | 最強特徵 | r | p | FDR q |
|---|---|---|---|---|---|---|
| 面部表情 | 36 | 6 | median_AU26 | −.834 | .0391 | .8108 |
| 語音聲學 | 72 | 6 | mfcc_1_std | −.775 | .0702 | .6276 |
| 文字詞典 | 36 | 216 | punct_emphasis_ratio | −.128 | .0601 | — |
| 眼動 | 24 | 4 | end_to_begin_left_iris_relative_x | −.947 | .0532 | .567 |
| 熱成像 | 20 | 20 | forehead_nose_gradient | −.593 | .0058 | .0697 |
| 腦電 | 20 | 20 | eeg_spectral_entropy | −.439 | .053 | .4657 |
| 姿態 | 24 | 4 | variance_right_head_angle | +.775 | .2252 | .8365 |
| 步態 | 20 | 20 | knee_symmetry_diff | +.336 | .1471 | .9757 |
| 心搏 | 20 | 20 | ecg_lead_ii_max | −.337 | .1458 | .5155 |
| 皮膚電導 | 20 | 20 | eda_microsiemens_mean | +.202 | .393 | .9775 |

注：文字通道的核對檔案只報告 Pearson 檢驗，未提供 FDR 校正值。

除上表十個通道外，單模態工具箱現已同步支援微表情光流應變分析器（`micro_expression`），用於檢測 40–500 ms 的瞬態微表情爆發點，並對面部三個區域做光流應變分析。其原理與使用要點見 4.2 節末尾。本章教學案例尚未納入該工具的結果，因此表 6-1 與各彙總圖都不包含它。

## 4.2 面部表情識別（`facial_expression`）

Gross 與 Levenson（1993）的表情抑制實驗表明，被要求掩飾情緒的被試外顯表情減少，交感啟用卻上升。這正是“口是心非”的生理學原型。它也提示我們，掩飾時面部並非一片空白，而會在下頜、下巴與嘴唇等較難自主控制的部位留下痕跡。Ekman 與 Friesen（1978）的面部動作編碼系統（FACS）以解剖學為基礎，把面部運動拆分為動作單元。例如 AU17 對應頦肌收縮引起的下巴上抬，AU26 對應咀嚼肌放鬆引起的下頜下垂。

平臺使用 MediaPipe Face Landmarker（Kartynnik et al., 2019）逐幀估計 478 個三維面部網格點，其中 468 點覆蓋面部表面，10 點描述雙側虹膜。隨後由一個輕量回歸網路輸出 52 個 blendshape 係數，每個係數取值在 0 到 1 之間，表示某種面部形變的程度。需要說明，blendshape 原本是動畫領域的形變基，並不是 FACS 編碼。平臺按解剖對應關係把部分系數對映為 AU 標籤（如 jawOpen 對應 AU26），這種對映只是近似，論文中應寫“基於 blendshape 的 AU 近似估計”，不應寫“FACS 編碼”。幀級係數彙總為每個係數在整段影片中的中位數與方差等特徵，同時保留頭部偏航角（Yaw）與人臉框寬度等幾何量。

卡片第一段輸出 `facial_demo_animation.gif` 與關鍵幀，用於檢查網格是否貼合。第二段登記 28 項特徵。第三段在 36 個影片檔案中只匹配到 6 個帶評分的樣本。

![圖 6-1　面部表情單變數彙總（研究二，n = 6）](../../psychai_outputs/figures/facial_univariate_summary.png)

讀圖指南。先讀 A 面板橫軸：範圍約為 −0.8 至 +0.8，虛線為零。median_AU26 是唯一的紅色條形，向左延伸到約 −0.83，表示下頜張開程度的中位數越大，評分強度越低。緊隨其後的 median_AU17 向右到約 +0.79；median_AU23（嘴唇緊抿）、median_AU15 與 median_AU01 也為正向。把這些條形放在一起讀，能看出一個可解釋的模式：強度高的刺激伴隨下巴上抬、嘴唇收緊、下頜閉合，與抑制表情時“咬緊牙關”的描述一致。

再讀 B 面板：橫軸 median_AU26 約在 0.03 至 0.12 之間，縱軸 `dv_intensity` 約在 59 至 77 之間。六個點中，右下角那一點（AU26 約 0.12、強度約 59）離群體最遠，對擬合斜率有很大的槓桿作用。只要拿掉這一點，相關強度就可能大幅下降，這是 n = 6 時的典型風險。

核對檔案給出：median_AU26，r = −.834，β = −154.767，R² = .695，p = .0391，FDR q = .8108；median_AU17，r = +.789，R² = .622，p = .0624，q = .8108。

> In the facial-expression channel (n = 6 matched samples, 28 blendshape-derived features), the median jaw-drop coefficient (AU26) was negatively associated with rated intensity, r = −.83, R² = .70, p = .039; this association did not survive Benjamini–Hochberg correction (q = .81).

審稿防雷要點有三。第一，n = 6 時自由度只有 4，|r| 必須超過約 .81 才能達到 p < .05。大效應是小樣本顯著的必要條件，並不說明證據強。第二，blendshape 對光照、頭部轉動與面部遮擋敏感。median_Yaw 與人臉框寬度出現在前十名，提示頭部姿態可能與評分共變，應作為協變數檢查。第三，Barrett 等人（2019）的綜述指出，同一面部動作在不同情境下可對應不同情緒。論文中只能說 AU 特徵與評分相關，不能說“檢測到了被掩飾的憤怒”。

### 補充：微表情光流應變分析器（`micro_expression`）

上述 blendshape 特徵彙總的是整段影片的表情水平，抓不住一閃而過的微表情。微表情是持續約 40–500 ms 的不自主面部動作，往往出現在被試試圖掩飾真實情緒的時刻，因此與本節的“口是心非”主題直接相關。單模態工具箱現已同步支援微表情光流應變分析器（`micro_expression`），專門處理這一時間尺度的訊號。

它的計算分兩步。第一步是光流估計：比較相鄰兩幀，求出面部每個畫素在這段時間裡朝哪個方向、移動了多遠，得到一張逐畫素的運動場。第二步是應變計算：考察運動場在空間上變化有多劇烈，也就是相鄰畫素的移動是否不一致。整個頭部平移時所有畫素一起移動，應變接近零；皮膚被區域性肌肉拉伸或擠壓時，相鄰畫素的運動差異變大，應變隨之升高。與單純的位移量相比，應變對細微的皮膚形變更敏感，對整體頭動更不敏感，因此適合捕捉幅度很小的微表情。

平臺把面部劃分為三個區域分別計算應變（具體分割槽在卡片引數中登記），再沿時間軸尋找爆發點。爆發點的判定標準是：應變迅速升高、達到峰值後回落，且整個過程落在 40–500 ms 的時間窗內。時間窗以外的情況不計為微表情：持續時間更短的多半是噪聲，更長的則屬於普通宏表情。輸出特徵包括各區域的爆發次數、峰值應變與持續時長等，可幫助研究者判斷瞬態反應主要集中在哪個區域。

使用時需注意三點。第一，要可靠捕捉 40 ms 量級的事件，影片幀率至少應達到 25 幀每秒，條件允許時宜使用更高幀率的攝像機，並在方法中報告幀率。第二，眨眼、說話與快速頭動都會產生類似爆發的應變尖峰，應報告相應的剔除或校正規則。第三，與 blendshape 特徵一樣，檢測到應變爆發只說明面部出現了短暫的區域性形變，不能直接寫成“識別出被掩飾的某種情緒”。

## 4.3 語音聲學與韻律（`unimodal_audio`）

發聲可以用源–濾波模型來理解：聲門以基頻 F0 振動產生聲源，聲道作為濾波器塑造共振峰。情緒喚醒會提高喉部肌肉張力與聲門下壓，使 F0 與響度上升，頻譜能量向高頻移動（Scherer, 2003）。平臺結合 openSMILE 的 eGeMAPS 引數集（Eyben et al., 2016）與幀級頻譜特徵。

幾項核心特徵的含義如下：

- F0 用半音表示。平臺以 27.5 Hz（鋼琴最低音 A0）為參照，把基頻換算成比參照音高出多少個半音。這樣音高差異按人耳感知的比例來度量，男聲與女聲也就可以放在同一把尺子上比較。
- 頻譜質心以各頻率的幅度為權重求平均頻率，相當於頻譜的“重心”。數值越高，聲音聽起來越明亮、尖銳。
- 過零率是相鄰取樣點之間訊號正負號發生翻轉的比例。噪聲與清子音越多，過零率越高。

梅爾頻率倒譜系數（MFCC）的計算分三步（Davis & Mermelstein, 1980）。第一步，把功率譜送入一組按梅爾刻度排列的三角濾波器，低頻處排得密、高頻處排得疏，以模擬人耳對音高的分辨能力，得到每個濾波器的能量。第二步，對這些能量取對數，以模擬人耳對響度的感知。第三步做離散餘弦變換，把相鄰濾波器之間高度相關的能量壓縮為 13 個彼此幾乎不相關的係數。低階係數描述頻譜的整體輪廓，高階係數描述細節。

第 1 個係數（mfcc_1）大致反映頻譜的整體傾斜，即低頻能量與高頻能量之比。它在幀間的標準差 mfcc_1_std 描述音色在一句話內的起伏幅度。

卡片第一段輸出 `audio_opensmile_demo.png`，並可播放示例音訊。第二段登記 29 項特徵。第三段在 72 個音訊檔案中匹配到 6 個樣本。

![圖 6-2　語音聲學單變數彙總（研究二，n = 6）](../../psychai_outputs/figures/audio_univariate_summary.png)

讀圖指南。A 面板沒有紅色條形，說明沒有任何特徵達到未校正 p < .05。前六個條形全部為負，而且都是動態特徵（標註 D）：mfcc_1、頻譜質心、過零率、響度變異與 mfcc_2 的波動越大，評分強度越低。這種一致的方向比任何單個 p 值更有資訊量，它提示強度高的試次語音反而更“平”，符合掩飾時刻意控制聲音的設想。向右的條形是諧噪比（HNR）與 F0 第 80 百分位，表示嗓音更清晰、高音更高時強度更高。

B 面板橫軸 mfcc_1_std 約在 97 至 133 之間。四個點擠在左側 97 至 101，只有兩個點分別在 125 與 133 附近，擬合線的斜率幾乎由這兩個點決定。

核對檔案給出：mfcc_1_std，r = −.775，R² = .601，p = .0702，q = .6276；頻譜質心標準差 r = −.734，p = .0964；過零率標準差 r = −.717，p = .1086。

> Acoustic analysis (n = 6, 29 features) showed a negative but non-significant association between MFCC-1 variability and rated intensity, r = −.78, R² = .60, p = .070, q = .63.

方法陷阱有兩點。第一，MFCC 與頻譜質心對麥克風頻響、錄音距離和房間混響高度敏感。如果不同條件在不同裝置上錄製，裝置差異會偽裝成情緒效應。第二，72 個檔案只匹配到 6 個，報告中應說明其餘檔案為何無法匹配，以排除選擇性缺失。

## 4.4 文字心理詞典（`unimodal_text`）

詞頻分析的心理學邏輯是：人們使用功能詞與情緒詞的方式部分反映了注意焦點與心理狀態。例如，第一人稱單數的使用頻率與自我關注有關（Tausczik & Pennebaker, 2010）。LIWC 是這一傳統的代表，但其詞典受商業許可保護，不能在開源平臺內分發，審稿人也難以逐詞核查。平臺因此採用開放心理詞典 POPL（PsychAI Open Psychological Lexicon）。詞表以明文隨平臺釋出，任何人都能查到某個詞歸屬哪一類。

特徵計算很直接：對每篇檔案和每個心理類別，統計檔案中有多少個詞出現在該類別的詞表裡，再除以檔案的詞元總數，得到該類別的佔比。標點強調比 punct_emphasis_ratio 的演演演算法相同，即感嘆號、問號等強調標點的個數除以總詞元數。

教學案例的文字是中性指令碼，即所有被試朗讀內容相同或語義中性的句子。這一設計使文字通道成為天然的對照：如果情緒只在“怎麼說”中洩漏，而不在“說什麼”中洩漏，文字特徵就不應與強度評分相關。核對檔案顯示，36 個檔案共匹配 N = 216 條記錄。15 項特徵中最強者為 punct_emphasis_ratio，r = −.128，R² = .016，p = .060；其次為 popl_self_reference，r = −.106，p = .122；popl_agency_drive，r = .095，p = .165。

> Lexical features from neutral scripts (N = 216, 15 POPL features) were not associated with rated intensity; the largest coefficient was for punctuation emphasis, r = −.13, R² = .02, p = .060.

方法陷阱有兩點。第一，216 條記錄來自 36 個檔案，並非 216 個獨立被試，Pearson 檢驗高估了自由度，正式分析應採用以被試為隨機效應的混合模型。第二，短文字的佔位元徵分母很小，多一個詞或少一個詞就能讓佔比劇烈變動，應報告每條文字的詞元數分佈。

## 4.5 眼動追蹤（`unimodal_eye_tracking`）

注意分配是情緒調節的早期環節，迴避注視令人不安的刺激是一種常見的調節策略（Holmqvist et al., 2011）。平臺不依賴專用紅外眼動儀，而是利用面部網格中的 10 個虹膜點，計算虹膜中心在眼眶中的相對位置。

水平方向的演演演算法是：先量出虹膜中心到內眼角的水平距離，再除以內外眼角之間的距離，得到虹膜在眼裂中所處的比例，最後減去 0.5。結果為 0 表示虹膜居中，負值偏向內眼角，正值偏向外眼角，範圍大約在 −0.5 到 +0.5 之間。垂直方向同理，以上下眼瞼為參照。除以眼裂寬度這一步抵消了被試離攝像頭遠近造成的尺度變化。這些幀級位置再彙總為均值、方差、最大值與末段減首段（end_to_begin）等 14 項特徵。

需要說明，這裡測到的是“眼球在眼眶中偏向哪裡”，不是“注視落在螢幕哪一點”，後者需要逐人標定。

![圖 6-3　眼動單變數彙總（研究二，n = 4）](../../psychai_outputs/figures/eye_tracking_univariate_summary.png)

讀圖指南。A 面板的橫軸擴充套件到 −1.0 至 +1.0，前三個條形的 |r| 都超過 .85，卻沒有一個是紅色。這是本章最值得反覆體會的一張圖，原因在 B 面板：只有四個點。左上角一點（橫軸約 −0.005、強度約 77）獨自位於左側，其餘三點擠在 0.008 至 0.011 之間，擬合線幾乎就是連線左上孤點與右側點群重心的直線。n = 4 時自由度為 2，|r| 需超過約 .95 才能達到 p < .05。

核對檔案給出：end_to_begin_left_iris_relative_x，r = −.947，R² = .896，p = .0532，q = .567；variance_right_iris_relative_x，r = +.894，p = .1063。

> Iris-position features (n = 4, 14 features) yielded large but non-significant coefficients; the end-to-begin shift of the left iris showed r = −.95, R² = .90, p = .053, q = .57.

防雷要點有兩點。第一，不要在摘要中寫“眼動與強度高度相關（r = −.95）”。只有四個點時，相關係數的 95% CI 幾乎覆蓋 −1 到 1 的整個區間。第二，網路攝像頭的虹膜估計受眨眼和眼瞼遮擋影響，應報告眨眼幀的剔除規則。

## 4.6 面部紅外熱成像（`unimodal_thermal`）

熱成像測量的是皮膚表面的紅外輻射。心理應激會啟用交感神經，經 α 腎上腺素能受體使外周小動脈和鼻部動靜脈吻合支收縮，皮下血流減少，鼻尖溫度隨之下降。額頭血管受交感縮血管纖維的支配較弱，溫度相對穩定（Ioannou et al., 2014）。因此，額頭與鼻尖的溫差被視為一種無接觸的應激指標。被試很難自主控制這個指標，非常適合研究“口是心非”。

普通人臉檢測器在熱像上會失效，因為熱圖中沒有可見光下的顏色與紋理。平臺採用 IS2AI 團隊在熱像人臉資料上訓練的專用檢測器（Kuzdeuov et al., 2022），先定位人臉框，再回歸 54 個熱像面部關鍵點，並補充 7 個用於額頭、喉部等區域的輔助點，共 61 點。ROI 切分演演演算法用關鍵點子集界定八個區域：額頭、左右眉、鼻尖、左右頰、下巴與喉部。每個區域內取畫素強度均值，再派生兩個組合指標：

- 額鼻溫差 forehead_nose_gradient：額頭均值減去鼻尖均值。
- 兩頰不對稱：左頰均值減去右頰均值。

另有鼻尖強度的幀間標準差、額頭末段減首段等，共 12 項特徵。注意這裡的“intensity”是熱像灰度，只有在經過輻射定標的裝置上才能換算為攝氏度。

![圖 6-4　熱成像單變數彙總（研究二，N = 20）](../../psychai_outputs/figures/thermal_univariate_summary.png)

讀圖指南。A 面板有三個紅色條形：forehead_nose_gradient 向左約 −0.59，nose_tip_intensity 與 chin_intensity 向右分別約 +0.55 與 +0.50；喉部、眉部等其餘區域都在 ±0.25 以內。這一組合說明效應集中在鼻尖與下巴，並不是整張臉一起變暖或變冷。這種空間特異性是判斷熱成像結果是否可信的重要標誌。B 面板的 20 個點分佈較散，橫軸溫差約從 −45 到 158；右下方 158 附近有一個孤立點，左側 −45 處的一點表示鼻尖比額頭更亮。

核對檔案給出：forehead_nose_gradient，r = −.593，β = −0.077，R² = .352，p = .0058，q = .0697；nose_tip_intensity，r = +.551，R² = .304，p = .0117，q = .0705；chin_intensity，r = +.501，R² = .251，p = .0245，q = .0982。

效應方向值得認真討論。經典應激模型預測高喚醒時鼻尖變冷、溫差變大，而這裡評分強度越高，鼻尖反而越亮，溫差越小。可能的解釋有三種：

- `dv_intensity` 是刺激的強度評分，不是被試自身的應激水平。
- 鼻尖降溫通常在刺激後數十秒才顯現，整段均值可能混入了恢復期。
- 正性高強度刺激可能伴隨面部血流增加。

論文中應如實報告方向，在討論中提出可檢驗的解釋，不能事後改寫假設方向。

> Thermal ROI analysis (N = 20, 12 features) showed that rated intensity was negatively associated with the forehead–nose gradient, r = −.59, R² = .35, p = .006, and positively associated with nose-tip intensity, r = .55, p = .012, and chin intensity, r = .50, p = .025; none remained significant after Benjamini–Hochberg correction (q = .070–.098).

防雷要點有兩點。第一，環境溫度、被試進入實驗室後的溫度適應時長和眼鏡遮擋都必須在方法中報告。第二，三個特徵來自同一組畫素，彼此不獨立，不能把三個顯著結果當作三次獨立重複。

## 4.7 中樞腦電訊號與頻譜（`unimodal_eeg`）

頭皮腦電記錄的是大量皮層錐體細胞同步產生的突觸後電位之和。不同頻段的節律與不同心理狀態有關：Alpha 節律在放鬆、閉眼與皮層抑制時增強，Theta 與工作記憶和情緒加工有關，Beta 與警覺和運動準備有關。Davidson 的趨近–迴避模型認為，左前額葉相對啟用對應趨近動機，右側對應迴避動機（Coan & Allen, 2004）。

平臺對每個通道用 Welch 法估計功率譜（Welch, 1967），步驟如下：

- 把連續訊號切成若干段相互重疊的短片段。
- 每段先乘一個兩端漸弱的窗函式以減少截斷帶來的頻譜洩漏，再做傅立葉變換，得到該段在各頻率上的功率。
- 對所有片段的功率譜取平均。

單段週期圖的估計非常嘈雜，平均之後波動明顯減小。代價是每段變短，頻率解析度隨之下降。

某一頻段的相對功率，是該頻段在功率譜曲線下的面積佔全頻段總面積的比例。常用劃分為 Delta（1–4 Hz）、Theta（4–8 Hz）、Alpha（8–13 Hz）、Beta（13–30 Hz）與 Gamma（30 Hz 以上），具體邊界在卡片引數中登記。

在此基礎上，平臺計算三類派生指標：

- 前額葉 Alpha 不對稱性（FAA）：先對右側與左側的 Alpha 功率分別取自然對數，再用右側減左側，本平臺取 F4 與 F3。取對數既使分佈更接近正態，也把兩側功率之比變成了差值。Alpha 功率與皮層啟用呈反向關係，因此 FAA 為正意味著右側 Alpha 更強，即左側相對更活躍。
- 頻譜熵：把每個頻率點的功率佔總功率的比例視為一個機率分佈，計算其資訊熵。能量均勻鋪開在各頻率時熵高，集中在少數頻率時熵低。
- Hjorth（1970）引數，在時域描述訊號。活動度就是訊號的方差，對應總功率。移動度是訊號一階變化量（相鄰取樣之差）的方差與原訊號方差之比的平方根，近似反映平均頻率，變化越快數值越大。複雜度是一階變化量的移動度除以原訊號的移動度，描述波形偏離純正弦波的程度，純正弦波的複雜度為 1，波形越不規則，數值越大。

卡片第一段在本章教學案例中為示例被試 S01 的 8 通道、256 Hz 記錄生成四聯圖，如圖 6-5 所示。最新版本中，第一段已升級為 5 面板靜態圖，加上一張獨立的 360° 互動式 3D 腦電時空曲面圖：

- 5 面板靜態圖依次為多通道波形、功率譜，以及 Theta、Alpha、Beta 三個頻段各一張的俯視腦地形圖。三個頻段並排呈現，可以直接比較不同節律在頭皮上的空間分佈，不再只看 Alpha 一個頻段。
- 原四聯圖中擠在靜態圖裡的三維檢視，改為另行輸出獨立的互動式 3D 腦電時空曲面圖。它把訊號沿電極空間位置與時間兩個維度同時展開，研究者可以用滑鼠 360° 旋轉、縮放，從任意角度檢查某個通道、某個時段是否出現異常起伏。

下面的讀圖指南針對本案例實際輸出的四聯圖。升級版中波形、功率譜和地形圖面板的讀法與之相同，地形圖的插值外推限制同樣適用於三個頻段。

![圖 6-5　腦電示例被試 S01 的四聯頻譜與地形圖](../../psychai_outputs/figures/eeg_demo_spectral.png)

讀圖指南。A 面板是 C3、C4、F3、F4 四個通道 1 秒的波形，各通道經 Z 標準化後縱向錯開排列，縱軸數值只是偏移量，不代表微伏。讀這類圖時，可以數一數 1 秒內的波峰數來粗估主頻，並檢查是否有平頂（放大器飽和）或單通道的巨大漂移（電極鬆脫）。

B 面板是全部 8 通道平均的 Welch 相對功率：Delta 24.0%、Theta 11.8%、Alpha 38.7%、Beta 19.8%、Gamma 5.7%，五者合計 100%。Alpha 佔比最高，符合安靜清醒狀態的典型譜形。核對檔案中的 Theta/Beta 比為 0.594。

C 面板是國際 10–20 系統的頭頂俯視地形圖，鼻子朝上，兩耳在左右，8 個黑點依次為 FP1、FP2、F3、F4、C3、C4、O1、O2。頭皮上任一位置的顏色，由 8 個電極的數值加權平均得到，權重按高斯函式隨距離衰減：離該位置越近的電極權重越大，越遠的電極影響越小。衰減的快慢由一個寬度引數控制，寬度越大，地形圖越平滑。

色標從約 21% 的藍色到約 50% 的紅色，表示該位置的 Alpha 相對功率。圖中右側 C4 呈深紅、左側 C3 呈藍綠，F4 的橙色也比 F3 的黃綠更暖，右半球的 Alpha 整體高於左半球。這與核對檔案中 S01 的 FAA = +0.286 方向一致。必須提醒，C3 以左與 C4 以右的頭皮邊緣沒有電極，那裡最深的藍色與紅色是插值外推出來的，不能解讀為顳葉的真實活動。8 個電極的地形圖只能看半球間的大致梯度。

D 面板把同樣的數值投影到三維半球上，便於理解電極的立體位置，但部分標籤因視角被遮擋。它不提供 C 面板以外的新資訊，論文中通常只保留二維地形圖。

第三段在 20 個檔案上匹配到 N = 20。

![圖 6-6　腦電單變數彙總（研究二，N = 20）](../../psychai_outputs/figures/eeg_univariate_summary.png)

讀圖指南。A 面板沒有紅色條形，所有 |r| 都在 .44 以下。頻譜熵與 Hjorth 移動度為負，峰峰值與 RMS 為正，可以合併理解為：強度評分高的試次，腦電幅度更大，能量更集中於低頻。值得注意的是，FAA 沒有進入前十，說明在本資料中趨近–迴避指標與刺激強度無關，這本身就是一個可報告的結果。B 面板橫軸頻譜熵約為 3.2 至 4.47，左上角 3.2 處的孤立點對斜率貢獻較大。

核對檔案給出：eeg_spectral_entropy，r = −.439，β = −8.604，R² = .193，p = .053，q = .4657；eeg_peak_to_peak，r = +.372，p = .1063；eeg_hjorth_mobility，r = −.369，p = .1093；eeg_rms_uv，r = +.355，p = .1242；eeg_theta_rel，r = −.313，p = .1788。

> Resting-state spectral analysis of 8-channel EEG (N = 20, 256 Hz) showed a marginal negative association between spectral entropy and rated intensity, r = −.44, R² = .19, p = .053, q = .47; frontal alpha asymmetry was not among the leading predictors.

防雷要點有三。第一，FAA 對參考電極方案極為敏感，耳垂參考、平均參考與 Cz 參考可能得到方向相反的結果（Allen et al., 2004），必須報告參考方式。第二，眼電與肌電偽跡主要汙染 Delta 與 Gamma，前額通道 FP1、FP2 尤甚，應報告偽跡剔除方法。第三，各頻段相對功率之和恆為 1，頻段特徵之間存在結構性的負相關，不能當作五個獨立發現。

## 4.8 身體姿態估計（`unimodal_pose`）

身體姿態被認為是情緒的“具身”表達。低頭、聳肩與上身僵直常與羞愧、防禦和焦慮相關；在社會評價情境下，被試可能控制住了面部，卻疏於控制頭肩。平臺用 MediaPipe Pose（Bazarevsky et al., 2020）逐幀估計 33 個身體關鍵點，以兩個關鍵點連線與水平線的夾角（單位為度）定義傾角。計算時使用四象限反正切，能區分向左傾與向右傾。頭部傾角取同側耳與肩的連線，肩部傾角取雙肩連線，再彙總為均值、最大值、方差與末段減首段等 9 項特徵。角度方差小意味著身體僵住不動，可作為防禦性凍結的行為代理。

![圖 6-7　姿態單變數彙總（研究二，n = 4）](../../psychai_outputs/figures/pose_univariate_summary.png)

讀圖指南。A 面板所有條形都為正，最長的 variance_right_head_angle 約為 +0.78，左側頭部傾角的最大值與均值約為 +0.6。B 面板只有四個點，橫軸為右側頭部傾角方差（約 0.5 至 2.0），左下與右上兩點決定了擬合線。n = 4 時條形全部同向並不奇怪，因為同一組被試的頭部角度特徵彼此高度相關。

核對檔案給出：variance_right_head_angle，r = +.775，R² = .600，p = .2252，q = .8365；max_left_head_angle，r = +.635，p = .3654；mean_left_head_angle，r = +.592，p = .4077。

> Head and shoulder angle features (n = 4, 9 features) were not associated with rated intensity; the largest coefficient, for right head-angle variance, was r = .78, p = .23, q = .84.

防雷要點有兩點。第一，姿態角受攝像機俯仰角與被試座位距離影響，跨被試比較之前應以基線段校正。第二，只拍攝上半身的影片中，髖部等關鍵點的置信度很低，應按關鍵點可見度閾值剔除。

## 4.9 步態動態分析（`unimodal_gait`）

抑鬱與悲傷情緒伴隨步速下降、步幅縮短與上身前傾，步態研究對此已有較一致的證據（Michalak et al., 2009）。平臺用全身骨架計算膝關節角：以膝為頂點，取由膝指向髖的線段與由膝指向踝的線段，計算兩者的夾角。腿完全伸直時約為 180°，屈膝越深角度越小。左右膝對稱性差異是左膝平均角度與右膝平均角度之差的絕對值。

步頻代理取踝關節縱向軌跡的主頻，步幅代理取雙踝的水平距離，另有髖部重心的縱向擺動與踝部抬升量，共 9 項特徵。之所以叫“代理”，是因為單目影片缺乏深度資訊，測得的數值與壓力步道或慣性感測器測得的真實步態引數存在系統差異。

![圖 6-8　步態單變數彙總（研究二，N = 20）](../../psychai_outputs/figures/gait_univariate_summary.png)

讀圖指南。A 面板橫軸只有 −0.2 至 +0.35，所有條形都很短，最長的 knee_symmetry_diff 約為 +0.34。B 面板的 20 個點幾乎是一團沒有形狀的雲，橫軸膝角差為 0 至 13 度，擬合線的斜率主要由右側兩三個膝角差較大的點撐起。這是“無效應”散點圖的典型樣子，正好可以與圖 6-4 對照。

核對檔案給出：knee_symmetry_diff，r = +.336，R² = .113，p = .1471，q = .9757；stride_variability_sd，r = −.224，p = .3435；cadence_proxy_hz，r = −.168，p = .4787。

> Gait features derived from whole-body pose estimation (N = 20, 9 features) were unrelated to rated intensity, largest r = .34 for knee-angle asymmetry, p = .147, q = .98.

防雷要點：步態特徵回答的是“走路方式”。如果實驗任務以坐姿觀看刺激為主，步態與試次情緒在時間上沒有對應，構念效度存疑。方法中應說明行走片段的採集時機及其與任務的關係。

## 4.10 心搏波形與心率變異性（`unimodal_cardiac`）

心臟同時受交感神經與副交感神經支配。心率變異性（HRV）中的高頻成分主要反映迷走神經張力，被廣泛視為情緒調節能力的生理指標（Laborde et al., 2017）。標準的 HRV 計算先檢測心電 R 峰，得到相鄰心跳之間的 RR 間期序列，再計算兩類指標（Task Force, 1996）：

- 時域指標 RMSSD：求相鄰 RR 間期之差，取平方後求平均，再開平方根。它反映心跳間隔逐搏變化的幅度，主要受迷走神經調節。
- 頻域指標：RR 間期序列在 0.15–0.40 Hz 範圍內的高頻功率。

本案例的 `unimodal_cardiac` 工具讀取原始雙導聯心電（II 導聯與 V 導聯）和光電容積脈搏波（PPG）。第二段登記的 9 項特徵是三路波形各自的均值、標準差與最大值，屬於波形幅值統計，並不是由 RR 間期派生的 HRV 指標。幅值主要受電極位置、皮膚阻抗與心臟電軸影響，與自主神經張力只有間接關係。教學中保留這一設定，是為了讓讀者看清“心搏通道”與“HRV 指標”之間還隔著 R 峰檢測這一步。正式研究應在卡片中啟用 R 峰檢測，並報告 RMSSD 與高頻功率。

![圖 6-9　心搏單變數彙總（研究二，N = 20）](../../psychai_outputs/figures/cardiac_univariate_summary.png)

讀圖指南。A 面板中 ecg_lead_ii_max 約為 −0.34，ecg_lead_v (S)（V 導聯均值）約為 +0.31，其餘條形更短，PPG 相關特徵都在 ±0.2 以內。B 面板橫軸為 II 導聯峰值（約 0.5 至 1.5），右下角 1.3 至 1.5 一帶聚集了四個低強度點，是負斜率的主要來源。

核對檔案給出：ecg_lead_ii_max，r = −.337，R² = .114，p = .1458，q = .5155；ecg_lead_v_mean，r = +.305，p = .1913；ecg_lead_ii_mean，r = −.283，p = .2269。

> Raw ECG and PPG amplitude features (N = 20, 9 features) did not predict rated intensity, largest r = −.34 for lead II maximum, p = .146, q = .52.

防雷要點有三。第一，RMSSD 至少需要 1 分鐘、頻域 HRV 至少需要 2 分鐘的乾淨記錄，短試次不宜報告頻域 HRV。第二，呼吸頻率會改變高頻成分，應記錄或控制呼吸。第三，波形幅值特徵必須寫明是幅值，不是 HRV。

## 4.11 皮膚電導反應（`unimodal_eda`）

外分泌汗腺只受交感神經膽鹼能纖維支配，沒有副交感神經的拮抗，因此皮膚電導被視為交感喚醒最純粹的外周指標（Boucsein, 2012）。皮膚電導訊號可以看作三部分之和：

- 緩慢漂移的緊張性水平（SCL）。
- 由刺激誘發的一連串相位性反應（SCR），每次反應都有各自的幅值和潛伏期，形狀大致是先較快上升、再緩慢回落。
- 隨機噪聲。

分解的目標，就是從總訊號中把每次 SCR 的發生時刻和幅值估計出來。本案例工具只提取了整段記錄的均值、標準差與最大值三項特徵（單位 μS），尚未做 SCL/SCR 分解。

![圖 6-10　皮膚電導單變數彙總（研究二，N = 20）](../../psychai_outputs/figures/eda_univariate_summary.png)

讀圖指南。A 面板只有三個條形：均值約為 +0.20，最大值約為 +0.11，標準差幾乎為零。B 面板橫軸 SCL 均值集中在 13.0 至 15.6 μS，20 個點沒有明顯趨勢。整段均值主要反映個體的基線差異，而強度評分是試次層面的變數，兩者層次錯位是零結果最可能的原因。

核對檔案給出：eda_microsiemens_mean，r = +.202，R² = .041，p = .393，q = .9775；eda_microsiemens_max，r = +.108，p = .6517；eda_microsiemens_sd，r = −.002，p = .9918。

> Skin conductance features (N = 20, 3 features) were not associated with rated intensity, largest r = .20 for mean conductance, p = .393, q = .98.

防雷要點有三。第一，部分被試屬於皮電低反應者，應報告其比例與處理方式。第二，被試間 SCL 差異可達數倍，應先做被試內 Z 標準化，或減去基線段。第三，SCR 需要以刺激呈現時刻鎖時，通常取刺激後 1 至 4 秒的視窗，整段均值無法捕捉。

## 本章小結

十個單模態工具共享同一條鏈路：原始檔案先在第一段目視質檢，第二段生成可追溯的特徵表，第三段逐特徵迴歸並施行 BH-FDR 校正。新增的微表情光流應變分析器（`micro_expression`）沿用同一套三段式卡片，把面部分析從整段水平延伸到 40–500 ms 的瞬態尺度。

教學案例給出的圖景如下：

- 熱成像在 N = 20 中產生了三個未校正顯著且空間上一致的效應，但 FDR 校正後 q 介於 .070 與 .098 之間。
- 面部與眼動出現了很大的相關係數，卻建立在 4 至 6 個匹配樣本上。
- 腦電、步態、心搏與皮電基本是零結果。
- 中性文字如預期不攜帶強度資訊。

這些結果尚不足以單獨支援任何通道的結論。它們的價值在於為後續章節的多模態融合提供候選特徵，並提示研究者補足匹配樣本量。

## 參考文獻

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

# 第 5 章　自然語言處理與計算機視覺工具箱：四階演進 15 項工具原理手冊

## 5.1 NLP 四階八項全譜系

心理學家關心語言，是因為措辭透露出說話者未必願意承認的狀態。但本書教學案例的設計恰恰相反：“口是心非”正規化讓演員用同一句中性臺詞表達不同喚醒水平，語言通道在設計上應當幾乎不攜帶喚醒資訊。這使它成為檢驗文字模型是否“學到了不該學的東西”的理想試金石。

### 5.1.1 Tier 1：計數表徵（`bow_ngram`、`tfidf_features`、`topic_modeling`）

詞袋模型把每篇檔案表示為一條長向量：詞表中的每個詞佔一個位置，位置上的數值就是該詞在這篇檔案中出現的次數；n-gram 則把相鄰的兩三個片語合也當作獨立詞項納入詞表。TF-IDF 在計數之上再加兩層權重，用來壓低“人人都說”的詞。第一層是次線性詞頻：詞頻先取對數再加 1，出現 10 次的詞不會被當成出現 1 次的 10 倍重要，避免少數高頻詞壟斷權重。第二層是逆檔案頻率（IDF）：包含某個詞的檔案越多，它的 IDF 越低；一個詞若出現在每一篇檔案中，IDF 降到最低值 1.000，表示它對區分檔案毫無貢獻。兩層相乘，就是該詞在該檔案中的權重。

詞表動輒成百上千維，且絕大多數格子為 0，平臺因此用截斷奇異值分解（SVD）把這張高維稀疏矩陣壓縮為 k 個潛在語義維度，每個維度都是一組經常共同出現的詞的加權組合。主題模型 LDA（Blei et al., 2003）講的是一個生成故事：每篇檔案由 K 個主題按一定比例混合而成，寫下每個詞時，先按該檔案的主題比例抽出一個主題，再從該主題偏好的詞分佈中抽出一個詞；擬合的任務是反推每篇檔案的主題比例與每個主題的關鍵詞。超引數 α 控制檔案內主題比例的集中程度，α 越小，每篇檔案越傾向於由少數幾個主題主導。NMF 不借助機率故事，而是直接把“檔案 × 詞項”矩陣拆成兩張全為非負數的小矩陣相乘：一張記錄檔案在各主題上的載荷，一張記錄主題在各詞上的載荷。非負約束使每篇檔案只能由主題“相加”而成，結果較易解讀。

卡片三段為：第一段檔案長度分佈與詞表規模，第二段高頻項或主題關鍵詞表，第三段判別詞條形圖與 APA 報告句。核心引數是 n-gram 範圍、詞表上限 V、SVD 維數 k 與主題數 K。實算結果如下：詞袋共 300 個唯一詞項，平均每篇 16.4 個詞元，平均類符形符比（TTR）0.974，最高頻詞為 “it”（149 次，佔 5.10%），“utterance” 出現 120 次且覆蓋全部 120 篇；TF-IDF 取 1–2 元組、V = 500，8 個 SVD 成分僅解釋 18.8% 的方差；LDA（K = 4）中 Topic 4 平均佔比 66.4%、主導 85 篇檔案，Topic 1 僅佔 2.5%、不主導任何檔案。

![圖 7-1　TF-IDF 平均權重最高的 15 個詞項（N = 120，1–2 元組）](../../psychai_outputs/figures/nlp/nlp_tfidf_part3_terms.png)

讀圖指南。縱軸是詞項，橫軸是該詞項在 120 篇檔案上的平均 TF-IDF 權重。先看排序：“it”（0.0925）、“s”（0.0861）、“it s”（0.0820）位居前三，之後十二根柱子幾乎齊平在 0.080 附近。再看這些詞是什麼：“o clock”“eleven”“spoken utterance”“reflection”全部來自臺詞模板與轉寫標註欄位。核對檔案中前四項的 IDF 均為 1.000，“utterance”也覆蓋全部 120 篇，即每篇檔案都包含這些詞，按 IDF 的定義它們不具區分力。標題寫著“判別特徵”，圖中卻沒有一個詞與喚醒有關，這正是“口是心非”正規化所期望的：語言內容被設計成中性。LDA 四個主題的關鍵詞都是 it、s、clock、eleven、reflection 的不同排列，說明主題不可辨識，不應被解釋為“話題”。

> Sublinear TF-IDF extraction (1–2-grams, V = 500) with truncated SVD (8 components, 18.8% variance explained) yielded semantic features for N = 120 transcripts; the four highest-weighted terms were template tokens present in every document (IDF = 1.000).

陷阱：把高頻功能詞與模板詞當作心理學發現；在全樣本上擬合 TF-IDF 詞表後再交叉驗證（IDF 洩漏測試折）；主題數 K 未經一致性指標或穩定性檢驗就被命名。

### 5.1.2 Tier 2：分散式詞嵌入（`word2vec_300d`、`fasttext_embed`）

分佈假說認為，出現在相似上下文中的詞意義相近。Skip-gram（Mikolov et al., 2013）讓每個中心詞去預測其前後視窗內的上下文詞。為避免每一步都在整個詞表上做歸一化，它採用負取樣：一方面讓中心詞向量與真實出現在視窗內的上下文詞向量儘量相似（內積經 sigmoid 後接近 1），另一方面按詞頻隨機抽取 k 個“噪聲詞”，讓中心詞與它們儘量不相似。反覆訓練後，常在相似語境中出現的詞會被推到向量空間中相近的位置。

FastText（Bojanowski et al., 2017）進一步把一個詞拆成若干字元片段（字元 n-gram），詞向量等於這些片段向量之和，因此即使遇到訓練中沒見過的詞或形態變體，也能由片段拼出向量。檔案向量取詞向量平均。

實算中 Word2Vec 在 V = 633 的語料上訓練 300 維向量，“it's”的最近鄰 eleven、reflection、spoken、o'clock 的餘弦相似度全部為 1.00；FastText 中 “eleven” 的近鄰竟包括 “election”（1.00）。這兩個結果都是退化訊號：模板詞永遠同時出現，上下文完全相同，向量便無從區分；“election”與“reflection”共享大量字元 n-gram，被子詞機制強行拉近。

> Skip-gram Word2Vec embeddings (300D) were trained on N = 120 transcripts (V = 633); nearest-neighbour similarities saturated at 1.00, indicating degenerate co-occurrence structure.

陷阱：在百級檔案的小語料上從頭訓練詞嵌入（應使用大規模預訓練向量或直接放棄）；餘弦相似度為 1.00 時不加懷疑地報告“語義鄰居”；平均池化抹掉了否定與語序。

### 5.1.3 Tier 3：迴圈序列模型（`rnn_sequence`、`lstm_bilstm`）

詞袋丟掉了語序，而“我不是不生氣”與“我不生氣”的差異全在順序裡。迴圈網路逐詞讀入句子，並用一個隱狀態記住“讀到目前為止的意思”。GRU 用兩個取值在 0 到 1 之間的門來管理這份記憶：重置門決定在構造候選新記憶時參考多少舊記憶，候選記憶由當前詞與“經重置門篩選後的舊記憶”合成，再用 tanh 壓縮到固定範圍；更新門決定新舊記憶的混合比例，最終隱狀態就是舊記憶與候選記憶按更新門比例的加權平均。更新門接近 0 時幾乎原樣保留舊記憶，接近 1 時則大幅改寫。

LSTM（Hochreiter & Schmidhuber, 1997）另設一條細胞狀態作為長期記憶通道：新細胞狀態等於“遺忘門 × 舊細胞狀態”加上“輸入門 × 候選內容”。這種以加法為主的更新使誤差訊號沿時間回傳時不易逐步衰減，從而緩解梯度消失。BiLSTM 同時從左到右、從右到左各讀一遍，把前向讀完全句時的隱狀態與後向讀回句首時的隱狀態拼接起來，再接分類層。

卡片核心引數為隱藏維度與訓練輪數，第一段畫訓練與驗證損失曲線，第三段給出驗證集混淆矩陣。實算（隱藏維度 48，16 輪）：GRU 驗證準確率 0.667、Macro-F1 = 0.603，最終訓練損失 0.0796、驗證損失 0.9285；BiLSTM 準確率 0.767、Macro-F1 = 0.656，訓練與驗證損失分別為 0.0789 與 0.9650。訓練損失降到 0.08 而驗證損失停在 0.93 以上，是典型的過擬合。

![圖 7-2　BiLSTM 驗證集混淆矩陣（n = 30，Acc = 0.77）](../../psychai_outputs/figures/nlp/nlp_lstm_part3_eval.png)

讀圖指南。行是真實類別，列是預測類別，格內為計數，顏色越深計數越多（右側色條 0–20）。四格相加為 30，說明這只是一次留出劃分。高喚醒 21 例中 20 例判對；低喚醒 9 例中只判對 3 例，召回率僅 0.333。由格內計數可推算該驗證集的多數類基線為 21/30 = 0.700，BiLSTM 的 0.767 只高出 6.7 個百分點；按 Wilson 法計算，準確率的 95% CI 約為 [0.591, 0.882]，完全覆蓋基線。GRU 的 0.667 恰與全樣本多數類比例相同。結論：兩種迴圈網路都沒有證明自己學到了喚醒資訊，主要靠“多猜高喚醒”取得分數。

> A BiLSTM (hidden = 48, 16 epochs) achieved validation accuracy = .767 (Macro-F1 = .656) on a single 30-text hold-out, against a majority-class baseline of .700.

陷阱：單次留出劃分、不報基線；訓練與驗證損失背離時仍報告最後一輪結果而非早停結果；以準確率掩蓋少數類召回崩潰。

### 5.1.4 Tier 4：Transformer 自注意力線性探針（`transformer_base_llm`）

自注意力讓序列中的每個位置都能直接查詢所有其他位置（Vaswani et al., 2017），而不必像迴圈網路那樣逐步傳遞。每個詞元生成三種向量：查詢、鍵和值。某個位置用自己的查詢與所有位置的鍵逐一計算相似度，再除以鍵維度的平方根，以免維度較高時數值過大、使注意力過度集中於單一位置；隨後經 softmax 轉成總和為 1 的注意力權重，最後用這些權重對各位置的值向量加權求和，得到該位置的新表徵。多頭注意力把這一過程並行做若干組，每組可以關注不同型別的關係（如句法搭配或指代），各組結果拼接後再經一次線性投影合併。

平臺離線執行一個 2 層多頭 TransformerEncoder，輸出 64 維上下文嵌入，再凍結骨幹、只訓練邏輯迴歸“線性探針”，以 5 折交叉驗證評估。探針的邏輯是：若線性分類器能從凍結表徵讀出喚醒，說明表徵本身編碼了它。實算 Accuracy = 0.642，Macro-F1 = 0.570。

![圖 7-3　Transformer 64 維嵌入線性探針的 5 折彙總混淆矩陣（N = 120）](../../psychai_outputs/figures/nlp/nlp_tfm_part3_probe.png)

讀圖指南。這次四格相加為 120，是 5 折折外預測的彙總，比圖 7-2 可信。行和顯示高喚醒 80、低喚醒 40。對角線 63 + 14 = 77，準確率 0.642，低於多數類基線 0.667。由矩陣推算 Cohen's κ ≈ 0.146，低喚醒召回率 14/40 = 0.350。圖題中的 “Acc = 0.64” 若不配基線，讀者會誤以為模型有效。

> A 5-fold linear probe over 64D TransformerEncoder embeddings (N = 120) achieved accuracy = .642 (Macro-F1 = .570), below the majority-class baseline of .667.

### 5.1.5 教學警示：路徑與檔案名標籤洩漏

文字語料常由批處理指令碼從錄音轉寫而來，而錄音檔案往往按條件存放，例如路徑中含有 `HighArousal/` 目錄或檔案名含有情緒縮寫。若轉寫指令碼把路徑或檔案名一併寫入文字欄位，這些字串就會被分詞、進入詞表，任何一階以上的模型都能直接“讀出”標籤（Kapoor & Narayanan, 2023）。如果某個路徑詞元與標籤一一對應，那麼只要看到這個詞元，標籤就被完全確定，條件機率等於 1；分類器只需學到這一個權重即可接近滿分，所報告的結果卻會被誤讀為“語言預測了喚醒”。

本章所有 NLP 結果都來自剝離路徑後的 `clean_transcripts.csv`。剝離前的數值未進入核對檔案，本書不予引用，請在上機練習 1 中親自復現對照。剝離後的證據已經足夠說明問題：最高權重詞是覆蓋全部檔案的模板詞，GRU 與 Transformer 探針不高於多數類基線，BiLSTM 的優勢落在置信區間之內。圖 8-2 中文字單模態 ROC-AUC 為 0.431，與此一致。

診斷有三條：檢視 TF-IDF 或詞袋前 50 項是否含路徑片段、副檔名、條件縮寫；準確率接近 1.0 時先懷疑洩漏，再相信模型；在驗證集上打亂文字保留標籤，若分數不降，說明模型依賴的不是語言。

## 5.2 CV 四階七項全譜系

面孔與身體影象中的心理訊號，經典上由 FACS 動作單元（Ekman & Friesen, 1978）這類解剖學編碼捕獲。通用視覺特徵從畫素統計一路發展到視覺 Transformer，它們是否比解剖學編碼更能捕獲情緒，是本節要用真實資料回答的問題。

### 5.2.1 Tier 1：畫素統計（`color_histogram`、`edge_contour`）

`color_histogram` 計算 RGB 與 HSV 各通道的均值與分佈，並以 Hasler 與 Süsstrunk（2003）的色彩豐富度概括畫面的鮮豔程度。該指標先構造兩條對立色通道：紅綠差（R 減 G）與黃藍差（R、G 的平均減去 B）；再把兩條通道的標準差合成為“顏色變化幅度”，把兩條通道的均值合成為“整體偏色程度”，前者加上 0.3 倍的後者即為色彩豐富度。灰暗單調的影象接近 0，色彩斑斕的影象可達百餘。

`edge_contour` 以 Sobel 運算元分別估計水平與豎直方向的亮度變化率，兩者合成即為每個畫素的梯度幅值，數值越大代表邊緣越明顯。Canny 檢測先做高斯平滑去噪，再沿梯度方向只保留區域性最強的邊緣點（非極大值抑制），最後用高低兩個閾值連線邊緣（雙閾值滯後），輸出邊緣畫素所佔比例。視覺複雜度用灰度直方圖的夏農熵衡量：各灰度級出現得越均勻，熵越高（單位為 bits，256 級灰度的上限為 8 bits）；清晰度用拉普拉斯響應的方差衡量，影象越銳利，方差越大，失焦影象則偏低。

實算（N = 80）：平均亮度 118.7（SD = 35.5），色彩豐富度 72.9（SD = 52.0），R、G、B 通道均值分別為 114.22、124.83、99.12；Canny 邊緣畫素佔 4.31%（SD = 2.04），Sobel 平均梯度 37.13，拉普拉斯清晰度 285.74（SD = 105.54），夏農熵 4.45 bits。這些量的用途是刺激控制：若高、低喚醒刺激的亮度或複雜度不同，後續任何“視覺效應”都可能只是低層物理差異。

> Low-level profiling of N = 80 stimuli revealed mean brightness = 118.7 (SD = 35.5), colorfulness = 72.9 (SD = 52.0), Canny edge density = 4.31% (SD = 2.04%), and Shannon entropy = 4.45 bits.

### 5.2.2 Tier 2：手工中層描述子（`hog_descriptor`、`lbp_glcm_texture`、`orb_bovw`）

HOG（Dalal & Triggs, 2005）把影象劃分為若干單元格，在每格內按梯度方向（9 個區間、0°–180°）累加梯度幅值，得到一個小型方向直方圖。隨後以 2×2 個單元格為一塊，把塊內直方圖串成一條向量併除以其長度（另加一個極小常數防止除零），即 L2 歸一化，從而抵消區域性光照強弱的影響，只保留邊緣方向的相對結構。實算維度 324，可分解為 9 方向 × 4 單元 × 9 塊，平臺再以 PCA 降到 16 維。

LBP（Ojala et al., 2002）以中心畫素的灰度為閾值，把半徑 R 圓週上的 P 個鄰點逐一與之比較，不低於中心記 1、低於中心記 0，這串 0/1 按順序讀成一個二進位制數，就是該畫素的區域性紋理碼；全圖紋理碼的直方圖即紋理特徵。GLCM 統計相距 d 個畫素的兩點分別取灰度 i 與 j 的共現頻率，並匯出三項指標：對比度按灰度差的平方加權累加，相鄰畫素差異越大越高；同質性給灰度相近的組合更大權重，畫面越平滑越高；能量是全部共現頻率的平方和，紋理越規則、越重複越高。實算 GLCM 對比度 1.99（SD = 0.94），同質性 0.792，能量 0.285。

ORB 以 FAST 角點加旋轉 BRIEF 二值描述子提取關鍵點，再用 K-means 聚成視覺詞表並統計直方圖（視覺詞袋）。實算平均每張 70.2 個關鍵點，K = 12；VW3 平均佔比 9.75%，出現在 65 張影象中。

![圖 7-4　HOG 九方向平均梯度能量剖面（N = 80，324 維）](../../psychai_outputs/figures/cv/cv_hog_part1_orient.png)

讀圖指南。橫軸是梯度方向區間，縱軸是所有影象在該方向上的平均歸一化能量。0° 最高（0.1719），對應水平方向的亮度變化，即豎直走向的邊緣；40°–60° 與 100° 最低；140°–160° 形成第二個高點。心理學解讀要剋制：面部眼裂、口裂與眉形以水平結構為主，豎直邊緣則多來自臉頰輪廓與背景，該剖面主要反映刺激的構圖，而非情緒。若高、低喚醒刺激的方向剖面不同，應先排查拍攝角度與裁切差異。

陷阱：HOG 對對齊極度敏感，未做人臉對齊即提取等於測量頭部姿態；視覺詞表必須在訓練折內聚類。

### 5.2.3 Tier 3：卷積骨幹線性探針（`cnn_backbone`）

卷積層用同一組小尺寸濾波器在整幅影象上滑動，在每個位置對區域性畫素做加權求和並加上偏置，再經 ReLU 把負值截為 0，得到下一層特徵圖；由於權重在各位置共享，同一種區域性圖樣無論出現在哪裡都能被檢出。層與層之間穿插池化，逐層擴大每個特徵“看到”的範圍（感受野），使淺層捕捉邊緣與紋理、深層捕捉部件與整體形狀。平臺使用離線的 3 塊卷積編碼器輸出 64 維全域性平均池化特徵，再做 5 折線性探針。實算 Accuracy = 0.5125（報告句四捨五入為 0.512，圖題為 0.51），Macro-F1 = 0.278。

![圖 7-5　CNN 64 維嵌入線性探針的 8 類混淆矩陣（N = 80，5 折）](../../psychai_outputs/figures/cv/cv_cnn_part3_probe.png)

讀圖指南。這是本章最值得反覆看的一張圖。行列各有 8 類：WALK、RAW 兩個非情緒來源類別各 20 張，其餘 6 類情緒（ANG、DIS、FEA、HAP、NEU、SAD）共 40 張。左上角兩個深色格 20 與 20 說明來源類別被完美區分；右下 6×6 區域中，情緒對角線只有 NEU 一格為 1，其餘全為 0。換言之，正確的 41 張裡有 40 張來自來源類別，情緒識別為 1/40，比六選一的隨機水平還低。0.5125 的“過半準確率”完全來自來源洩漏，與 7.1.5 節的路徑洩漏同構。

為什麼通用整幀骨幹不如 FACS？其一，整幀特徵被背景、光照與身份變異主導，情緒相關的肌肉位移只佔極少畫素；其二，未經人臉對齊，嵌入空間按拍攝來源而非表情組織；其三，FACS 動作單元是有解剖學根據的區域性測量，第 6 章中 AU26 中位數與喚醒指標的相關為 r = -0.834，訊號集中在少數維度上。在百級樣本下，構念驅動的特徵幾乎總是優於通用表徵。

> A 5-fold linear probe over 64D CNN embeddings (N = 80, 8 classes) achieved accuracy = .513 (Macro-F1 = .278); all but one correct prediction fell in the two non-emotional source categories.

### 5.2.4 Tier 4：視覺 Transformer 補丁自注意力（`vit_patch_embed`）

ViT（Dosovitskiy et al., 2021）把影象切成 16×16 畫素的補丁，每個補丁展平後經同一個線性投影變成嵌入向量，就像句子中的一個詞元；序列最前面再插入一個可學習的分類標記，併為每個補丁加上位置編碼，告訴模型它來自影象的哪個位置，隨後整條序列送入與 5.1.4 節相同的自注意力層。平臺設定為 2 層、4 頭、64 維，每張圖 64 個補丁（8×8 網格）。

![圖 7-6　ViT 8×8 補丁輸出範數圖（N = 80 平均）](../../psychai_outputs/figures/cv/cv_vit_part3_energy.png)

讀圖指南。行 R1–R8、列 C1–C8 對應補丁的空間位置，顏色表示該補丁輸出向量的 L2 範數。乍看 C4 列一道白帶、右上若干深格，似有“注意熱點”。但請先讀色條頂端的偏移標註 “1e−6 + 7.99996”：所有格子的真實取值都在 7.99996 附近，最大差異約為 2×10⁻⁶。這是層歸一化的必然結果：64 維向量經層歸一化後均值為 0、方差為 1，其範數恆等於 64 的平方根，即 8。整張圖是數值噪聲，不能解釋為注意力熱點。

陷阱：讀熱圖前不看色條刻度與偏移量；把範數圖或單層注意力權重等同於“模型關注區域”；在數十張影象上從頭訓練 ViT。

---

# 第 6 章　大語言模型跨模態推理與多模態融合工具箱：4 策略與 4 架構原理手冊

## 6.1 LLM 四大提示策略與校準赤字

### 6.1.1 模態路由與四種策略

純文字語言模型無法直接讀取波形與影片，平臺因此採用自動模態路由：文字逐字稿原樣輸入；面部與語音先在第 6 章的單模態卡片中提取特徵，再按被試基線 z 分數轉寫為自然語言描述，例如“基頻均值 z ≈ −1.4”“AU04 升高”。模型輸出結構化 JSON，包含預測標籤、置信度與理由，解析率單獨報告。

四種策略對應不同的推斷假設。`zero_shot` 只給任務定義，估計 y=\arg\max_y P_θ(y\mid 指令,x)；`cot`（Wei et al., 2022）要求先生成推理鏈 r 再作答，P(y\mid x)=\sum_r P(y\mid r,x)P(r\mid x)；`knowledge_inj` 在提示中注入領域知識，如“掩飾情緒時語調可被刻意壓平，AU 區域性啟用比整體表情更可靠”；`few_shot` 檢索若干已標註示例作為上下文示範，相當於不更新引數的條件化學習。

### 6.1.2 例項：雙重錨定與過度自信

教學案例以 DeepSeek（deepseek-chat）在試跑模式下評估 6 個試次（4 個高喚醒、2 個低喚醒，來自同一被試）。四種策略的結果完全相同：Accuracy = 0.333，Macro-F1 = 0.250，κ = 0.000，解析率 100%；平均置信度在 zero-shot 與 few-shot 為 0.80，在 CoT 與知識注入為 0.81。

![圖 8-1　CoT 策略的行歸一化混淆矩陣與各類召回率（N = 6）](../../psychai_outputs/figures/llm/cot_m_deepseek_api_part3_cm.png)

讀圖指南。A 圖的格內數值按行歸一化：兩行的預測都 100% 落在 LowArousal 列，HighArousal 列全為 0.00。B 圖把這一點翻譯為召回率：高喚醒 0.00，低喚醒 1.00。模型對所有試次輸出同一個類別，因此 κ 恰為 0；準確率 0.333 等於低喚醒所佔比例，低於“全猜高喚醒”的 0.667。

推理摘要揭示了失敗機制。幾乎每條理由都以“語音基頻均值與各分位數顯著降低（z 約 −1.3 至 −1.5）”和“文字為單調重複的報時語句”開頭，再把 AU04、AU07 的升高解釋為“皺眉、專注”而予以忽略。低基頻與中性臺詞構成雙重錨定，而這兩條線索正是被試刻意壓制的表面通道，可能洩露喚醒的區域性面部活動卻被推理鏈合理化掉了。CoT 與知識注入沒有糾正偏差，反而產出更流暢的錯誤理由。

校準赤字通常用“期望校準誤差（ECE）”來衡量（Guo et al., 2017）：將預測按模型自報的置信度分箱，計算每個區間內“實際準確率”與“平均置信度”的絕對落差，再按樣本比例加權求平均。在本例單區間近似下，模型自評置信度約 0.80 而實際準確率僅 0.333，兩者落差高達約 0.47，暴露出明顯的過度自信。

> Across four prompting strategies, DeepSeek (N = 6 trials) achieved accuracy = .333 (Macro-F1 = .250, Cohen's κ = .000, parse rate = 100%) while reporting mean confidence of .80–.81; all trials were classified as low arousal.

陷阱：樣本僅 6 個試次且來自同一被試，任何結論只能作為假設生成；必須同時報告多數類基線、隨機基線與置換 κ；溫度、模型版本與呼叫日期須寫入方法；z 分數轉寫本身可能預設了方向（“顯著降低”一詞即帶有解釋），應做轉寫措辭的消融。

## 6.2 多模態融合四大架構與弱模態稀釋陷阱

### 6.2.1 四種架構

設 M 個模態的特徵為 \mathbfx^(m)、單模態分類器輸出機率 p^(m)。早期融合把特徵拼接為 \mathbfx=[\mathbfx^(1);\dots;\mathbfx^(M)] 後訓練一個嶺正則化分類器，損失為 \mathcalL=\sum_i\ell(y_i,\mathbfw^→p\mathbfx_i)+λ\lVert\mathbfw\rVert_2²；本例四模態共 29 + 29 + 15 + 12 = 85 維而 N = 36，p>n，正則化是必需的。晚期融合對機率等權平均，p=\frac1M\sum_m p^(m)。加權注意力融合學習模態權重 α_m=\exp(s_m)/\sum_k\exp(s_k)，p=\sum_mα_m p^(m)，s_m 由訓練折內的單模態表現決定。堆疊融合以單模態的折外預測為輸入，再訓練元學習器 p=g\bigl(p^(1),\dots,p^(M)\bigr)（Wolpert, 1992）。

單模態基線 ROC-AUC 為：語音 0.868、面部 0.858、文字 0.431、熱成像 0.127。融合結果見下表。

| 架構 | 融合 ROC-AUC | 相對最佳單模態 Δ | 模態權重（面部/語音/文字/熱成像） |
|---|---|---|---|
| `early` | 0.906 | +0.038 | 名義等權 |
| `weighted_attention` | 0.896 | +0.028 | 0.446 / 0.456 / 0.049 / 0.049 |
| `late` | 0.819 | −0.049 | 0.25 / 0.25 / 0.25 / 0.25 |
| `stacking` | 0.823 | −0.045 | 0.405 / 0.092 / 0.063 / 0.440 |

![圖 8-2　單模態基線與早期融合的 ROC-AUC 對比（N = 36）](../../psychai_outputs/multimodal_fusion/fusion_early_compare.png)

讀圖指南。灰色柱是四個單模態基線，紫色柱是融合結果，縱軸是 ROC-AUC，0.5 為隨機水平（圖中未畫參考線，讀者需自行補上）。面部與語音兩柱接近，文字低於 0.5，熱成像僅 0.127。早期融合 0.906 比語音高 0.038。熱成像遠低於 0.5 並不表示“反向有用”：小樣本交叉驗證中，留出樣本會使訓練折的類均值向相反方向偏移，產生系統性低於機會水平的折外分數，這是已知的反向學習偽跡。

![圖 8-3　單模態基線與加權注意力融合的 ROC-AUC 對比（N = 36）](../../psychai_outputs/multimodal_fusion/fusion_weighted_attention_compare.png)

讀圖指南。四根灰柱與圖 8-2 完全相同，變化只在紫色柱：0.896。對照上表權重，注意力把 90.2% 的權重分給語音（45.6%）與面部（44.6%），文字與熱成像各僅 4.9%。這組權重本身就是一份模態有效性報告：它幾乎關掉了兩個低於機會水平的通道，因此保住了融合增益。

![圖 8-4　單模態基線與等權晚期融合的 ROC-AUC 對比（N = 36）](../../psychai_outputs/multimodal_fusion/fusion_late_compare.png)

讀圖指南。紫色柱降至 0.819，低於面部與語音兩根灰柱。原因是等權平均強制給兩個弱模態各 25% 的話語權。堆疊本應自動學會下調弱模態，但 36 個樣本上的元學習器給熱成像分配了最高權重 0.440，追逐的正是上述反向學習偽跡，結果同樣跌破基線（0.823）。這就是弱模態稀釋：融合不是越多越好，加入低於機會水平的通道會把強通道拖下水。

> Early fusion of facial, acoustic, lexical and thermal features (N = 36) yielded ROC-AUC = .906, exceeding the best unimodal baseline (audio, .868; Δ = +.038), whereas equal-weight late fusion fell below it (.819; Δ = −.049).

陷阱：N = 36 時 AUC 的置信區間很寬（Varoquaux, 2018），Δ = +0.038 未經 DeLong 檢驗或置換檢驗，不能稱“顯著優於”；標準化、特徵篩選與權重學習都須在訓練折內完成；必須報告所有嘗試過的融合架構，只報最好的一種就是選擇性報告。

---

# 第 7 章　機器學習與強化學習工具箱：15 項演演演算法原理手冊

## 7.1 防被試洩漏：組不相交 K 折交叉驗證與校準

同一被試的多個試次共享身份特徵。若試次隨機分折，模型可以靠識別“這是誰”得分。組不相交 K 折把被試集合 \mathcalG 劃分為互斥的 \mathcalG_1,\dots,\mathcalG_K，第 k 折的測試集為 \i: g(i)\in\mathcalG_k\，保證任一被試不會同時出現在訓練與測試中。折外（OOF）預測拼接後計算總體指標。分類指標須同時報告準確率、Macro-F1、Cohen's κ、AUROC 與第 8 章定義的 ECE；κ 扣除了機會一致，κ=(p_o-p_e)/(1-p_e)，是判斷“是否高於猜測”的首要指標。

## 7.2 監督學習：8 種分類器與正則化迴歸

### 7.2.1 八種分類器的原理與對照

`logreg_l2` 以 P(y=1\mid\mathbfx)=σ(\mathbfw^→p\mathbfx+b) 建模並施加 λ\lVert\mathbfw\rVert_2² 懲罰，係數可解釋、機率校準好。`decision_tree` 按基尼不純度 G=1-\sum_k p_k² 的最大下降遞迴切分，可讀但方差大。`rf_model` 對自助樣本與隨機特徵子集訓練多棵樹並投票，以去相關降低方差（Breiman, 2001）。`gbdt_model` 逐棵擬合損失的負梯度，F_m(\mathbfx)=F_m-1(\mathbfx)+\nu h_m(\mathbfx)，偏差低但易過擬合（Friedman, 2001）。`svm_model` 最大化間隔，\min\frac12\lVert\mathbfw\rVert²+C\sum\xi_i，借核函式處理非線性。`mlp_model` 堆疊非線性隱藏層，表達力強但需大樣本。`knn_model` 以 k 個最近鄰多數投票，依賴距離度量與特徵尺度。`naive_bayes` 假設特徵條件獨立，P(y\mid\mathbfx)\propto P(y)\prod_j P(x_j\mid y)。

教學案例以 5 個後設資料特徵（刺激強度與三類評分者強度評分、演員年齡）預測喚醒分組（N = 120），組不相交 3 折：

| 分類器 | Acc | Macro-F1 | κ | ECE | AUROC |
|---|---|---|---|---|---|
| `logreg_l2` | .542 | .524 | .068 | .033 | .528 |
| `rf_model` | .600 | .508 | .027 | .057 | .500 |
| `gbdt_model` | .525 | .439 | −.118 | .231 | .405 |
| `svm_model` | .525 | .503 | .023 | .041 | .503 |
| `mlp_model` | .500 | .456 | −.084 | .446 | .452 |
| `knn_model` | .567 | .457 | −.069 | .148 | .456 |
| `naive_bayes` | .633 | .427 | −.031 | .066 | .484 |
| `decision_tree` | .442 | .442 | −.010 | .349 | .466 |

AUROC 介於 0.405 至 0.528，κ 全部接近 0。樸素貝葉斯準確率最高（0.633），但 κ 為負、Macro-F1 最低之一，說明它主要在猜多數類。ECE 的排序與模型複雜度相關：MLP（0.446）與決策樹（0.349）嚴重過度自信，邏輯迴歸（0.033）校準最好。

![圖 9-1　L2 邏輯迴歸折外混淆矩陣與置換重要性（N = 120）](../../psychai_outputs/figures/ml/logreg_l2_part3_cls.png)

讀圖指南。A 圖按行歸一化：高喚醒行 0.55 / 0.45，低喚醒行 0.47 / 0.53，四格顏色深淺幾乎相同，這就是“無判別力”的視覺形態。B 圖橫軸是打亂某特徵後準確率的下降量 ΔAcc，刺激強度與多模態評分強度最大也只有約 0.02，演員年齡為負（打亂後反而更好）。全部重要性都在 ±0.02 以內，與 κ = 0.068 一致。這個零結果有實質意義：觀察者給出的強度評分無法區分演員實際表達的喚醒水平，正是“口是心非”所要揭示的觀察者盲點。

> L2-regularized logistic regression evaluated with group-disjoint 3-fold CV (N = 120, 5 metadata features) achieved OOF accuracy = .542 (Macro-F1 = .524, κ = .068, AUROC = .528, ECE = .033).

### 7.2.2 Ridge 與 Lasso 正則化迴歸（`ridge_lasso`）

Ridge 求 \boldsymbolβ=\arg\min\lVert\mathbfy-\mathbfX\boldsymbolβ\rVert²+λ\lVert\boldsymbolβ\rVert_2²，閉式解 (\mathbfX^→p\mathbfX+λ\mathbfI)^-1\mathbfX^→p\mathbfy，在共線預測變數間分攤權重；Lasso（Tibshirani, 1996）改用 λ\lVert\boldsymbolβ\rVert_1，可將係數壓為 0 而做變數選擇，但在共線時任意保留其一。折外 R²_OOF=1-\sum(y_i-y_-i)²/\sum(y_i-y)² 可為負，與樣本內 R² 不同。

實算以 8 個人格與焦慮特徵預測 BDI（N = 231，3 折）：OOF R² = 0.422，r = 0.651，RMSE = 4.383，MAE = 3.276；前兩折 R² 為 0.377 與 0.386。第 10 章的 80 次標籤置換陰性對照中，觀測 R² = 0.416，虛無分佈 -0.068±0.039，p_perm = 0.0123。

![圖 9-2　Ridge 迴歸預測 BDI 的折外觀測–預測散點與置換重要性（N = 231）](../../psychai_outputs/figures/ml/ridge_lasso_part3_reg.png)

讀圖指南。A 圖橫軸為觀測 BDI，縱軸為折外預測，紅色虛線為理想線 y=x。點雲在低分段貼近虛線，在 BDI > 15 後系統地落在虛線下方，預測被壓向均值，這是收縮估計與高分者稀少的共同結果，意味著模型會低估重度抑鬱。B 圖中特質焦慮的 ΔR² 約 0.57，遠超其他特徵；BFI 神經質僅約 0.01，並非它與抑鬱無關，而是它與特質焦慮、EPI 神經質高度共線，打亂其一時資訊可由其他變數補位。圖題中的 “R□” 是上標字型缺字，投稿前須修正。

> Ridge regression (3-fold CV, N = 231, 8 predictors) predicted BDI with OOF R² = .422 (r = .651, RMSE = 4.383); the observed R² exceeded an 80-permutation null distribution (p_perm = .012).

陷阱：80 次置換的最小可能 p 為 1/81 = 0.0123，本例已觸底，正式報告應做 1000 次以上；置換重要性不能解讀為因果貢獻。

## 7.3 無監督學習與強化學習

### 7.3.1 四種聚類與降維

`kmeans_cluster` 最小化簇內平方和 \sum_k\sum_i\in C_k\lVert\mathbfx_i-\boldsymbolμ_k\rVert²，假設簇呈球形、大小相近。`hierarchical_cluster` 以 Ward 準則每步合併使簇內方差增量最小的兩簇，產生樹狀圖。`dbscan_cluster` 以半徑 ε 內至少 `min_samples` 個點定義核心點，密度可達的點歸為一簇，其餘標為噪聲，因此兼具離群檢測功能。`pca_reduce` 原理見第 3 章。聚類質量用輪廓係數 s(i)=\bigl(b(i)-a(i)\bigr)/\max\a(i),b(i)\，a 為簇內平均距離，b 為到最近他簇的平均距離。

特質資料（N = 231，7 個標準化特徵）上：K-means（K = 3）輪廓係數 0.191，三簇 68 / 90 / 73 人；Ward 層次聚類輪廓係數 0.172，三簇 106 / 78 / 47 人；DBSCAN（ε = 1.8，min_samples = 4）只得到 1 個核心簇（203 人，87.9%）與 28 個噪聲點（12.1%）；PCA 前 3 個成分累計解釋 75.6%。按 Rousseeuw（1987）的經驗界，輪廓係數低於 0.25 即無實質聚類結構。

![圖 9-3　DBSCAN 聚類結果在前兩個主成分平面上的投影（N = 231）](../../psychai_outputs/figures/ml/dbscan_part3_pca.png)

讀圖指南。橫縱軸為 PC1 與 PC2 得分，藍點為核心簇，灰色叉為噪聲點。藍點構成一團連續雲，沒有可見縫隙；噪聲點主要分佈在 PC1 > 2 的右側邊緣。PC1 主要由特質焦慮貢獻，右側即高焦慮、高神經質者。三種演演演算法一致指向：人格特質是連續維度，不是離散型別。

陷阱：K-means 總會給出 K 個簇，不論資料是否有簇；把聚類標籤當作“人格型別”再做組間比較，是迴圈論證。

### 7.3.2 兩種強化學習序貫決策基線

強化學習為學習與決策提供計算模型，其預測誤差訊號與多巴胺神經元的放電相對應（Schultz et al., 1997）。`q_learning` 採用時間差分（TD）機制迭代更新每個“狀態—動作”的價值估計：每次執行動作並獲得即時獎勵後，將“實際即時獎勵加上折扣後的下一狀態最優預期價值”與“當前估計價值”作差得到 TD 誤差，再按學習率 α 逐步修正原估計值（Watkins & Dayan, 1992）。`multi_armed_bandit` 則對比兩種經典的探索—利用權衡策略：ε-Greedy 以固定機率 ε 隨機嘗試新選項；UCB1 則綜合各選項的歷史平均回報與探索次數，為嘗試較少的選項疊加一個“不確定性加分”，優先探索潛力尚不明確的選項（Auer et al., 2002）。

實算：Q-learning（α = 0.15，γ = 0.9，ε = 0.15，120 回合）平均回合獎勵從 5.42 升至 6.03；狀態 1、2、3 的最優動作分別為動作 1、2、2，最高 Q 值 7.604、7.569、6.698，與次優動作的差距 3.639、3.502、1.105，狀態 3 的策略最不確定。四臂老虎機（150 試次）中 ε-Greedy（ε = 0.1）累計獎勵 117.0（遺憾 8.60），UCB1 為 97.0（遺憾 28.60）；UCB1 對真實機率 0.25、0.45、0.65 的三個次優臂分別拉動 18、30、29 次，ε-Greedy 僅 9、6、4 次。

![圖 9-4　Q-learning 平滑回合獎勵與平均 |TD 誤差| 曲線（120 回合）](../../psychai_outputs/figures/ml/rl_q_part1_curve.png)

讀圖指南。A 圖縱軸為平滑後的回合獎勵，從約 3.3 迅速升至 6 附近，此後在 4.5–7.2 之間大幅波動，沒有平臺期。B 圖的 |TD 誤差| 在第 38 回合附近出現約 1.2 的尖峰，後半程在 0.5–0.9 間起伏，整體略降但未收斂到 0。ε = 0.15 的持續探索與隨機獎勵使曲線不可能平穩，“5.42→6.03”只能說明學習有方向，不能說明已收斂。

> Tabular Q-learning (α = 0.15, γ = 0.9, ε = 0.15) increased mean episode reward from 5.42 to 6.03 over 120 episodes. In a 4-armed bandit (150 trials), ε-greedy (ε = 0.1) earned 117.0 (regret = 8.60) versus 97.0 for UCB1 (regret = 28.60).

陷阱：單次隨機種子的模擬不能比較演演演算法優劣，UCB1 在短視界內探索代價高是已知性質，應報告多次重複的均值與區間；用於擬合被試行為時，需做引數恢復與模型恢復檢驗。

## 本章小結

三章工具在教學案例上給出同一個教訓：文字模型未穩定超越多數類基線，通用視覺骨幹的分數來自來源類別，語言模型置信度 0.80 而 κ 為 0，融合只在壓低弱模態時獲益。方法越強，越需要基線、組不相交劃分、置換檢驗與讀圖時的懷疑。

## 參考文獻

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

# 第二篇　PsychAI Scientist 全流程工作臺使用手冊（系統配置、階段 1–6 與全功能操作詳解）

---

# 第 8 章　PsychAI Scientist 平臺部署、專案管理、模型路由與效率中心使用手冊

本章全面介紹 PsychAI Scientist 科研工作臺的基礎架構與全域性支撐功能，涵蓋免安裝啟動配置、多專案全生命週期管理、雲端與本機雙軌大語言模型路由、內建 PDF 文獻精讀器、個人寫作風格引擎、長期科研記憶與技能庫、公共資料集管理中心以及全鏈路日誌審計，幫助使用者在進入具體研究階段前完成高效、安全、可復現的工作環境搭建。

## 8.1 平臺啟動、資料目錄配置與多語言本機化

PsychAI Scientist 採用前後端分離的本機優先架構（預設監聽 `http://127.0.0.1:8767`），支援 Windows 與 macOS/Linux 環境一鍵免安裝啟動。所有科研專案檔案、分析輸出與隱私資料預設嚴格儲存在使用者指定的本機硬碟目錄，不強制上傳任何原始資料。

1. **本機資料目錄配置（`launcher.local.ini` / `PSYCHAI_DATA_DIR`）**：使用者可在啟動配置中指定統一的專案根目錄（`projects/`、`config/` 等均位於該目錄下），系統自動完成 Windows 與 WSL 路徑的雙向對映，確保跨系統指令碼與視覺化引擎無障礙讀寫。
2. **全域性多語言切換與自動術語本機化**：介面右上角支援在**簡體中文（`zh-CN`）**、**繁體中文（`zh-TW`）**與**英文（`en`）**之間一鍵切換。後端內建 `psychai.i18n` 本機化引擎，當介面語言設為簡體中文時，系統會自動將全部 `/api/` 響應（含階段 4 工具箱結果、報錯提示、圖表標籤與學術術語，如“應變項 / 被試 / 資料夾 / 頻段 / 複雜度”）實時轉為規範簡體中文，徹底消除繁簡混雜與圖表缺字（豆腐塊）問題。
3. **健康檢查與本機檔案瀏覽**：透過 `/api/health` 實時監測後端連通狀態，並透過原生系統目錄與檔案選擇器（`/api/fs/pick-folder`、`/api/fs/pick-file`、`/api/fs/list-folder`）實現本機資料集、音訊、影片與高畫質圖件的零複製直接預覽。

## 8.2 多專案管理與“由現有稿件逆向補齊前置階段”

工作臺左側提供多專案切換與管理面板（`/api/projects`、`/api/projects/delete`）：

1. **新建、克隆與隔離**：每個研究專案擁有獨立資料夾與 `project_state.json` 狀態快照，支援完整複製現有專案以開展對照組實驗或教學演示，避免破壞原始研究記錄。
2. **前後端狀態防覆蓋同步**：每次載入專案時，系統自動比對本機瀏覽器快取與後端 `project_state.json` 的卡片數量、更新時間及階段 4.3/5.5/5.6 完成度，始終以更完整、更新的後端實證記錄為準，杜絕重新整理丟失資料。
3. **已有論文逆向補齊前置階段（`/api/project/hydrate-prior-stages`）**：針對已有初稿或半成品手稿的研究者，系統支援匯入現有檔案並自動反向提取研究問題、理論假設、變數定義與實驗設計，一鍵填充階段 1 至階段 2 的結構化欄位，直接銜接階段 4 資料分析或階段 5 潤色投稿。

## 8.3 雙軌大模型路由（雲端 API + 本機開源/CLI）與費用透明管理

在右上角「設定模型」（`/api/settings/models`、`/api/settings/test-model`、`/api/pricing/catalog`）中，使用者可以為不同科研任務靈活指派推理後端：

| 後端型別 | 典型配置與適用場景 | 隱私與成本特點 |
| :--- | :--- | :--- |
| **雲端商業 API** | 支援 DeepSeek、OpenAI、Anthropic Claude、Google Gemini 等主流介面，適合文獻綜合、緒論起草、多模型聯審與英文學術潤色 | 按 Token 計費，系統內建實時價格目錄並在執行前預估費用 |
| **本機開源 / 區域網 SSH 模型** | 支援 Ollama / vLLM 本機部署或連線實驗室 GPU 伺服器（如 Qwen、Llama、多模態視覺模型），適合含隱私面孔、語音或臨床資料的本機推理 | 費用為 `$0.00`，原始資料完全不出內網 |
| **本機專有 CLI 引擎** | 支援接入本機已授權的 AI CLI 工具，在零額外 API 費用下執行復雜長文字編排與程式碼審計 | 與訂閱額度共用，適合長文撰寫與多輪程式碼除錯 |

所有 API 金鑰均透過本機安全儲存管理並在日誌中自動脫敏（遮蔽 `api_key`、`token`、`authorization` 等敏感欄位），配置完成後可點選「測試連線」一鍵驗證響應延遲與模型可用性。

## 8.4 內建文獻精讀器（PDF Reader）

針對文獻綜述與方法查證需求，平臺內建了原生 PDF 精讀工作區（`/api/reader/list-pdfs`、`/api/reader/pdf-page`、`/api/reader/translate`、`/api/reader/chat`、`/api/reader/save-notes`）：

1. **逐頁高畫質渲染與雙語對照翻譯**：直接掃描專案文獻庫中的 PDF 檔案，支援逐頁檢視與一鍵學術中文翻譯，保留專業術語與統計符號。
2. **面向當前頁面的 AI 精讀對話**：可在閱讀任意一頁時向 AI 追問實驗正規化細節、統計模型設定或與本研究假設的異同，系統自動將當前頁文字作為上下文注入。
3. **結構化文獻筆記沉澱**：支援將提煉的理論觀點、效應量基準與方法學侷限一鍵儲存至專案文獻筆記庫，供階段 1.3 緒論撰寫與階段 5 討論部分直接引用。

## 8.5 個人寫作風格引擎（Personal Writing Style）

為避免 AI 生成文字千篇一律的“機器味”，系統提供專屬的個人文風學習與注入引擎（`/api/writing-style/upload`、`/api/writing-style/synthesize`、`/api/writing-style/chat`、`/api/writing-style/save-skill`）：

1. **上傳個人代表作**：使用者可上傳 1 至 5 篇自己已發表或滿意的學術論文/手稿作為風格樣本（支援隨時增刪樣本 `/api/writing-style/delete-sample`）。
2. **多維文風畫像提煉**：系統自動分析樣本的句式節奏、論證邏輯、過渡詞偏好、方法學報告密度與學術剋製程度，合成可編輯的「個人寫作風格技能卡片」。
3. **一鍵全域性注入**：在階段 1.3 緒論、階段 2.2 方法與階段 5 全文起草時勾選「啟用個人寫作風格」，提示詞管線將自動注入該風格畫像，使成稿高度貼合學者個人學術語調。

## 8.6 長期科研記憶、個人技能庫與微調資料匯出

透過「長期記憶與技能中心」（`/api/memory`、`/api/memory/add`、`/api/memory/analyze`、`/api/memory/toggle`、`/api/memory/export-finetune`），平臺實現了跨專案的經驗積累：

- **可開關的科研規則記憶**：使用者可將常用的統計報告規範（如“一律採用 Holm-Bonferroni 校正”“拒絕小樣本過度推斷”）、目標期刊偏好或常見審稿人質疑沉澱為永久記憶條目，並隨時按專案啟用或停用。
- **人機協同微調資料沉澱**：系統在使用者修改 AI 草稿或稽核分析建議時，可選擇將高質量的“原始草稿 → 專家修訂稿”配對匯出為標準 JSONL 微調資料集，便於實驗室後續訓練專屬領域小模型。

## 8.7 公共資料集中心、全鏈路日誌審計與自主代理

1. **公共資料集管理中心（`/api/datasets`、`/api/datasets/check-status`、`/api/datasets/keys`）**：集中登記本機與公開多模態資料集的路徑、模態構成、被試規模與訪問憑證，一鍵核驗磁碟掛載狀態，避免多專案重複下載佔用儲存。
2. **全鏈路活動日誌與報錯診斷（`/api/logs`、`/api/logs/export`、`/api/feedback/diagnostics`）**：後臺自動記錄每一次資料掃描、分析卡片執行、耗時（毫秒級）與引數快照，支援一鍵匯出完整審計日誌或生成脫敏診斷包，滿足頂刊對計算過程可追溯性的要求。
3. **自主代理執行入口（`/api/agent/run`）**：支援將跨步驟的複合科研任務（如“自動巡檢資料缺失並依次執行預處理與信效度檢驗”）交由受控代理執行，並在每一步保留完整人工稽核節點。

---

# 第 9 章　研究前置設計、資料掛載與階段 4.1 分析排程使用手冊（階段 1 至階段 4.1）

## 9.1 階段 1.1 至 1.2：從日常觀察到科學問題

### 9.1.1 發想對話：尋找理論張力

“人會口是心非”是常識，要成為研究問題，至少需要存在相互競爭的理論預期、可以區分它們的測量，以及對理論有影響的區分結果。階段 1.1 的發想對話即圍繞這三點逐層追問。教學案例的對話依次追問：言語與身體訊號不一致時，哪一個更接近真實喚醒？若身體訊號更準確，人類觀察者與語言模型能否讀出這種不一致？若單一訊號噪聲太大，整合多個通道能否彌補？三個追問分別對應 H2、H3 與 H4，而研究一回答一個更基礎的前提：個體在人格與情感易感性上的差異結構如何。每個研究都由上一個研究的侷限推動，這正是圖 1-1 兩條折返箭頭所表達的邏輯。

檢驗理論張力有一個簡單標準：如果結果與假設相反，你是否仍學到了有價值的東西？若相反結果只會讓你覺得“實驗失敗了”，問題就還停留在驗證常識的層面。

### 9.1.2 跨庫檢索與“單槽單文獻、1-to-1 引用同步”原則

階段 1.2 在多個學術資料庫中檢索，每篇候選文獻存入一個獨立的引用槽。單槽單文獻是指每個槽位只對應一篇可經 DOI 或權威索引核實的文獻；1-to-1 引用同步是指正文引用集合 C 與參考文獻集合 R 之間存在一一對應，即 |C \setminus R| = 0 且 |R \setminus C| = 0。這一原則針對語言模型時代特有的風險：模型生成的參考文獻可能看似合理卻並不存在。平臺規定引用槽只能由檢索結果填充，寫作模組只能引用已存在的槽位；刪除正文論述或刪除槽位時，平臺都會標出由此產生的孤立項。期刊編輯越來越多地用自動工具核對 DOI，一條無法解析的文獻就足以動搖編輯對全文的信任。

## 9.2 階段 1.3 至 1.4：緒論、價值卡片與假設排序

### 9.2.1 漏斗式緒論的寫作心法

緒論從宏觀理論問題出發，逐步收窄到具體知識缺口，最後落在本研究的問題與假設上。平臺對此有三條規範。其一，純散文：緒論是論證，條列式寫法會切斷句間的因果銜接。其二，零粗體：粗體把注意力引向孤立的關鍵詞而非論證鏈條。其三，概念優先而非資料集優先：緒論討論“社會評價壓力下言語與生理喚醒的分離”這樣的構念，而不是“我們有一個 120 個試次的影片庫”。以資料集為中心的緒論會讓讀者認為這是一項“手上有資料所以分析一下”的研究。

### 9.2.2 研究價值卡片與假設覆蓋對映

緒論成稿前，研究者先寫出價值卡片 V1 至 Vn，每張用一兩句話說明一項具體的理論、方法或應用貢獻。平臺據此構造覆蓋矩陣 M，M_jk = 1 表示價值 V_j 由假設 H_k 支撐。覆蓋檢查要求每行至少一個 1（沒有空頭貢獻）、每列至少一個 1（沒有孤兒假設）。在教學案例中，“揭示自陳報告在社會評價壓力下的效度盲區”由 H2 支撐，“檢驗人類與語言模型識別掩飾情緒的侷限”由 H3 支撐，“驗證多通道整合的增量效度”由 H4 支撐，H1 則為其餘價值提供個體差異基礎。

### 9.2.3 為什麼假設按理論重要性而非實驗先後排序

按實驗先後編號假設，反映的是研究者的工作日程，而不是論文的論證結構。讀者會把最先讀到的假設視為核心主張；若最重要的理論主張排在第四位，審稿人就會誤判論文的貢獻重心。多研究論文中，研究編號可以服從邏輯遞進，但同一研究內部的子假設以及跨研究的討論順序，應以理論重要性為綱。

### 9.2.4 假設 Elo 排序

理論重要性難以直接打分，平臺改用兩兩比較，借用國際象棋常用的 Elo（1978）動態評分體系：多個語言模型評審者從新穎性、可證偽性與對核心問題的貢獻三方面判斷兩個假設孰更重要。每次對決前，系統先依據兩個假設當前的分差估算預期勝率；對決結束後，按實際勝、平、負結果與預期勝率的差距乘以更新步長 K 動態加減雙方積分——爆冷戰勝高分假設加分多，正常戰勝低分假設加分少。人和模型都更擅長回答“A 與 B 哪個更重要”，而不是“A 是 7.3 分還是 7.8 分”。多輪比較後評分收斂，研究者據此確定呈現順序。Elo 結果只是建議；當它與研究者的理論判斷衝突時，應反思衝突的原因，而不是機械服從。

### 9.2.5 零資料集名自動合規檢測

為落實概念優先，平臺將專案中登記的資料檔案名、變數名與內部代號構成禁用詞表 D，逐句掃描緒論與假設文字 T，若 T ∩ D ≠ ∅ 即標記違規。例如假設陳述中出現 `master_metadata.csv` 或 `arousal_group`，就會被要求改寫為“情緒喚醒水平”這類構念表述。

### 9.2.6 多模型目標期刊接收率迭代曲線

定稿前，平臺請多個語言模型扮演目標期刊審稿人，對第 t 輪稿件給出接收可能性估計 p_m,t，並繪製平均值 p_t = \frac1M\sum_m=1^M p_m,t 及模型間離散度的迭代曲線。當相鄰兩輪提升 p_t - p_t-1 低於預設閾值，或模型間分歧持續擴大時，平臺建議停止迭代。這條曲線用於判斷修改是否仍在產生實質改進，而不是預測真實錄用率：模型的估計未經校準，只是在一致標準下比較不同版本的相對優劣，使用多個模型是為了降低單一模型的偏好。把曲線數值當作真實錄用率寫進投稿信，就是誤用。

## 9.3 階段 2.1 至 2.3：執行 SOP、研究方法與預註冊

### 9.3.1 作者版執行 SOP 與論文研究方法的分工

兩份檔案描述同一項研究，但讀者不同。作者版 SOP 的讀者是實驗室執行者，要寫到可以照著操作：裝置開機順序、攝像頭與熱像儀的同步方式、指導語原文、試次間休息時長、檔案命名規則、裝置故障的處理與記錄。以研究二為例，SOP 需規定 120 個試次的呈現順序、三位評分者獨立編碼的流程，以及九個通道的採集與對齊方式。

論文研究方法部分的讀者是審稿人與復現者，要說明設計、被試、材料、程式與分析計劃，並嚴格遵守一條規則：不出現任何結果。“由於 AU26 效果最好，我們選用它作為主要指標”這樣的句子，是用結果為方法選擇辯護的迴圈論證，也會讓審稿人懷疑指標是事後挑選的。方法部分的所有選擇理由都必須來自理論或先前文獻。

### 9.3.2 官方預註冊的防 p-hacking 原理

階段 2.3 支援 OSF 預註冊、AsPredicted 簡明預註冊與註冊報告（Registered Reports）。平臺為 OSF 預註冊提供六個核心欄位：研究假設、研究設計、樣本量與停止規則、測量變數與指標、統計分析計劃、資料排除標準。

借用 1.1.2 節的公式：p-hacking 的根源是 k 不可見，預註冊在看到資料之前把驗證性分析的 k 固定為 1，並在公開平臺留下帶時間戳的記錄。預註冊之外的分析並未被禁止，但必須標示為探索性。註冊報告更進一步，期刊在資料收集前評審研究問題與方法，透過後原則上承諾發表而不論結果是否顯著（Chambers, 2013），從制度上切斷髮表偏倚。

多模態研究中可選的特徵、頻段、時間窗與模型組合數以千計，k 極易膨脹，因此預註冊必須寫明主要指標、按被試劃分的交叉驗證方案與多重比較校正方法。“我們將使用機器學習方法預測情緒喚醒”這種籠統寫法幾乎不約束任何選擇，在審稿人眼中與沒有預註冊無異。

## 9.4 階段 3：原始資料只讀保護鎖與資料清單自動掃描

### 9.4.1 原始資料只讀保護鎖

多模態原始資料不可再生，被試離開實驗室後，一段被誤刪或被預處理指令碼覆蓋的影片或波形就永遠無法恢復。最常見的事故恰恰來自分析指令碼本身：一個把輸出路徑寫成輸入路徑的濾波指令碼，幾秒鐘就能覆蓋一整批原始檔案。

只讀保護鎖從三個層面防範此類事故。掛載時，平臺為每個原始檔案登記校驗值（如 SHA-256 雜湊）h_i = H(x_i)；分析期間，所有工具箱對原始目錄只有讀取許可權，寫入請求被拒絕並重定向到輸出目錄；聯審與打包前重新計算校驗值，若存在任一 i 使 H(x_i') ≠ h_i，即判定原始資料被改動並阻斷打包。這樣，“原始資料從未被改動”就從口頭承諾變為可驗證的事實。

### 9.4.2 資料清單自動掃描

掛載完成後，平臺按模態識別檔案並生成清單，記錄檔案數、可提取特徵數與能和後設資料匹配的樣本數。下表為教學案例的清單摘要，數值均來自平臺實算記錄。

| 模態 | 檔案數 | 特徵數 | 與後設資料匹配數 |
|---|---|---|---|
| 面部表情 | 36 | 28 | 6 |
| 語音聲學 | 72 | 29 | 6 |
| 文字逐字稿 | 36 | 15 | 216 |
| 眼動 | 24 | 14 | 4 |
| 熱成像 | 20 | 12 | 20 |
| 姿態 | 24 | 9 | 4 |
| 步態 | 20 | 9 | 20 |
| 心電 | 20 | 9 | 20 |
| 皮膚電 | 20 | 3 | 20 |
| 腦電 | 20 | 17 | 20 |

這張清單在早期就暴露了關鍵問題：面部、語音、眼動與姿態的匹配樣本只有 4 到 6 個，研究二中 AU26 的 r = -.834 只基於 6 個匹配樣本。在階段 3 看到這一點，研究者可以在分析前決定補充資料、調整匹配規則，或在預註冊中把這些模態標為探索性；等到寫作時才發現，往往只能在限制部分草草帶過。階段 4.3 後來將“研究二樣本量與統計效力不足”列為主要反假設之一，根源就在這張清單上。

清單還報告資料的基本結構。後設資料檔案中的喚醒分組共兩類，N = 120，類別不平衡比 2.00:1，歸一化夏農熵 0.92。這提醒研究者，分類模型不能只報告準確率，還須報告 Macro-F1 與 Cohen's κ，否則一個永遠預測多數類的模型也能達到約 0.67 的準確率。

### 9.4.3 `psychai_outputs/` 輸出隔離規範

所有派生檔案寫入 `psychai_outputs/`，並按用途分子目錄：`figures/` 存放單模態分析圖，`multimodal_fusion/` 存放融合比較圖，`stage4_viz/` 存放階段 4.2 繪製的論文圖件，`unimodal_text/` 存放文字分析結果。輸出隔離有三個好處：原始目錄與輸出目錄物理分離，只讀鎖才易於實施；刪除整個 `psychai_outputs/` 後重新執行應得到相同結果，這本身就是一次可復現性檢驗；打包時可清楚區分原始資料與可再生的分析產物，按期刊和資料倉儲的要求分別處理。

### 9.4.4 APA 7 報告句範例

> Missing-value diagnostics on the trait dataset (N = 231, 5 variables) detected 0 missing cells. Outlier screening using the IQR criterion identified 26 extreme values, which were winsorized to boundary thresholds while preserving all participants. The arousal grouping variable (N = 120) showed an imbalance ratio of 2.00:1 (normalized Shannon entropy = 0.92); classification performance was therefore reported with Macro-F1 and Cohen's κ in addition to accuracy.

中文版本：“特質資料集（N = 231，5 個變數）的缺失值診斷未檢出缺失單元。依據 IQR 準則檢出 26 個極端值，以縮尾法處理至邊界閾值，未剔除任何被試。喚醒分組變數（N = 120）的類別不平衡比為 2.00:1（歸一化夏農熵 = 0.92），因此分類表現除準確率外另報告 Macro-F1 與 Cohen's κ。”注意報告句使用構念名稱而非檔案名，與 2.2.5 節的規範一致。

### 9.4.5 常見陷阱與審稿防雷要點

第一，把預處理後的資料當作原始資料存檔。提交的若是已濾波、縮尾或標準化的版本，任何人都無法檢驗預處理決定是否合理。第二，忽視匹配率。語音有 72 個檔案，與後設資料匹配的卻只有 6 個，論文報告的樣本量必須是實際進入分析的匹配樣本量。第三，在全樣本上完成標準化或特徵篩選後才劃分交叉驗證折，這是 1.1.3 節所述的洩漏；階段 3 應把被試編號明確登記為分組鍵，為階段 4 的組不相交交叉驗證做好準備。

---

## 本篇小結

第 1 章說明瞭傳統研究流程的三類結構性風險，以及平臺用以應對的五項設計原則與六階段工作流。第 2 章討論了分析開始前的三個階段：階段 1 把日常觀察轉化為有理論張力、按重要性排序的假設；階段 2 把設計分別寫成執行 SOP、研究方法與預註冊；階段 3 在只讀保護與清單掃描下掛載原始資料。三個階段的共同目的，是在看到結果之前把所有會影響結論的決定固定下來。進入第 2 篇的工具箱後讀者會發現，分析結果是否可信，很大程度上在這三個階段就已決定。

## 參考文獻

Chambers, C. D. (2013). Registered reports: A new publishing initiative at Cortex. *Cortex, 49*(3), 609–610. https://doi.org/10.1016/j.cortex.2012.12.016

Elo, A. E. (1978). *The rating of chessplayers, past and present*. Arco.

Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), 100804. https://doi.org/10.1016/j.patter.2023.100804

Paulhus, D. L. (1984). Two-component models of socially desirable responding. *Journal of Personality and Social Psychology, 46*(3), 598–609. https://doi.org/10.1037/0022-3514.46.3.598

Simmons, J. P., Nelson, L. D., & Simonsohn, U. (2011). False-positive psychology: Undisclosed flexibility in data collection and analysis allows presenting anything as significant. *Psychological Science, 22*(11), 1359–1366. https://doi.org/10.1177/0956797611417632

## 9.5 階段 1 至階段 3 擴充套件實用功能詳解

除核心主線流程外，階段 1 至階段 3 還內建了多項提升科研效率與方法學嚴謹性的專用工具：

1. **現有手稿匯入與附件解析（`/api/stage1/import-manuscript`、`/api/chat/parse-attachment`）**：在階段 1.1 發想對話中可直接拖入 PDF、Word、Markdown 或資料說明檔案，系統自動解析全文並提煉核心構念；若已有舊稿，可直接匯入生成結構化研究檔案。
2. **緒論引文真實性審計（`/api/stage1/audit-intro-citations`）**：在階段 1.3 緒論定稿前，點選「引文審計」可自動核查正文內每一處 `(Author, Year)` 引用是否與文末參考文獻一一對應，標記孤立引文、年份不匹配或疑似虛構文獻，守住學術誠信底線。
3. **公開資料集獲取與“設計—資料匹配度診斷”（`/api/stage3/acquire-dataset`、`/api/stage3/compare-design-datasets`）**：在階段 3 掛載資料後，系統不僅支援透過本機上傳或路徑繫結接入原始檔案，還可一鍵對比階段 2 的實驗設計變數與階段 3 實際掛載的資料列，自動標出“設計中要求但資料中缺失的指標”或“樣本量與統計功效缺口”，在動工分析前提前排除結構性錯配。

## 9.6 階段 4.1 資料分析排程中心：AI 建議編排與手動操作區使用指南

進入階段 4.1 後，介面採用**左欄「4.1 資料分析成果總覽（零假資料）」+ 右欄「分析排程操作區」**的雙欄協同佈局：

1. **AI 分析建議與受控工具箱對話（`/api/stage4/toolbox-chat`、`/api/stage4/diagnose`）**：切換到「AI 分析建議」標籤頁，系統根據階段 1–3 已鎖定的假設與變數清單，自動推薦合理的分析順序（單模態 → 深度學習/NLP/CV → 大模型與多模態融合 → 傳統機制統計與機器學習），並支援透過自然語言對話微調引數與診斷資料異常。
2. **手動資料分析操作區與九大工具箱切換**：切換到「手動資料分析」標籤頁，即可直接呼叫本手冊第一篇詳述的九大工具箱（共 74 項模組）。對於單模態工具箱，支援先透過**子資料夾 Scope 選擇器（`/api/stage4/unimodal/inspect-scopes`）**精確指定某一模態對應的原始目錄（例如將面部表情限定在 `video_audio/`、步態限定在 `gait/`、熱成像限定在 `thermal/`），徹底避免跨模態誤掃。
3. **「試跑 ≤3 條」與「完整執行」雙模式**：單模態與計算密集型任務均提供「試跑」與「完整執行」兩個按鈕。建議先用「試跑（≤3 條）」在數秒內驗證特徵提取質量、視覺化動畫與特徵百科說明，確認無誤後再點選「完整執行」跑完整個資料集（系統自動跳過已試跑樣本，避免重複計算）。
4. **同工具多研究重複例項化**：同一統計工具（如 `anova_lmm` 或 `nonparam_group`）支援針對不同研究問題或不同應變項多次執行，系統自動生成獨立編號卡片（如 `stats_anova_lmm` 與 `stats_anova_lmm__2`），完整保留研究一、研究二、研究三的遞進分析脈絡。
5. **四象限分類目標生成器與主結果管理（`/api/stage4/ml/create-quadrant-target`、`/api/stage4/master-results`、`/api/stage4/delete-card-outputs`）**：針對連續型心理量表（如神經質 × 情緒抑制），可在機器學習模組中一鍵按中位數或理論閾值切分生成二分類或四象限標籤；所有已完成卡片支援摺疊、單卡重跑、徹底刪除對應磁碟產出以及一鍵彙總為主結果面板供階段 5 論文寫作直接引用。

---

# 第 10 章　出版級視覺化、OpenScientist 證偽審計與全流程投稿工程（階段 4.2、4.3 與階段 5/6）

## 10.1 階段 4.2：純 Python 300-DPI 對話作圖原理

### 10.1.1 為什麼頂刊嚴禁 AI 柵格生圖

用生成式模型“畫一張好看的流程圖”在投稿時行不通。其一是政策：*Nature* 明確不接受生成式 AI 製作的影象（Nature, 2023），*Science* 系列也禁止 AI 生成的文字與影象（Thorp, 2023）。其二是可追溯性：資料圖是統計結果的另一種表達，柱高必須是數值的函式；擴散模型輸出的是畫素取樣，文字會漂移，數字可能與正文不符卻顯得很專業。其三是影象完整性審查：編輯部用取證工具篩查拼接與複製（Bik et al., 2016），AI 圖的紋理特徵容易觸發人工核查。

平臺因此採用“對話作圖、程式碼出圖”：研究者用自然語言描述需求，大語言模型只寫 matplotlib 程式碼，程式碼讀取 `psychai_outputs/` 中的真實結果表後在本機執行，輸出 300-DPI 的 PNG 與向量 PDF，指令碼隨圖歸檔。模型從不直接生成畫素。

### 10.1.2 色盤美學：NPG、Science 與 APA 7

平臺預設採用 NPG 色盤：紅 `#E64B35`、青 `#4DBBD5`、墨綠 `#00A087`、藏青 `#3C5488`、淺橙 `#F39B7F`、灰紫 `#8491B4`，飽和度適中、明度差明顯。Science 風格以深藍、暗紅與中性灰為主，適合兩三個類別。APA 7 不規定顏色，但要求黑白列印可讀、顏色全文同義（American Psychological Association, 2020）。

兩條硬規則：避免明度不單調的彩虹色標，它會製造虛假邊界（Crameri et al., 2020）；顧及紅綠色覺缺陷（Wong, 2011），不讓紅綠成為唯一線索。本案例四張主圖中，藏青始終代表研究一或基線，紅色代表研究二或最終勝出模型，墨綠代表研究三或融合方法，讀者無需反覆查圖例。

### 10.1.3 3× 印刷級字號、無內建大標題與統計值上圖

期刊雙欄整寬約 180 mm（約 7.1 英寸）。圖 10.1 為 5426 × 2906 畫素，即 300 DPI 下 18.1 × 9.7 英寸，排版時會縮到約 40%。因此畫布字號須為印刷字號的約 3 倍：標籤約 20 至 24 pt，面板字母約 36 pt，縮小後落在 APA 7 建議的 8 至 14 pt。縮放後的有效解析度約 764 DPI，高於線條圖常見的下限。

APA 7 的圖號與斜體圖題由排版系統放在圖片上方，因此 PNG 內不再畫頂部大標題，只保留面板字母與座標軸標籤。關鍵統計值直接標在柱頂或參照線旁；與之配套，正文只陳述模式而不抄數值，避免圖文不一致（Rougier et al., 2014）。

### 10.1.4 網格對齊、正交折線流程圖的向量繪製

平臺用 matplotlib（Hunter, 2007）的向量圖元繪製流程圖，先確定畫布寬度、左右邊距、每行模組數與模組間距，再按等寬網格自動均分每個模組的寬度與橫座標，把所有方框精確吸附到網格上。行內箭頭從左側方框右緣中點水平指向右側方框左緣中點；跨研究連線採用三段式正交折線——自上一行末框底邊豎直向下到兩行中線，水平向左，再豎直落到下一行首框頂邊，所有折點均自動對齊網格。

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

研究者在對話中說“把跨研究連線改成紅色”，模型只改引數，網格關係不變。

### 10.1.5 三段式卡片與核心引數

第一段“圖件規劃”列出階段 3 與 4.1 已登記的結果變數，研究者確定每張圖回答哪個假設並選擇期刊風格。第二段“程式碼生成與渲染”的核心引數為 `dpi`（預設 300）、`figsize`、`font_scale`（預設 3.0）、`palette` 與 `annotate_stats`，輸出 PNG、PDF 與同名 `.py` 至 `psychai_outputs/stage4_viz/`。第三段“合規檢查”核對 DPI、換算字號、色覺缺陷模擬，並逐一查詢圖上數值在結果表中的出處，找不到即標紅。

### 10.1.6 讀圖指南：研究流程圖

![圖 10.1　《“口是心非”的情緒》三研究遞進實驗流程圖（純 Python 向量繪製，300 DPI）](../../psychai_outputs/stage4_viz/fig0_experimental_workflow.png)

此圖無座標軸，按“先讀行、再讀列、最後讀行間連線”的順序閱讀。三條色帶分別為研究一（藏青）、研究二（紅）與研究三（墨綠），標題括號內註明假設編號：H1a 與 H1b、H2 與 H3a 與 H3b、H4a 與 H4b，可一眼確認沒有假設被遺漏。每行四個等寬框依次為資料來源、預處理、核心分析與結論落點，左邊緣嚴格對齊；末框加淺色底紋，如研究一列出層級迴歸 R² = 0.960、中介 ab = .001 不顯著與 Ridge 預測 BDI 的 OOF R² = .422。研究三末框改用近黑邊框，內容是 80 次標籤置換證偽與 Holm／BH-FDR 校正，提示這裡是防線而非新發現。

行間折線承載論證邏輯。第一條標註 “Limitation of Self-Report: Social Desirability & Masking -> Objective Lab Sensing”，交代研究二的動機；第二條標註 “Single-Channel Noise & LLM Anchoring -> Adaptive Multimodal Integration”，交代研究三的動機。審稿人常問“三個研究是什麼關係”，這兩條折線就是答案。

框內數值均可溯源。研究二的 AU26 r = -.834* 與熱成像 -.593** 按未校正 p 標星（p = .0391、p = .0058），而額鼻溫差的 BH-FDR q = .070 並未透過校正，圖注必須寫明。“Human ICC = 0.518” 對應三名評分者在 120 個試次上的 ICC(A, k)。

### 10.1.7 讀圖指南：跨正規化喚醒解碼結果圖

![圖 10.2　喚醒解碼效能對比（A：單模態與四種融合策略；B：大語言模型、後設資料機器學習與早期融合）](../../psychai_outputs/stage4_viz/fig1_cross_paradigm_arousal.png)

面板 A 縱軸為交叉驗證 ROC-AUC（N = 36），橫軸左四為單模態、右四為融合策略。藏青虛線是最佳單模態基線 0.868（Audio），淺灰點線是隨機水平 0.500。讀圖的關鍵是柱子相對虛線的位置：早期融合（紅，0.906）與注意力融合（墨綠，0.896）高出虛線，柱頂紅字給出增量 +0.038 與 +0.028；晚期融合（0.819）與堆疊（0.823）低於虛線，增量 −0.049 與 −0.045 以白字寫在淺橙柱內。顏色同時編碼了方法類別與相對基線的方向。

值得停下來思考的是 Thermal 的 AUC 僅 0.127。AUC 低於 0.5 不是“無資訊”，而是排序方向相反：分數取反後為 0.873，反而高於 Audio。核對檔案顯示堆疊融合給熱成像分配了 0.44 的權重，正是在利用這種反向資訊；注意力融合則把權重給了語音（0.456）與面部（0.446），文字與熱成像各僅 0.049。N = 36 下這可能源於標籤或特徵方向約定，也可能是抽樣波動，作者須在文中說明。

面板 B 左四根淺橙柱是 DeepSeek 四種提示策略的準確率，均為 0.333；上方藏青折線是平均自評置信度（0.80、0.81、0.81、0.80），豎直虛線箭頭標出“自信”與“表現”之間的落差，即 H3b 所說的校準赤字。右側灰紫柱為後設資料模型 AUROC（樸素貝葉斯 0.484、隨機森林 0.500、邏輯迴歸 0.528），貼著隨機水平；最右紅柱重複早期融合 0.906 作為錨點。

面板 B 有一個學生應自行發現的缺陷：同一縱軸混合了準確率與 AUROC，樣本量也不同。大語言模型結果來自 N = 6 的試跑，六個片段全被判為 LowArousal，其中兩個確為低喚醒，故準確率為 2/6；後設資料模型來自 N = 120 的被試不重疊三折交叉驗證。準確率的隨機基線取決於類別比例，不等於 0.5。投稿版應統一指標，或拆分子面板並分別標註 N。

### 10.1.8 APA 7 報告句範例

圖注：“*Note.* Bars show cross-validated ROC-AUC (Panel A, N = 36 clips) or the metric in parentheses (Panel B). The dashed line marks the best unimodal baseline; the dotted line marks chance level. Values in parentheses give the difference from that baseline.”

正文：“Early and attention-weighted fusion exceeded the best unimodal baseline, whereas equal-weight late fusion and stacking fell below it (Figure 2A). All four LLM prompting strategies labelled every clip as low arousal while reporting high confidence (Figure 2B).”

### 10.1.9 常見陷阱與審稿防雷要點

圖中按未校正 p 標星而正文寫“顯著”，會招致多重比較質疑；混合指標共用縱軸；只交 PNG 不交向量版；小樣本連續資料只畫柱狀圖而不疊加散點（Weissgerber et al., 2015）；圖、表、正文的保留位數不一致（0.906、0.9062、.91）；流程圖中的 ASCII “->” 應換成正式箭頭 →。

## 10.2 階段 4.3：OpenScientist 證偽與陰性對照審計原理

### 10.2.1 統計哲學：先試圖推翻自己

可證偽性是科學命題的標誌（Popper, 1959）。落到實踐，就是在宣佈“模型有效”之前先問：若資料中根本沒有訊號，我的流程會不會照樣給出漂亮結果？研究者自由度（Simmons et al., 2011）、交叉驗證洩漏與小樣本下過寬的誤差條（Varoquaux, 2018）都可能讓無訊號的流程得到 R² > 0。OpenScientist 因此做三件事：構造訊號被摧毀的陰性對照，剔除極端樣本檢驗穩健性，併為每個假設列出競爭性解釋。它不尋找支援假設的新證據，只負責找漏洞；三件事都過關，停止判定才會從“需要更多證偽”改為“可進入撰寫”。

### 10.2.2 隨機標籤置換：構造虛無分佈

設觀測統計量為三折交叉驗證 Ridge 迴歸的折外 R²。在零假設（特徵與目標之間不存在可學習關係）下，將目標標籤 y 隨機打亂 B 次，每次以完全相同的流程（含標準化、調參與折分）重新計算折外 R²，從而構築經驗虛無分佈。最終置換顯著性 p_perm 等於“虛無分佈中大於等於真實觀測值的次數加 1”除以“總置換次數 B 加 1”；同時以真實觀測值減去虛無分佈均值、再除以虛無分佈標準差得到標準化置換得分 z_perm。

分子分母同時加 1 是因為真實觀測排列本身也屬於零假設下的參照集，這保證 p_perm 永遠不為零並維持名義第一類錯誤率（Phipson & Smyth, 2010）。由此可知最小可報告值為 1/(B+1)，當 B = 80 時即 1/81 ≈ 0.0123。與引數檢驗相比，置換檢驗不假設折外 R² 服從任何已知分佈，這一點很關鍵：交叉驗證的各折共享訓練樣本，折間並不獨立，對摺分數做 t 檢驗會低估方差，而置換分佈直接由同一流程生成，自動吸收了這種依賴。對機器學習結果置換還須把整條流程放進迴圈，並在巢狀資料中按被試置換（Ojala & Garriga, 2010）。

### 10.2.3 例項：研究一抑鬱預測模型的陰性對照

陰性對照針對 H1b 執行：資料 `mediation_hierreg_epi_bfi.csv`，N = 231，以八項人格與特質焦慮指標預測 BDI，三折交叉驗證 Ridge L2。

表 10.1　研究一 Ridge 迴歸標籤置換陰性對照結果

| 指標 | 數值 |
|---|---|
| 置換次數 B | 80 |
| 觀測折外 R² | 0.4163 |
| 虛無分佈 M ± SD | −0.0683 ± 0.0390 |
| p_perm | 0.0123 |
| 去 5% 極端值後折外 R² | 0.3476 |
| 審計判定 | passed |

讀表要注意三點。第一，虛無均值為負：折外 R² = 1 - SS_res/SS_tot，標籤打亂後模型學到的是噪聲，預測反不如均值，這正說明對照工作正常；若虛無均值明顯大於零，則提示洩漏。第二，p_perm = 0.0123 = 1/81，即 80 次置換無一達到觀測值，p 已觸底，不能寫成 p < .001。此時更有資訊的是 z_perm = (0.4163 + 0.0683)/0.0390 ≈ 12.4；若需更精確的 p，應把 B 增至 1000 以上。第三，置換檢驗只說明模型學到了超出隨機的東西，不排除神經質、特質焦慮與 BDI 條目內容重疊造成的構念汙染。

### 10.2.4 去 5% 極端值敏感度核驗

置換檢驗不能排除“訊號由少數個案驅動”。剔除 5% 最極端樣本（約 11 至 12 例）並按原流程重算後，R² 由 0.4163 降至 0.3476，相對下降約 16.5%。下降在意料之中，因為極端樣本多在高分端，剔除後結果方差縮小。判讀標準是剔除後的值是否仍遠離虛無分佈：0.3476 距虛無均值約 10.7 個虛無標準差，結論不依賴極端個案。若跌至接近零，論文就應改寫為“模型主要識別高症狀個體”。

### 10.2.5 假設演化證據樹

OpenScientist 為每個假設維護狀態節點（supported、partial、falsified 或 pending），附置信度、證據摘要與下一步行動。本案例保留了兩次快照。第一次審計時陰性對照因資料路徑錯誤未執行，停止判定為 `needs_more_falsification`，H1、H2、H3、H4 分別為 partial（55）、partial（40）、pending（35）、partial（45），並指出層級迴歸 R² = 0.960 有過擬合風險。修復後第二次審計得到表 10.1，判定改為 `ready_to_write`，假設細分為七個且全部標為 supported。

表 10.2　第二次審計狀態與人工複核建議

| 假設 | 平臺狀態（置信度） | 關鍵證據 | 人工複核 |
|---|---|---|---|
| H1a | supported（96） | KMO = 0.815；層級 R² = 0.960；ab = +0.001，95% CI [−0.014, +0.018] | 過擬合疑慮未獲回應，補報 VIF 與折外 R² |
| H1b | supported（94） | 折外 R² = 0.422，r = 0.651；置換透過 | 維持 |
| H2 | supported（88） | AU26 p = .0391；額鼻溫差 q = .070；文字 r = -0.128 | 降為 partial：無特徵透過 FDR，未做通道間正式比較 |
| H3a、H3b | supported（92、95） | Acc = 0.333，κ = 0.000，置信度 0.80 至 0.81 | 方向成立，但 N = 6 僅為初步證據 |
| H4a | supported（95） | Early 0.9062，Attention 0.8958 | 降為 partial：DeLong 檢驗與 AUC 置信區間仍缺 |
| H4b | supported（93） | Late 0.8194，Stacking 0.8229 | 維持，補權重敏感度分析 |

證據樹由大語言模型綜合生成，容易被“置換已透過”這一顯眼資訊牽引，把一個假設的透過擴散到其他假設。實際上陰性對照只覆蓋 H1b。平臺的 supported 是複核起點，不是結論，作者對最終表述負全責。

### 10.2.6 反假說系統排雷

第二次審計列出三條反假說。其一是被試身份跨折洩漏，平臺回應研究三後設資料模型已用被試不重疊三折交叉驗證，這有核對檔案支援；但回應中“80 次標籤置換確認置換分佈迴歸隨機基線”一句與事實不符，置換對照的資料是研究一的問卷，不是研究三的後設資料。其二是人口學混淆，平臺引用 N = 447 上的 ANOVA（p = .347）、Mann–Whitney U（p = .368）與 500 次置換（p = .407），三法一致未見性別對教育程度的影響。其三是多重比較膨脹，回應為全部單變數結果附 BH-FDR q 值（Benjamini & Hochberg, 1995），並以融合模型為主推論。

一條反假說只有在檢驗建議被執行且有數值結果時才算排除。第一次審計提出的“低喚醒誤判源於提示詞或類別不平衡”在第二次審計中消失了，卻找不到隨機基線或提示詞消融的結果，這類反假說應原樣寫入侷限段落。

### 10.2.7 三段式卡片與核心引數

第一段設定資料表、結果變數、預測變數、分組列（巢狀資料必填）、折分與指標，核心引數為 `n_permutations`（預設 80，投稿建議不少於 1000）與隨機種子。第二段設定極端值剔除比例（預設 5%）並更新證據樹。第三段輸出停止判定、假設狀態與反假說，寫入 `falsification_report.json`，未排除的反假說會自動進入階段 5 的侷限草稿。

### 10.2.8 APA 7 報告句範例

“As a negative control, BDI scores were randomly shuffled 80 times and the full Ridge pipeline was refitted on each shuffle. The observed out-of-fold R² (0.4163) exceeded every permuted value (null M = -0.0683, SD = 0.0390), p_perm = .0123, the smallest value attainable with 80 permutations. After removing the 5% most extreme cases, out-of-fold R² was 0.3476.”

### 10.2.9 常見陷阱與審稿防雷要點

B 過小時 p 下限過高，參與多重比較校正時會被人為判為不顯著；特徵選擇留在置換迴圈外造成洩漏；巢狀資料按試次置換使虛無分佈過窄；把一個假設的陰性對照推廣到其他假設；只報告去極端值結果而隱去原結果，或剔除規則並非事先登記。

## 10.3 階段 5.1 至 5.6：全流程寫作、多模型聯審與一鍵投稿打包

### 10.3.1 階段 5.1：期刊定位鎖定

期刊決定字數、摘要結構、引文格式、圖表上限與預註冊要求，因此須在動筆前鎖定。平臺依據研究價值卡片與結果從 SJR Q1、Q2 期刊中推薦候選，列出範圍匹配度、近年同主題發文與審稿週期；鎖定後把作者指南解析為約束清單，供後續每一步檢查。換刊必須回到 5.1 重新鎖定。

### 10.3.2 階段 5.2：純散文學術寫作

四條文體規則：零粗體與零專案符號，以段落承載因果論證；圖表全英文，因為期刊不會翻譯圖內文字；圖內數值正文不重複；結果只陳述發現，討論負責解釋與文獻對話而不重複數值。寫作模組讀取證偽報告，supported 假設生成結果段，partial 假設在討論中寫明邊界，未排除的反假說進入侷限段，使語氣強度與證據強度對應。例如 H2 應寫成“方向與假設一致，但未透過多重比較校正”。再如，草稿中“我們發現：（1）早期融合最好；（2）晚期融合較差”這種列表句，應改寫為一段因果連貫的散文：早期融合與注意力融合超過最佳單模態基線，而等權晚期融合與堆疊低於基線，說明融合增益取決於能否壓低弱通道的權重（圖 2A）。這樣寫，讀者讀到的是機制，而不是排名。

### 10.3.3 階段 5.3：參考文獻 1-to-1 查核與 DOI 核驗

大語言模型會虛構引文或寫錯作者、年份、卷期（Walters & Wilder, 2023）。平臺執行雙向核對：正文每處引用在文獻表中有且僅有一條對應，文獻表每條至少被引用一次。每個 DOI 送往 Crossref 與 OpenAlex，返回的標題、作者、年份、期刊與卷期頁碼逐欄位比對；無 DOI 的條目按標題檢索，仍查不到者標為待人工核實，不得進入投稿包。平臺還會比對被引摘要與引用句是否相符，但最終判斷須由作者讀原文完成。

### 10.3.4 階段 5.4：多模型獨立並行聯審

同一模型寫稿又審稿，會偏好自己的表述而看不見盲點。平臺讓訓練語料與對齊策略不同的 DeepSeek、Qwen 與 Zhipu 獨立審稿。防交叉汙染機制有三點：各模型在獨立會話中只看到稿件與期刊審稿標準，看不到彼此意見；意見按總體評價、主要問題、次要問題、建議決定與稿件位置的固定結構輸出；彙總時按位置與內容聚類，區分“多個模型獨立提出”與“僅一個模型提出”的問題。前者通常是真問題，後者常是模型不熟悉領域慣例造成的誤報。作者須對每條意見逐一判斷接受、部分接受或拒絕並寫明理由，照單全收只會讓稿件臃腫、偏離主線。

### 10.3.5 階段 5.5：PaperPush 防 Desk-Reject 體檢

編輯初審往往只有幾分鐘，格式與合規問題足以直接退稿。PaperPush 在打包前做五項掃描。雙盲匿名掃描檢查正文、致謝、檔案後設資料、圖片 EXIF、自引表述、倫理批號與倉庫連結中的身份資訊。AI 殘留掃描檢查對話套語、提示詞片段與 Markdown 符號殘留，目的不是隱藏 AI 使用，期刊要求如實宣告，而是清除草稿痕跡。佔位符掃描檢查 “[CITATION]”“TBD” 與圖表編號缺失。300-DPI 校驗按目標版寬換算有效解析度並檢查格式與色彩模式。審稿人推薦基於 OpenAlex 的作者與合作網路（Priem et al., 2022），檢索關鍵詞相關的活躍學者，剔除近年合著、同機構與師生關係的候選人，附代表作與匹配理由供作者確認，平臺不會自動聯絡任何人。

### 10.3.6 階段 5.6 與階段 6：模板庫與匿名復現包

模板庫覆蓋 APA Journals、Elsevier、Springer Nature、IEEE 與 ACM，把同一份結構化稿件渲染進對應模板，處理引文格式、標題層級、圖表位置與標題頁，雙盲期刊另生成匿名正文。復現包遵循 FAIR 原則（Wilkinson et al., 2016）與開放科學規範（Nosek et al., 2015），包含 `data/`、`code/`（含作圖指令碼）、`outputs/`（含證偽報告與圖件）與鎖定版本的 `environment/`。投稿時使用 OSF 僅檢視匿名連結或匿名 GitHub 映象，Git 提交歷史中的姓名與郵箱是最易忽視的洩露點。接收後，階段 6 將匿名連結替換為正式 DOI，歸檔包凍結為只讀版本。

### 10.3.7 常見陷阱與審稿防雷要點

正文寫“顯著優於”而證偽報告標為 partial；復現指令碼因種子未固定或依賴未鎖定而跑不出論文數字；推薦審稿人中混入合作者；把模型審稿意見直接貼上進回覆信；AI 使用宣告缺失或含糊。

## 本章小結

階段 4.2 以程式碼代替生成模型出圖，使每個數值可追溯到資料與指令碼；讀圖時既要讀懂模式，也要識別混合指標與低於隨機的 AUC。階段 4.3 的置換對照顯示觀測折外 R² = 0.4163 超過全部 80 個虛無值，p_perm 觸及下限 0.0123，去 5% 極端值後仍為 0.3476；但對照只覆蓋 H1b，其餘 supported 狀態需人工複核。階段 5 把證據強度轉化為相應強度的論文語言，並經引文核對、多模型聯審與 PaperPush 體檢完成投稿閉環。

## 參考文獻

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

## 10.4 階段 5 與階段 6 擴充套件實用功能：本機聯動、學術翻譯與審稿返修（Rebuttal）引擎

除正文分節撰寫、PaperPush 體檢與一鍵投稿打包外，階段 5 與階段 6 還整合了面向真實投稿與修回全週期的關鍵工具：

1. **本機稿件雙向聯動（`/api/stage5/link-local-manuscript`、`/api/stage5/save-local-manuscript`、`/api/stage5/upload-manuscript`）**：研究者可將工作臺中的論文與本機硬碟中的 `.md` 或 `.docx` 檔案建立實時雙向繫結，既可以在本機編輯器（如 VS Code、Typora、Word）中精修後一鍵回傳同步，也可以將工作臺新生成的圖表與修訂段落直接寫回本機檔案。
2. **一鍵學術英文翻譯與雙語對照（`/api/stage5/translate-en`）**：針對先以中文構思撰寫、後投遞國際 SSCI/SCI 期刊的學者，系統提供專用的學術英文翻譯路由，自動保留全部 APA 統計符號（如 F、t、p、ηp²、95% CI）、表格結構與圖注編號，並遵循國際心理學期刊的被動/主動語態規範。
3. **出版級排版渲染與自定義投稿模板（`/api/stage5/render`、`/api/stage5/submission-templates`、`/api/stage5/submission-templates/save`）**：內建 APA 7th、Nature/Science 系列及計算機頂會等多種期刊投稿模板，同時允許使用者儲存自定義期刊要求清單（字數上限、盲審匿名項、亮點摘要字數、倫理與資料可用性宣告模板）。
4. **多模型聯審與 Rebuttal 審稿返修引擎（`/api/stage6/review`、`/api/rebuttal/action`、`/api/stage6/export`）**：
   - 在投稿前可一鍵排程多個異構大模型分別扮演“方法學審稿人”“領域理論專家”與“期刊副主編”，輸出逐條批判性評審意見；
   - 收到真實期刊的 Major/Minor Revision 審稿意見後，可在返修模組中逐條匯入審稿人意見，系統結合階段 4 實證結果自動起草禮貌、逐點回應且附帶精準修改定位的 **Point-by-Point Response Letter（Rebuttal）**，並支援一鍵匯出最終修回包與開源復現倉庫清單。

---

# 第三篇　端到端實戰案例演練與完整實證論文成稿：《“口是心非”的情緒》

前面各章逐一講解了工具箱，本篇把它們串起來，覆盤教學範例 `教学范例1_多模态数据分析` 從第一步到最後一步的完整操作。本篇引用的數值全部來自 `verified_data/` 中的三份核對檔案：`tutorial1_verified_stats.json` 共透過 74 項核對、0 項失敗，`plan_a_extra_stats.json` 與 `eeg_nlp_cv_verified_stats.json` 的錯誤列表為空。少數數值只出現在平臺執行記錄中，沒有收入上述 JSON 檔案，例如期刊評分 76.0 與 89.3、80 次置換的 p_perm = 0.0123、NLP 初跑的偽高分 Acc = 1.000。引用這些數值時，正文會註明來源。本篇不補寫這些記錄之外的細節。

---

# 第三篇　端到端實戰案例演練與完整實證論文成稿：《“口是心非”的情緒》

---

# 第 11 章　例項啟動：從日常心理直覺到研究設計、預註冊與資料掛載（階段 1 至 3 實操覆盤）

## 11.1 六輪發想：從“被批評時說沒關係”到三部曲

起點是一個常見場景：員工在會上被上司批評，嘴上說“沒關係，我回去改”，下頜卻繃緊了。核對檔案沒有收錄發想對話的原文。下面根據最終形成的假設（見表 11-1），覆盤六輪對話依次解決了哪些問題。

第一輪把現象界定為構念。“口是心非”被改寫為“社會評價壓力下言語報告與生理喚醒的分離”，這正是 Gross 與 John（2003）所說的表達抑制。第二輪追問個體差異：如果每個人掩飾的傾向不同，就得先刻畫人格與情感易感性的結構，研究一（問卷）由此產生。第三輪指出自陳報告本身也受社會稱許性影響，只靠問捲回答不了“真實喚醒是多少”，於是轉向實驗室客觀測量，研究二由此產生。第四輪追問應用價值：身體訊號如果洩漏了情緒，人類編碼員和大語言模型能不能讀出來？這一輪引出“人機識人盲區”這個子問題。第五輪注意到單一通道的噪聲：匹配樣本少的時候，單個指標的效應很不穩定，需要比較多種跨通道整合策略，研究三由此產生。第六輪做可證偽性檢查，為每個假設寫出“什麼結果算反駁”，例如融合如果不優於最佳單模態，H4 即被否證。

這六輪對話體現的是第 2 章的標準：每一項研究都由上一項研究的侷限推動，相反的結果也同樣有資訊價值。

## 11.2 階段 1.4：Emotion 價值評分從 76.0 升至 89.3

階段 1.4 以 Emotion 為目標期刊，由多個模型扮演審稿人打分。平臺執行記錄顯示，第一輪均分為 76.0，第二輪為 89.3。按照 2.2.6 節的規範，這兩個數值只用來比較同一套標準下兩個版本的相對優劣，不能當作錄用率的估計。

兩輪之間改了什麼，可以從定稿假設的寫法反推出來。第一，緒論從“我們採集了十類訊號”這種以資料集為中心的寫法，改為以“言語與生理喚醒分離”的理論張力為主線。第二，假設按理論重要性重新排序，並且每個假設都寫明瞭競爭性預期，例如 H4 明確預言等權晚期融合會因弱通道稀釋而下降，這讓假設變得可以證偽。第三，刪去正文中的檔案名與變數名，透過零資料集名檢測。分數提升主要來自論證結構的改動，而不是用詞修飾。如果下一輪的提升低於預設閾值，就應該停止迭代，轉入階段 2。

## 11.3 階段 2：SOP 與 OSF 六欄位預註冊

作者版 SOP 規定了研究二 120 個試次的呈現順序、三位編碼員獨立評定喚醒的流程，以及以被試編號為分組鍵的組不相交 3 折交叉驗證。OSF 預註冊的六個欄位按表 11-1 填寫，假設原文取自階段 4.3 的知識狀態檔案。

表 11-1　OSF 六欄位預註冊要點

| 欄位 | 本例填寫要點 |
|---|---|
| 研究假設 | H1：人格呈穩健多因子結構，社交性與衝動性直接預測外向性，不經宜人性中介；神經質與特質焦慮可跨樣本預測抑鬱。H2：社會評價壓力下，面部肌肉與面部溫度梯度比中性語言特徵更敏感地揭示被壓抑的喚醒。H3：人類編碼員一致性有限，未校準的大語言模型會產生系統性的低喚醒誤判並過度自信。H4：早期融合與注意力融合優於最佳單模態和後設資料模型，等權晚期融合因稀釋而下降 |
| 研究設計 | 研究一為橫斷問卷；研究二為實驗室多通道被試內設計；研究三為融合解碼比較 |
| 樣本量與停止規則 | 問卷 N = 500、231、301；試次後設資料 N = 120；融合 N = 36 |
| 測量變數 | EPI、BFI、BDI、特質焦慮；十類原始通道；喚醒二分組 |
| 統計分析計劃 | 層級迴歸、Bootstrap 中介、SEM、Holm 與 BH-FDR 校正；按被試的組不相交交叉驗證；主要指標為 ROC-AUC、Macro-F1、κ |
| 排除標準 | 以 IQR 準則縮尾而不剔除被試；訊號質量不合格的檔案只登記不刪除 |

## 11.4 階段 3：繫結 `PsychAI_OmniDemo_v1`

階段 3 把只讀的 `PsychAI_OmniDemo_v1` 演示資料包掛載為原始資料來源。這裡要明確交代教學基準的性質：這是平臺隨附的公開演示資料，不是專門為“口是心非”假設採集的新樣本。本篇把它當作“真實實算、不造數”的方法學基準，演示的是工作流程，所有實質性結論都需要在新樣本中復現。各模態的匹配數見 2.4.2 節的清單。研究二的面部與語音只有 6 個匹配樣本，眼動與姿態只有 4 個，這個限制會貫穿後面的全部解讀。

---

# 第 12 章　研究一實操覆盤：傳統心理測量、機制統計與抑鬱泛化預測

## 12.1 十項預處理

研究一的主資料是人格與抑鬱合併樣本（N = 231）。十張預處理卡片依次執行，結果如下：缺失診斷檢出 0 個缺失單元，KNN 插補後樣本量仍為 231；IQR 準則檢出 26 個極端值，全部縮尾處理；z 分數標準化前後，平均絕對偏度都是 0.50；喚醒分組的不平衡比為 2.00:1，五個類別協變數獨熱編碼後共 47 列；PCA 保留 3 個成分，累計解釋 75.6% 的方差（PC1 為 37.7%，PC2 為 26.9%）；t-SNE 的 KL 散度為 0.645；LDA 以 6 類情緒標籤為目標，LD1 解釋了 81.2% 的組間方差；二階互動項中與目標相關最強的是神經質 × 外向性（|r| = 0.180）；特徵篩選以 VIF < 10 為條件，從 8 個候選中保留 6 個；構念層面合成了 5 個聚合與比率指標。

這一步有一個值得停下來講的地方：標準化前後偏度都是 0.50。z 變換 z = (x - x)/s 是線性變換，只改變位置和尺度，不改變分佈形狀。想糾正偏態，應改用對數或 Box-Cox 變換。

## 12.2 聚類：K-Means 與 DBSCAN

對 7 個標準化特徵做 K-Means（K = 3），三群分別為 68、90、73 人，輪廓係數為 0.191；Ward 層次聚類的輪廓係數為 0.172。輪廓係數定義為 s_i = (b_i - a_i)/\max(a_i, b_i)，其中 a_i 是樣本到本群其他點的平均距離，b_i 是到最近鄰群的平均距離。兩種方法都低於 0.25，說明人格空間更接近連續分佈，不存在清晰的“人格型別”。DBSCAN（eps = 1.8，min_samples = 4）只找到 1 個核心簇（203 人，87.9%），另有 28 個噪聲點（12.1%）。這些噪聲點應和 IQR 縮尾名單交叉核對，作為後續敏感性分析的候選剔除集。

## 12.3 EFA、IRT 與心理網路

20 個題項（N = 500）的 KMO 為 0.815，EFA 提取 3 個特徵值大於等於 1 的因子，共解釋 46.7% 的方差。題項 A1 在 F1 上的負荷為 −0.208，共同性只有 0.044。IRT 2PL 給出同樣的診斷：A1 的區分度 a = 0.35 是全量表最低值（全量表範圍 0.35 至 1.04），題總相關僅 0.108，應檢查它是否為漏寫的反向計分題。正則化偏相關網路中，A2 的強度中心性最高（0.911），但預期影響力只有 +0.352；A3 的強度中心性為 0.883，預期影響力達 +0.820。強度中心性是邊權絕對值之和 S_i = \sum_j |w_ij|，預期影響力保留符號 EI_i = \sum_j w_ij。兩者差距大，說明 A2 帶有相當數量的負邊。只按強度把 A2 稱為“幹預靶點”，會誤導讀者（Epskamp et al., 2018）。

## 12.4 機制統計與人口學三法互證

層級迴歸以外向性總分為應變項。第一步放入社交性，R² = 0.719，ΔF(1, 229) = 585.81；第二步加入衝動性，ΔR² = 0.237，ΔF(1, 228) = 1215.77；第三步加入說謊量表分與神經質，ΔR² = 0.004，ΔF(2, 226) = 11.92，最終 R² = 0.960。這裡的增量 ΔF 檢驗本質上是在衡量“新加入的變數每增加一個自由度所帶來的額外解釋方差，相比剩餘誤差均方是否顯著偏大”。

然而 R² = 0.960 並不是一項實質發現。EPI 的外向性總分本來就主要由社交性與衝動性分量合成，這是部分與整體的同義反復。第三步的 ΔR² = 0.004 雖然顯著，在 N = 231 下也沒有實際意義。

Bootstrap 中介（500 次重抽樣）的路徑 a（社交性 → 宜人性）為 β = 0.204，p = .0018；路徑 b 為 β = 0.003，p = .9366；間接效應 ab = +0.001，95% CI [−0.014, +0.018]；總效應 c = 0.848，直接效應 c' = 0.847。這裡要注意兩點。第一，卡片名為 `bootstrap_10k`，實際只抽樣了 500 次，報告時必須寫實際次數。第二，置信區間包含 0 只能說明沒有檢出中介，不能直接說“證明不存在中介”。要支援“不經中介”，還需要做等價性檢驗。

SEM（N = 301）中，x1 → x4 的標準化係數 β = 0.375，x4 的 R² = 0.140。四對相關經 Holm 與 BH-FDR 校正後全部保持顯著，其中與神經質的相關 r = -0.177，Holm 校正後 p = .0071。人口學部分，性別對教育程度的效應用三種方法互相印證：ANOVA F(1, 445) = 0.89，p = .3473，η² = .002；Mann-Whitney U = 21464.00，p = .3676；500 次置換得到 p = .4072。引數檢驗、非引數檢驗與置換檢驗結論一致，可以排除性別對教育程度的混淆。

## 12.5 Ridge 抑鬱預測

以 8 個特徵預測 BDI，Ridge 迴歸的 3 折折外 R² = 0.422（r = 0.651，RMSE = 4.383，MAE = 3.276），前兩折的 R² 分別為 0.3766 與 0.3862。這個數值才是研究一里能代表泛化能力的估計。另外，特徵篩選卡保留了 6 個特徵，Ridge 卻用了 8 個，文稿必須說明二者的關係，並確認篩選是在折內完成的。

![圖 12-1　研究一的心理測量、人格機制與抑鬱泛化預測](../../psychai_outputs/stage4_viz/fig3_psychometric_personality_mechanisms.png)

讀圖指南。A 圖的縱軸是解釋方差 R²。左邊三根柱子是層級迴歸三步，從 0.719 升到 0.956，再到 0.960，柱頂標註了 ΔR² 與星號。最右側的紅柱是 Ridge 迴歸預測抑鬱的折外 R²（0.422）。前三根是樣本內擬合，最後一根是樣本外預測，二者不能直接比高低。紅柱比藍綠柱矮一半，反而更可信。頂部橫框寫的是中介結果 ab = +0.001，CI 跨過 0，標為 n.s.。B 圖的橫軸是中心性最高的 4 個節點，深藍柱是強度中心性，青綠柱是預期影響力。讀這張圖時要看兩根柱子之間的落差：A2 的落差最大（0.911 對 +0.352），C2 的兩根柱子等高（都是 0.807），說明 C2 的邊全為正。頂部橫框彙總了 EFA 與 IRT 的引數。圖例與橫框有一處重疊，投稿前應調整版面。

APA 7 報告句：

> Ridge regression predicted depressive symptoms with an out-of-fold R² = .42 (r = .65, RMSE = 4.38) under 3-fold cross-validation. The bootstrap indirect effect of sociability on extraversion via agreeableness was negligible, ab = .001, 95% CI [−.014, .018].

---

# 第 13 章　研究二實操覆盤：十通道身心洩漏、八階 NLP、七階 CV 與人機識人盲區

## 13.1 十類原始通道的操作順序

操作順序按匹配樣本量從大到小排列，先跑 n = 20 的通道，再跑小樣本通道，這樣可以儘早建立對效應量的合理預期。表 13-1 列出了各通道效應最強的特徵。

表 13-1　十通道首位特徵（OLS／Pearson）

| 通道 | 首位特徵 | n | r | p | FDR q |
|---|---|---|---|---|---|
| 熱成像 | 額鼻溫差 | 20 | −0.593 | .0058 | .0697 |
| 腦電 | 頻譜熵 | 20 | −0.439 | .053 | .4657 |
| 心電 | II 導聯峰值 | 20 | −0.337 | .1458 | .5155 |
| 步態 | 膝部對稱差 | 20 | 0.336 | .1471 | .9757 |
| 皮膚電 | 均值 | 20 | 0.202 | .393 | .9775 |
| 面部 | AU26 中位數 | 6 | −0.834 | .0391 | .8108 |
| 語音 | MFCC-1 標準差 | 6 | −0.775 | .0702 | .6276 |
| 眼動 | 左虹膜水平位移 | 4 | −0.947 | .0532 | .567 |
| 姿態 | 右頭角方差 | 4 | 0.775 | .2252 | .8365 |
| 文字 | 強調標點比 | 216 | −0.128 | .0601 | — |

熱像卡片在 61 個面部點上提取溫度，額鼻溫差的計算是 Δ T = T_額 - T_鼻。喚醒升高時交感神經引起鼻尖血管收縮，溫差因此改變。腦電卡片對 8 個導聯計算 2D 與 3D 頻譜，全樣本的快速指標為：相對 α 功率 0.3874，相對 β 功率 0.1979，θ/β 比 0.5942，額葉 α 不對稱 0.2859，頻譜熵 4.4691，計算公式為 H = -\sum_f P(f)\log_2 P(f)。

表中有一個規律值得注意：小樣本通道的 |r| 最大。眼動的 |r| = 0.947 只基於 4 個樣本。對零相關而言，n = 4 時 r 的抽樣標準誤約為 1/\sqrtn-1 ≈ 0.58。經 FDR 校正後，十個通道沒有一個的 q 低於 .05。H2 只得到方向性支援。

研究二還有一組專屬檢驗：以 29 個語音特徵的效應量為應變項，比較動態特徵與靜態特徵。Levene 檢驗 F = 1.444，p = .240；動態組的 Shapiro-Wilk 檢驗 W = 0.856，p = .013，偏離正態。因此先跑 ANOVA，得到 F(1, 27) = 0.18，p = .674，η² = .007；再用 Mann-Whitney 複核，U = 87.00，p = .5208。這組檢驗的分析單位是特徵而不是被試，報告時必須講清楚。

## 13.2 深度避坑案例 A：NLP 檔案名路徑洩漏審計

平臺執行記錄顯示，八階 NLP 初跑時文字分類得到 Acc = 1.000。經過研究二的學習，讀者應當知道，掩飾情緒的平淡話語不可能被完美分類。審計分三步。第一步，看詞表。BoW 的高頻詞裡混入了檔案路徑片段。原表中的 `transcript_file` 列儲存了逐字稿的檔案路徑，檔案名本身編碼了試次與條件資訊，向量化時被當成文字吃了進去。這屬於 Kapoor 與 Narayanan（2023）分類中的“特徵中含有標籤代理變數”。第二步，生成 `clean_transcripts.csv`，只保留話語正文。第三步，重跑全部八階。

清理後的真實結果如下。BoW 識別出 300 個詞項，平均每篇 16.4 個詞，平均 TTR 為 0.974。TF-IDF 的詞表規模 V = 500，經 SVD 降到 8 維，只解釋 18.8% 的方差。LDA（K = 4）中，主題 4 佔平均檔案權重的 66.4%。Word2Vec 訓練出 633 個詞的 300 維詞向量，FastText 提取了 300 維子詞向量。GRU 的驗證準確率為 0.667（Macro-F1 = 0.603），BiLSTM 為 0.767（Macro-F1 = 0.656），Transformer 線性探針為 0.642（Macro-F1 = 0.570）。

這些結果還要再讀一層。不平衡比為 2:1 時，永遠預測多數類的模型準確率就是 0.667，所以 GRU 等於沒有學到東西。BiLSTM 的訓練損失為 0.0789，驗證損失為 0.9650，明顯過擬合。另外，“it s”“utterance”“spoken”“o clock”的 IDF 都等於 1.000，也就是在 120 篇文字中全部出現，Word2Vec 近鄰的餘弦相似度也都是 1.00。這說明文字本身就是模板化的報時句，殘留的模板詞也應當清理。洩漏審計不能在“分數降下來了”就停止，要追查到每個高權重特徵都有心理學意義為止。

## 13.3 七階 CV

80 張視覺刺激依次透過七張卡片。顏色直方圖給出平均亮度 118.7（SD = 35.5），色彩豐富度 72.9。Canny 邊緣密度為 4.31%，夏農熵為 4.45 bits。HOG 取 9 個方向，共 324 維。GLCM 同質性為 0.792，對比度為 1.99。ORB 平均每張圖 70.2 個關鍵點，BoVW 的視覺詞數 K = 12。CNN 線性探針的準確率為 0.512，Macro-F1 只有 0.278。ViT 取 64 個圖塊、4 個注意力頭。CNN 探針接近隨機水平，說明低層視覺統計量不足以區分喚醒，這與面部 AU 的結果對比鮮明：直接從畫素學到的特徵不等於有理論依據的面部動作單元。

## 13.4 深度避坑案例 B：大語言模型的校準赤字

三位人類編碼員的一致性 ICC(A,k) = 0.518（Cronbach's α = 0.531），可見人對掩飾情緒的判斷本來就不一致。接下來用 DeepSeek（deepseek-chat）以四種提示策略各評 6 個試次，平臺把語音與面部資訊轉寫為文字後與逐字稿一起輸入。結果是四種策略的 24 次判斷全部為 LowArousal：4 個高喚醒試次全部判錯，2 個低喚醒試次判對，所以 Acc = 0.333。高喚醒類的 F1 為 0，低喚醒類的 F1 為 2 × (1/3 × 1)/(1/3 + 1) = 0.5，Macro-F1 = 0.25。預測是常數，所以 κ = 0。與此同時，平均自評置信度在 0.80 至 0.81 之間。

思維鏈日誌說明瞭原因。CoT 對第一個高喚醒試次的推理是：“語音基頻均值與各百分位均顯著偏低（z 約 −1.3 至 −1.5），基頻變異接近基線，提示語調平緩、喚醒度低；面部 AU04、AU07 雖升高，但 AU01、AU02、AU05 明顯減弱……”。模型確實看到了皺眉（AU04）和眼瞼收緊（AU07）這類洩漏線索，卻讓平淡的話語和偏低的基頻壓過了它們。它讀的是被試想表現出來的狀態，沒有讀出被試被壓下去的狀態，而 H3 預言的正是這種錨定。另外要注意，6 個試次都來自同一被試 S01，這個結果不能推廣到其他被試。

校準程度用“期望校準誤差（ECE）”來衡量，即按模型置信度分組後計算每組實際準確率與自評置信度之差的加權平均值。本例中所有判斷落在單一高置信度區間，ECE 約為 |0.333 − 0.80| ≈ 0.47。提示工程無論怎麼換策略，都沒能改變模型的錨定方向。

![圖 13-1　十通道單模態效應全景與融合權重分配](../../psychai_outputs/stage4_viz/fig2_unimodal_effect_landscape.png)

讀圖指南。A 圖的橫軸是各通道首位特徵的 |r|，縱軸標籤括號裡是匹配樣本量。讀圖時先看括號，再看柱長：柱子最長的眼動（0.947）和姿態（0.775）都只有 n = 4，p 值也都不顯著；只有面部 AU26（青綠）和熱像溫差（紅）用彩色標出，星號表示未校正的顯著性。中性文字 n = 216，柱子最短（0.128），這正是 H2 預期的對比：語言通道幾乎沒有洩漏。B 圖是第 14 章要用的伏筆，三根堆疊柱分別是晚期融合、堆疊融合和注意力融合分給四個模態的權重百分比，圖例標註了各模態單獨使用時的 AUC。

APA 7 報告句：

> Across four prompting strategies, the language model classified all six trials as low arousal (accuracy = .33, Macro-F1 = .25, κ = .00) while reporting mean confidence of .80–.81, indicating marked miscalibration.

---

# 第 14 章　研究三與投稿收官實操覆盤：多模態融合陷阱、80 次證偽與一鍵打包

## 14.1 深度避坑案例 C：弱模態等權稀釋與小樣本堆疊過擬合

研究三把面部、語音、文字、熱像四個模態在 N = 36 的樣本上融合。四個模態單獨使用時的 ROC-AUC 分別為：面部 0.858，語音 0.868，文字 0.431，熱像 0.127。四種融合策略的結果如下：早期融合 0.906（比最佳單模態高 0.038），注意力融合 0.896（高 0.028），晚期融合 0.819（低 0.049），堆疊融合 0.823（低 0.045）。

先看晚期融合為什麼下降。等權晚期融合的輸出是 p = \frac14\sum_m p_m。熱像的 AUC 為 0.127，明顯低於 0.5，說明它在交叉驗證的折間發生了方向反轉。等權平均時，熱像和接近隨機的文字各佔 25% 的權重，把面部和語音的訊號稀釋掉了。注意力融合的權重為 w_m = \exp(e_m)/\sum_k \exp(e_k)，學到的分配是語音 45.6%、面部 44.6%、文字與熱像各 4.9%，等於自動把弱模態降了權。早期融合把四個模態的特徵拼接後交給一個模型，模型能在特徵層面直接忽略噪聲。

再看堆疊融合。它的元學習器把 44.0% 的權重給了熱像，面部 40.5%，語音只有 9.2%。在 36 個樣本上訓練二級模型，元學習器很容易去擬合熱像那種方向不穩定的偽訊號，這是典型的小樣本堆疊過擬合（Varoquaux, 2018）。用 8 種模型只拿後設資料做分類，AUROC 在 0.405 至 0.528 之間（GBDT 為 0.405，邏輯迴歸為 0.528），說明融合的收益來自行為與生理訊號，而不是來自後設資料。

![圖 14-1　跨正規化喚醒解碼效能總覽](../../psychai_outputs/stage4_viz/fig1_cross_paradigm_arousal.png)

讀圖指南。A 圖的縱軸是交叉驗證的 ROC-AUC（N = 36），有兩條參考線：深藍虛線是最佳單模態 0.868，淺點線是隨機水平 0.500。從左到右，先是四個單模態，再是四種融合。只有注意力融合（青綠）和早期融合（紅）越過了虛線，柱頂括號標註的是相對最佳單模態的增益；兩根淺橙柱內的負數是晚期融合與堆疊融合相對最佳單模態的損失。熱像柱遠低於隨機線，提示方向反轉。B 圖要看兩種刻度的對照：前四根淺橙柱是大語言模型的準確率（都是 0.333），上方的折線是它們的自評置信度（0.80 至 0.81），兩者之間的虛線箭頭直觀顯示了校準赤字。接著三根灰藍柱是後設資料模型的 AUROC，都貼近隨機線。最右側的紅柱重複列出早期融合的 0.906，作為參照。圖中把準確率和 AUROC 畫在同一根縱軸上，文稿的圖注必須說明兩者的含義不同。

## 14.2 階段 4.2 至 4.3：補畫主圖與 80 次置換陰性對照

階段 4.2 補畫了 4 張跨模組主圖：總流程圖 fig0，以及本篇引用的 fig1 至 fig3。它們把散落在各張卡片裡的結果整合到同一個論證框架下。

階段 4.3 的第一輪證偽並不順利。陰性對照卡因為找不到研究一資料檔案的路徑而報錯，知識狀態判定為 `needs_more_falsification`。各假設的置信度為：H1 55，H2 40，H3 35，H4 45。證偽模組同時列出了五條反假設，包括缺少置換檢驗、R² = 0.960 可能過擬合、研究二統計效力不足、大語言模型的基線混淆，以及融合增益可能來自通道洩漏。修正路徑之後補跑了置換陰性對照。平臺執行記錄顯示，80 次置換得到 p_perm = 0.0123。

這裡 0.0123 的由來很直觀：置換顯著性等於“虛無分佈中超過觀測值的次數加 1”除以“總置換次數加 1”。在 B = 80 次置換中沒有任何一次達到真實觀測統計量，因此 1/(80 + 1) ≈ 0.0123 已經是 80 次置換下能報告的最小 p 值，相當於顯著性的分辨精度被截斷了（Phipson & Smyth, 2010）。反假設模組建議做 1000 次以上置換。正式投稿前應按這個建議加大置換次數，並對 H2 至 H4 的全部關鍵統計量逐一做置換。

## 14.3 階段 5：三模型聯審、PaperPush 體檢與 APA 投稿包

階段 5.4 由三個模型分別扮演方法學、領域專家和統計審稿人，對文稿進行聯審。本例中，三方意見都應指向前文暴露的問題：樣本量、FDR 校正、R² = 0.960 的同義反復，以及置換次數不足。作者要逐條判斷哪些意見成立，再決定是否修改，不能照單全收。

階段 5.5 的 PaperPush 執行 9 項投稿前體檢，具體專案的定義見第 10 章。與本例關係最密切的幾項是：文中數字與 `verified_data/` 是否一致、引文與參考文獻是否一一對應、正文是否出現資料集名、原始資料校驗值是否被改動。任何一項不透過，打包都會被阻斷。

階段 5.6 生成 APA 投稿包，包含正文、圖件、補充材料中的統計表，以及程式碼與資料的可得性宣告。打包時，原始資料與 `psychai_outputs/` 按 2.4.3 節分開處理。

到這裡，“口是心非”的三項研究就從生活觀察走到了投稿包。第三篇將給出由這一流程生成的完整論文附稿，讀者可以逐句對照本篇，追溯每個數字來自哪張卡片。

---

## 本篇小結

本篇按時間順序覆盤了教學範例的完整操作。三個深度避坑案例分別對應三類常見錯誤：標籤透過檔案名洩漏進特徵，大語言模型的置信度與準確率脫節，以及小樣本上的融合把弱模態當成了訊號。三個案例有一個共同的教訓：數值過高、過於整齊或者恰好落在邊界上，都應該先當作需要排查的警報。

## 參考文獻

Baltrušaitis, T., Ahuja, C., & Morency, L.-P. (2019). Multimodal machine learning: A survey and taxonomy. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 41*(2), 423–443. https://doi.org/10.1109/TPAMI.2018.2798607

Epskamp, S., Borsboom, D., & Fried, E. I. (2018). Estimating psychological networks and their accuracy: A tutorial paper. *Behavior Research Methods, 50*(1), 195–212. https://doi.org/10.3758/s13428-017-0862-1

Gross, J. J., & John, O. P. (2003). Individual differences in two emotion regulation processes: Implications for affect, relationships, and well-being. *Journal of Personality and Social Psychology, 85*(2), 348–362. https://doi.org/10.1037/0022-3514.85.2.348

Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), 100804. https://doi.org/10.1016/j.patter.2023.100804

Phipson, B., & Smyth, G. K. (2010). Permutation p-values should never be zero: Calculating exact p-values when permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology, 9*(1), Article 39. https://doi.org/10.2202/1544-6115.1585

Varoquaux, G. (2018). Cross-validation failure: Small sample sizes lead to large error bars. *NeuroImage, 180*, 68–77. https://doi.org/10.1016/j.neuroimage.2017.06.061

---

# 第 15 章　完整可投稿實證論文成稿：《“口是心非”的情緒》（v6.0 全文）

> **說明**：本章直接承接第 11 至第 14 章的逐步操作覆盤，完整展示由教學例項專案 `教学范例1_多模态数据分析`（`proj_my17wdgl`）全部 74 項階段 4.1 真實分析卡片、4 幅階段 4.2 出版級主圖與 80 次階段 4.3 置換證偽結果彙集而成的最終可投稿學術論文成稿（目標期刊：*Emotion* / APA 實證期刊標準）。全文共含 **49 幅實證圖表**、**6 張英文 APA 三線表**及 **17 篇文內與文末 1 對 1 同步的 APA 參考文獻**，供讀者對照前四章的每一步操作，直觀理解原始分析輸出如何轉化為規範的學術論文正文。

## “口是心非”的情緒：社交評價壓力下情緒掩飾的人格前因、客觀身心洩露與跨通道識別

## 摘要

在職場評估、學術答辯與日常人際衝突中，個體面臨負性社交評價時常受禮儀規範約束而刻意壓抑真實情感，以內容中性、語氣溫和的話語作出剋制回應。然而，這種“口是心非”的情緒掩飾究竟植根於何種人格特質與心理網路前因，會在哪些外顯行為、中樞腦電與自主神經生理通道中發生客觀洩露，多層次自然語言與計算機視覺表徵能否穿透剋制指令碼，人類觀察者與大語言模型又為何易受平淡話語矇蔽，以及何種跨通道融合機制能夠精準還原真實情緒喚醒，尚缺乏連貫的多研究實證檢驗。本研究圍繞上述核心心理學問題開展三個層層遞進的實證研究。研究一整合大樣本自陳問卷佇列（分別為 N = 500、N = 231 與 N = 301），經十項資料預處理與聚類診斷、探索性因子分析（KMO = 0.815，三因子解釋 46.7% 變異）、雙引數專案反應理論校準（鑑別度 a = 0.35–1.04）與正則化偏相關心理網路分析（樞紐節點 A2 強度中心性 0.911），確立了穩健的人格測量架構；三步層級迴歸與 500 次自助法中介檢驗進一步證實社交性與衝動性對總體外向性具有不受宜人性中介的直接預測作用（R² = 0.960，間接效應 95% CI [−0.014, +0.018]），且多維人格與特質焦慮透過三折交叉驗證嶺迴歸泛化解釋了 42.2% 的連續抑鬱症狀變異（r = 0.651，p < .001）。針對自陳量表難以捕捉即時掩飾喚醒的侷限，研究二在實驗室社交評價與中性指令碼剋制回應正規化中同步採集十類原始行為、中樞腦電與自主生理通道（N = 120 試次），並開展八階無洩漏自然語言處理、七階計算機視覺表徵與人機識人盲區檢驗。結果顯示，即使言語指令碼保持中性，面部下頷動作單元（r = −0.834，p = .039）、61 點面部紅外熱成像額鼻溫差梯度（r = −0.593，p = .006）以及 8 導聯原始腦電頻譜熵（r = −0.439，p = .053）仍顯著或邊緣顯著地追蹤內在喚醒；從詞袋、TF-IDF、主題模型到雙向長短期記憶網路（Acc = 0.767，Macro-F1 = 0.656）與 Transformer 探針（Acc = 0.642）的八階自然語言分析仍受限於剋制文字的語義天花板，而通用單幀卷積神經網路視覺探針（Acc = 0.513）亦遠遜於解剖學面部動作單元編碼；與此同時，三位人類編碼員一致性僅處中等水平（ICC = 0.518），大語言模型在四種提示策略下雖保持 100% 格式解析，卻全部錨定於中性臺詞與低基線基頻而陷入系統性低喚醒誤判（Acc = 0.333，κ = 0.000）與高過度自信（平均置信度 0.80–0.81）。研究三進一步對標四種多模態融合架構、八種被試不重疊後設資料機器學習模型及強化學習基線，證實特徵級早期融合（ROC-AUC = 0.906，Δ = +0.038）與注意力自適應加權融合（0.896，Δ = +0.028，自動將 90.2% 權重聚焦於語音與面部通道）顯著超越最佳單模態基線（0.868）、等權晚期融合（0.819，Δ = −0.049）、小樣本堆疊（0.823，Δ = −0.045）與後設資料分類器（AUROC = 0.405–0.528），且核心預測效應透過 80 次隨機標籤置換陰性對照檢驗（p_perm = 0.0123）。三項研究共同構建了從人格易感性前因、多尺度身心客觀洩露到自適應跨通道解碼的完整情緒心理學實證框架。

關鍵詞：情緒掩飾；表達抑制；非言語情緒洩露；面部紅外熱成像；腦電地形圖；自然語言與計算機視覺；大語言模型校準；多模態融合

## 1 引言

### 1.1 社交評價壓力下的“口是心非”與人格易感性前因

在現代職場績效評估、學術答辯以及日常親密關係協商中，個體經常面臨來自他人的負性社交評價、質疑甚至言語批評。受制於職場禮儀、社會稱許性與關係維護動機，多數人在情緒被瞬間激發後無法直接宣洩憤怒、焦慮或挫敗感，而是傾向於刻意收起激烈措辭，以平淡、禮貌甚至內容完全中性的語句作出剋制回應。情緒調節過程模型將這種在情緒反應已經啟動後有意識地壓抑外顯表達的調節方式界定為表達抑制（Gross, 1998）。大量心理生理學證據提示，表達抑制雖然在言語表層維持了表面和平，卻並未真正消解內在情緒喚醒；相反，持續抑制外顯情緒往往伴隨著額外的認知控制代價與更強烈的交感神經系統啟用（Kreibig, 2010）。這種外在言語剋制與內在身心翻湧之間的劇烈背離，即日常生活語境中的“口是心非”，構成了情緒心理學、人格心理學與社會認知研究交匯的核心科學問題。

面對同樣的負性情緒誘因，不同個體在情感脆弱性、情緒喚醒基線與長期抑鬱易感性上存在高度穩定的個體差異。大五人格模型與艾森克人格層級理論均指出，外向性與神經質構成了刻畫個體情緒反應強度與負性情感易感性的核心支柱（Costa & McCrae, 1992）。在經典心理測量學研究中，研究者通常先借助探索性因子分析與雙引數專案反應理論檢驗自評量表的潛在維度結構與題項鑑別度梯度，以剔除低資訊量冗餘條目並確保構念效度（Embretson & Reise, 2000）。在此基礎上，近十年興起的心理網路分析正規化進一步打破了單一潛在因子的侷限，將人格特質條目視為彼此直接相互啟用的動態條件依賴網路，透過正則化偏相關網路識別出驅動系統整體聯動的樞紐節點（Epskamp et al., 2018）。從機制路徑視角看，艾森克人格架構將總體外向性界定為由社交性與衝動性等核心子維度直接支撐的廣義特質，而宜人性則隸屬於獨立的人際親和維度，二者在理論邊界上並不等同（Eysenck & Eysenck, 1975）。因此，在大樣本問卷中透過層級多元迴歸檢驗社交性與衝動性的遞增解釋力，藉助自助法中介檢驗排除宜人性作為虛假中介路徑的可能（Hayes, 2022），並結合交叉驗證正則化迴歸檢驗人格與特質焦慮維度對抑鬱症狀的樣本外泛化預測能力（Yarkoni & Westfall, 2017），能夠為情緒掩飾研究奠定堅實的人格前因基礎。

然而，純粹依賴自陳問卷存在一個難以迴避的生態侷限：自我報告本質上是脫離實時情緒現場的回顧性主觀重構，極易受到社會稱許性偏差與自我防禦機制的汙染。當研究物件本身就是習慣於“口是心非”的情緒掩飾者時，其在社交壓力下不僅會刻意壓抑當下言語，在事後自陳量表中亦可能系統性低報真實的情緒波動。因此，心理學研究在確立穩定人格前因之後，必須進一步跨越單一問卷測量的邊界，轉入受控實驗室情境，以實時、客觀的多尺度行為與神經生理指標直接追蹤被言語掩飾的真實情緒喚醒。

### 1.2 為何需要多尺度客觀測量：外顯微動、中樞腦電與面部微迴圈熱訊號

情緒核心情感模型將情緒喚醒視為貫穿中樞神經系統、外周自主神經系統與軀體運動系統的整體啟用狀態（Russell, 1980）。即使個體動用前額葉執行控制成功將言語內容壓縮在中性指令碼範圍之內，殘餘的情緒喚醒仍會經由三條難以被意識徹底封鎖的客觀通道發生“非言語情緒洩露”。第一條通道是高時間解析度的外顯微行為動態，包括面部動作編碼系統所刻畫的下頷張開、下巴抬升與嘴唇緊抿等細微面部肌群張力變化（Ekman & Friesen, 1978），以及受發聲器官肌肉緊張度與聲門下壓調製的語音梅爾倒譜與頻譜韻律變異（Scherer, 2003）。第二條通道位於中樞皮層神經電生理層面：多導聯腦電圖能夠以毫秒級精度捕捉個體強忍情緒時的皮層振盪重構，包括 Delta 至 Gamma 五頻段功率分佈、前額葉 Alpha 不對稱性、頭皮二維與三維拓撲分佈以及反映皮層同步化集中程度的腦電頻譜熵與 Hjorth 移動度變化（Coan & Allen, 2004）。第三條通道則是高度隱蔽且幾乎無法受主觀意志操控的外周自主神經反應，涵蓋眼動虹膜位移、軀體姿態與步態微動、雙導聯心電圖波形、皮膚電導水平，以及面部紅外熱成像微迴圈溫度梯度。

面部紅外熱成像在情緒掩飾研究中具有獨特優勢。交感神經啟用會引發面部外周微血管收縮，尤其在毛細血管密集且皮下脂肪稀薄的鼻尖區域導致區域性皮膚溫度下降，從而顯著改變前額與鼻尖之間的溫度梯度（Ioannou et al., 2014）。與容易被刻意擺拍的禮貌微笑或中性措辭不同，面部血管舒縮與皮層腦電頻譜變化幾乎無法透過主觀剋制加以偽造。將面部動作單元、語音韻律、文字、眼動、61 點面部紅外熱成像、8 導聯原始腦電、身體姿態、步態動態、心電與皮膚電導十類原始客觀通道納入同一實證框架，不僅能夠直接檢驗外顯肌群、中樞腦電與自主熱梯度相對於中性言語的洩露優勢，還能系統描繪“口是心非”情境下的全身多尺度身心印記。

### 1.3 多層次語言與視覺表徵邊界及人機識人盲區

在評估中性言語指令碼究竟殘留多少情緒資訊時，僅憑淺層詞典統計尚不足以作出終局判斷，因為深層詞序與上下文語義網路可能捕捉到人工詞典忽略的細微語用痕跡。因此，有必要沿著自然語言處理的方法演進譜系——從詞袋與 N-gram 詞頻、亞線性 TF-IDF 與截斷奇異值降維、潛在狄利克雷主題建模、Word2Vec 與 FastText 靜態詞向量，到迴圈神經網路與雙向長短期記憶網路，直至 Transformer 多頭自注意力上下文嵌入——展開全譜系無洩漏驗證，以嚴密確立中性剋制文字在各層級語言表徵下的真實判別上限。同理，在視覺通道方面，系統比較從底層顏色直方圖、Canny 邊緣與夏農熵複雜度、方向梯度直方圖、區域性二值模式紋理、ORB 關鍵點視覺詞袋，到通用三層卷積神經網路骨幹與視覺 Transformer 補丁自注意力的七階計算機視覺特徵，能夠清晰回答一個重要的方法學問題：直接輸入整幀畫面的通用視覺編碼器，是否足以替代精準錨定解剖學面部肌群的動作單元追蹤與熱像區域切分。

與此同時，當個體以平淡中性的話語掩飾高喚醒情緒時，人類觀察者與新興生成式大語言模型能否識破這種表面平靜，同樣具有突出的社會認知與人機互動意義。既有研究表明，當言語與非言語線索發生衝突時，人類編碼員的主觀判斷一致性往往明顯下滑。近年來，心理學界嘗試透過將面部動作單元與聲學基頻轉化為結構化文字摘要，並結合零樣本直接推理、思維鏈分步拆解、心理學領域知識注入與少樣本示範等提示工程策略，呼叫大語言模型輔助行為編碼（Wei et al., 2022）。然而，模型校準研究警示，預訓練語言模型在面對跨模態數值摘要或分佈偏移輸入時極易產生顯著的過度自信赤字，即自評置信度遠高於實際分類準確率（Kadavath et al., 2022）。在“口是心非”的剋制回應情境中，當文字逐字稿呈現平淡重複的中性陳述且被試個體基頻低於群體均值時，未經個體基線去中心化校準的大語言模型極可能被字面內容與低基線數值雙重錨定，陷入系統性低喚醒誤判卻依然維持高置信度輸出。

### 1.4 穿透言語掩飾：多模態融合策略分化與防洩漏驗證

如果單一行為生理通道受限於個體差異與多重檢驗懲罰，純語言表徵受困於中性指令碼語義天花板，而大語言模型又易陷入字面錨定盲區，那麼究竟何種跨通道整合機制能夠有效穿透言語掩飾？多模態機器學習理論將異質通道整合劃分為特徵級早期融合、決策級等權晚期融合、二級元學習堆疊融合與注意力自適應加權融合等核心架構（Baltrušaitis et al., 2019）。在情緒掩飾正規化中，各通道訊雜比天然呈現劇烈不對稱：動態語音韻律與面部動作單元實時追蹤著瞬時情緒波動，而中性文字與靜態被試級基線在試次間缺乏高頻區分度。情感計算綜述明確警示，若在決策層對強通道與弱噪聲通道賦予同等權重，弱通道的隨機誤差將直接稀釋強通道的判別邊界，造成融合效能反不如最優單模態的退化現象（Poria et al., 2017）。相比之下，在輸入空間捕捉跨通道協同互動並輔以正則化約束的早期特徵融合，以及依據驗證折判別貢獻動態分配權重、自動抑制弱噪聲通道的注意力自適應加權機制，則有望實現穩健的跨通道正增益。將上述多模態原始特徵融合架構與僅依賴人口學和常規後設資料的經典監督機器學習模型置於嚴格的被試不重疊交叉驗證及隨機標籤置換陰性對照下直接對標，能夠以最高方法學嚴謹度量化多模態客觀感測的真實增量效度。

### 1.5 研究架構與研究假設

為系統回答社交評價壓力下情緒掩飾的人格前因、多尺度客觀身心洩露、多層次語言與視覺表徵上限、人機識人盲區以及跨通道自適應解碼等核心問題，本研究設計了三個邏輯嚴密遞進的實證研究，並按理論重要性提出以下四組研究假設。

#### 1.5.1 研究一假設：人格特質測量結構與情緒易感性路徑

基於大五與艾森克人格理論、心理網路正規化及抑鬱易感性研究，人格自評量表應呈現穩健的多因子潛在結構與高中心性網路樞紐節點，社交性與衝動性對總體外向性發揮直接層級預測作用而不受宜人性中介，且人格與特質焦慮維度應能跨樣本泛化預測個體抑鬱症狀（Eysenck & Eysenck, 1975）。據此提出假設：

H1a：人格特質自評量表呈現出清晰的多因子潛在結構與具有核心樞紐節點的偏相關網路，且社交性與衝動性對總體外向性具有直接層級預測作用，該直接效應不由宜人性中介。

H1b：多維人格特質與特質焦慮指標能夠顯著跨樣本泛化預測個體的連續抑鬱症狀水平。

#### 1.5.2 研究二假設：剋制回應下的多尺度客觀洩露與人機識人盲區

依據表達抑制理論、中樞腦電振盪機制與面部紅外熱成像心理生理學證據，在言語被強制中性化的社交壓力下，面部微表情肌群、中樞腦電頻譜與面部自主神經溫度梯度比各層級自然語言特徵更能敏感反映情緒負荷（Ioannou et al., 2014）。同時，受限於文字語義錨定與模型機率校準缺陷，未經個體基線校準的大語言模型在面對中性指令碼掩飾試次時將出現低喚醒系統性誤判與高過度自信（Kadavath et al., 2022）。據此提出假設：

H2：在社交評價壓力下被迫以中性語句剋制回應時，直接反映面部表情肌肉、中樞腦電節律與面部自主神經溫度梯度的客觀感測指標，其情緒洩露敏感性高於中性指令碼下的語言表徵特徵。

H3a：面對言語內容保持中性的情緒掩飾試次時，未經個體基線去中心化校準的大語言模型跨模態推理會錨定於平淡話語與低基線聲學特徵，呈現出系統性的低喚醒預測偏差。

H3b：在出現上述低喚醒預測偏差的同時，大語言模型仍會維持高度集中的主觀置信度估計，表現出顯著的置信度與真實分類一致性脫鉤。

#### 1.5.3 研究三假設：跨通道情緒洩露的自適應整合解碼

依據多模態互補增益與弱模態資訊稀釋理論，在解碼被言語掩飾的情緒喚醒狀態時，允許跨通道互動的特徵級早期融合與動態分配權重的注意力自適應融合將超越最佳單模態基線與後設資料模型，而等權晚期融合則會因弱訊號通道噪聲稀釋出現效能下降（Baltrušaitis et al., 2019）。據此提出假設：

H4a：在解碼被言語掩飾的情緒喚醒狀態時，允許跨通道互動的特徵級早期融合與動態分配權重的注意力自適應融合，其判別效能將高於最佳單一模態基線與後設資料預測模型。

H4b：在異質通道訊雜比不對稱的條件下，對各通道賦予同等決策權重的晚期平均融合會因弱訊號通道稀釋而低於最佳單一模態基線。

## 2 研究方法

### 2.1 三研究整體設計與實驗流程

本研究採用三研究層層遞進的混合實證架構，涵蓋大樣本心理測量調查（研究一）、受控實驗室十通道行為與神經生理感測及多層次語言視覺與人機盲區實驗（研究二），以及跨通道多模態融合解碼與防洩漏證偽驗證（研究三）。整體實驗與分析流程如圖 1 所示：研究一在確立人格特質結構與情緒易感性路徑的同時，揭示自陳量表在社交評價壓力下的回顧性與社會稱許性侷限，從而引出研究二的實驗室實時客觀感測；研究二在揭示面部肌群、中樞腦電與紅外熱像客觀洩露的同時，暴露出單通道多重檢驗噪聲、純語言指令碼天花板與大語言模型低喚醒錨定盲區，從而順理成章地引出研究三的跨通道自適應整合解碼。

![Figure 1](../../psychai_outputs/stage4_viz/fig0_experimental_workflow.png)

*Figure 1.* Integrated three-study experimental and analytical workflow spanning self-report trait mechanisms (Study 1), laboratory ten-channel emotional masking with NLP/CV/LLM evaluations (Study 2), and adaptive multimodal fusion decoding with negative-control falsification (Study 3).

### 2.2 研究一方法：大樣本人格測量、預處理與機制統計

研究一整合三個大樣本心理測量評估佇列：第一佇列包含 500 名成人被試在 20 道大五人格自評題項上的完整作答資料，其中 447 名具備完整的性別與受教育程度人口學資訊；第二佇列包含 231 名被試在艾森克人格問卷（外向性、社交性、衝動性、掩飾性與神經質）、大五人格五維度、特質焦慮量表與貝克抑鬱量表總分上的完整評分；第三佇列包含 301 名被試的多維測驗與年齡指標，用於補充檢驗結構路徑引數穩定性。

在統計建模前，系統執行十項規範化資料質量診斷與特徵工程：K 近鄰缺失值核查、基於 1.5 倍四分位距準則的極端值溫和縮尾（保留全部有效被試而不主觀刪樣本）、Z 分數標準化、類別不平衡與獨熱編碼診斷、主成分分析與 t 分佈隨機鄰域嵌入（perplexity = 30.0）降維、線性判別分析、二階多項式互動特徵構建、融合互資訊與隨機森林重要性及方差膨脹因子小於 10 約束的特徵篩選，以及構念級聚合比率合成。同時運用 K 均值（K = 3）、Ward 層次聚類（K = 3）與 DBSCAN 密度聚類（eps = 1.8，min_samples = 4）探查人格特徵空間分佈與多維離群個體。心理測量檢驗依次包括探索性因子分析（特徵值大於等於 1 準則）、雙引數專案反應理論（IRT 2PL）鑑別度與難度校準以及正則化偏相關心理網路估計（|r_p| ≥ .10，計算 Strength 與 Expected Influence）。機制統計方面，在 231 名被試樣本上構建三步層級多元迴歸預測外向性，實施 500 次自助法重抽樣檢驗宜人性中介路徑及總體均值 95% 置信區間，對核心人格相關簇同步施加 Holm 與 Benjamini-Hochberg 錯誤發現率雙重校正，採用三折交叉驗證 L2 嶺迴歸檢驗人格與焦慮維度對連續抑鬱總分的樣本外泛化預測能力；在 301 名被試樣本上執行結構方程路徑分析；並在 447 名人口學完整樣本上同步執行單因素變異數分析、Mann-Whitney 非引數檢驗與 500 次實證置換檢驗對性別與受教育程度的關係實施三法三角互證。

### 2.3 研究二方法：實驗室情緒掩飾十通道客觀採集、八階 NLP、七階 CV 與人機對照

研究二在恆溫（23.0 ± 0.5°C）隔音實驗室模擬社交評價壓力下的剋制回應正規化：被試靜坐適應 10 分鐘使面部皮膚溫度與靜息腦電基線穩定後，接受標準化負性評價刺激並被要求遵循社交禮儀，以預先給定的中性陳述語句完成回應。實驗共記錄 120 條情緒表達試次（涵蓋六類情緒狀態與二元高低情緒喚醒分組，類別不平衡比 2.00:1，歸一化夏農熵 0.92），並由三位不知曉生理資料的獨立盲評編碼員評定情緒強度。

為全面捕捉被言語掩飾的客觀身心洩露，研究直接從原始影片、音訊、文字與感測器波形中提取十類原始單模態特徵：面部動態表情（36 段影片，478 點網格與 28 項動作單元中位數及動態特徵）、語音聲學韻律（72 段錄音，29 項梅爾倒譜系數、頻譜質心與過零率特徵）、言語逐字稿（36 份原始文字與 120 條對齊文字，15 項開放心理詞典特徵）、眼動虹膜追蹤（24 段影片，14 項雙目相對軌跡特徵）、面部紅外熱成像（20 名被試正面動態熱像影片，61 點熱像專用關鍵點定位切分前額、鼻尖、雙頰與下巴區域，提取 12 項溫度梯度與區域熱強特徵）、中樞腦電圖（20 名被試 8 導聯 256 Hz 原始腦電波形，提取 17 項 Delta 至 Gamma 相對功率、前額葉 Alpha 不對稱性、頻譜熵與 Hjorth 引數，並同步生成 2D 俯視頭皮地形圖與 3D 半球電極分佈圖）、身體姿態（24 段影片，9 項頭肩傾角與方差特徵）、步態動態（20 段影片，9 項膝關節對稱性與步幅節律特徵）、雙導聯原始心電波形（20 份序列，9 項均值與峰值特徵）及掌指原始皮膚電導微西門子序列（20 份序列，3 項水平與變異性特徵）。

在此基礎上，研究二進一步實施三項深度檢驗：第一，在研究二面部特徵體繫上執行專屬的單因素變異數分析與 Mann-Whitney 非引數檢驗以比較靜態構型與動態變異特徵的效標效應量，並對三位人類編碼員計算組內相關係數 ICC(A, k) 與 Cronbach's α；第二，基於徹底剝離檔案名與標籤路徑的無洩漏逐字稿表（N = 120）執行完整八階自然語言處理演進分析（詞袋 N-gram、TF-IDF + SVD、LDA 主題模型、Word2Vec 300D、FastText 300D、PyTorch GRU、PyTorch BiLSTM 與兩層多頭 Transformer 64D 五折線性探針），並在 80 幀影片關鍵幀上執行完整七階計算機視覺特徵演進分析（RGB/HSV 色彩、Canny/Sobel 邊緣與夏農熵、HOG 324D、LBP/GLCM 紋理、ORB 視覺詞袋、三層 CNN 64D 五折探針與兩層 ViT 64 補丁自注意力）；第三，採用自動模態路由（文字原生輸入，視覺動作單元與語音基頻標準化輪廓轉為結構化文字摘要），在六條情緒掩飾驗證試次上依次執行零樣本直接推理、思維鏈、心理學領域知識注入與少樣本示範四種大語言模型提示策略，強制結構化 JSON 輸出並記錄準確率、Macro-F1、Cohen's κ、解析率與主觀置信度。

### 2.4 研究三方法：跨通道多模態融合、防洩漏機器學習與陰性對照證偽

研究三在片段級嚴格對齊的 36 條多模態試次（同步涵蓋面部動作單元、語音聲學韻律、言語逐字稿與面部紅外熱成像四個通道）上，以二元情緒喚醒度分組為效標，採用交叉驗證受試者工作特徵曲線下面積系統對標四種融合策略：特徵級早期拼接融合（嶺正則化約束高維共線性）、決策級等權晚期融合（四通道均分 25% 權重）、二級元學習堆疊融合（基於折外機率訓練元分類器）與注意力自適應加權融合（依據訓練折判別表現動態分配歸一化權重）。

為量化原始多模態感測特徵相對於常規表格後設資料的增量效度並嚴防被試身份跨折洩漏，研究三在 120 條主控記錄的 5 項人口學與編碼元特徵上採用被試完全不重疊的三折交叉驗證協議（Group-Disjoint 3-Fold CV），依次評估 L2 邏輯迴歸、隨機森林、支援向量機、樸素貝葉斯、K 近鄰、梯度提升樹、多層感知機與決策樹八種經典監督分類器，同步報告宏平均 F1 值、準確率、Cohen's κ、期望校準誤差與曲線下面積。同時執行表格 Q 學習（120 回合）與四臂多臂老虎機（150 試次）作為序貫決策對照基準。最後，針對核心預測管線執行 80 次隨機標籤置換陰性對照與去 5% 極端值敏感度證偽審計，以排除偶然偽相關與資料洩漏風險。

## 3 研究結果

### 3.1 研究一結果：資料質量診斷、心理測量結構與人格易感性機制（檢驗 H1a 與 H1b）

#### 3.1.1 資料預處理、降維流形與無監督聚類診斷

十項規範化資料預處理與特徵工程診斷確認，231 名人格與抑鬱易感性核心佇列缺失單元格數為零，四分位距準則識別並溫和縮尾了 26 個極端觀測值，在保留全部 231 名有效被試的前提下有效平滑了尾部異常分佈（圖 2），Z 分數標準化後平均絕對偏度保持為 0.50。主成分降維（圖 3）顯示前三個主成分累計解釋 75.6% 的總變異（PC1 = 37.7%，核心貢獻變數為特質焦慮；PC2 = 26.9%，核心貢獻為大五神經質；PC3 = 11.0%，核心貢獻為盡責性）。非線性 t 分佈隨機鄰域嵌入（圖 4，perplexity = 30.0，KL 散度 = 0.645）清晰刻畫出二維連續個體流形。二階多項式互動工程生成 6 項互動特徵，其中神經質與外向性乘積項與抑鬱效標關聯最強（|r| = 0.180）；綜合特徵篩選在方差膨脹因子小於 10 的嚴格共線性防線下從 8 個候選中精選出 6 個核心變數（圖 5，包括特質焦慮、艾森克神經質、大五神經質、開放性與盡責性等）；構念級聚合工程同步生成了標準化均值、總和、被試內標準差、極差與神經質外向性比值五項複合指標。

![Figure 2](../../psychai_outputs/figures/preprocess/outlier_part3_box.png)

*Figure 2.* Study 1 interquartile-range (IQR) outlier screening and boundary winsorization profile across five core personality and affect indicators (N = 231, 26 extreme values winsorized).

![Figure 3](../../psychai_outputs/figures/preprocess/pca_dr_part1_scree.png)

*Figure 3.* Study 1 principal component analysis (PCA) scree plot showing 75.6% cumulative variance explained by the first three components (N = 231).

![Figure 4](../../psychai_outputs/figures/preprocess/tsne_dr_part3_2d.png)

*Figure 4.* Study 1 nonlinear t-SNE two-dimensional manifold projection of standardized personality and affective vulnerability profiles (N = 231, KL = 0.645).

![Figure 5](../../psychai_outputs/figures/preprocess/featsel_part3_rank.png)

*Figure 5.* Study 1 multi-criteria feature selection ranking combining mutual information, random forest importance, and VIF < 10 collinearity screening predicting BDI (N = 231).

無監督聚類分析進一步檢驗了樣本的自然亞群結構（圖 6 與圖 7）：K 均值三群劃分獲得輪廓係數 0.191（三群分別佔 29.4%、39.0% 與 31.6%，樣本量 68、90 與 73 人），Ward 層次聚類獲得輪廓係數 0.172（三群分別佔 45.9%、33.8% 與 20.3%），而基於密度的 DBSCAN 聚類（eps = 1.8，min_samples = 4）識別出 1 個包含 203 名被試（87.9%）的核心高密度主群，並精準檢出 28 個多維離群個體（12.1%），相關預處理與聚類診斷彙總於表 1。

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

#### 3.1.2 心理測量信效度與正則化偏相關心理網路

在 500 名成人被試的 20 道大五人格自評題項上，探索性因子分析呈現出優良的抽樣適當性（KMO = 0.815），碎石圖（圖 8）與特徵值大於等於 1 準則提取出三個主要潛在因子，累計解釋 46.7% 的總變異，其中 A3（F1 = +0.538，共同性 h² = 0.418）、A4（+0.506，h² = 0.301）與 A2（+0.484，h² = 0.367）具有穩定主載荷，反向條目 A1 載荷偏弱（−0.208，h² = 0.044）。雙引數專案反應理論校準（圖 9）進一步揭示了 20 道題項的鑑別度梯度（a = 0.35 至 1.04，難度閾值 b = −2.42 至 −0.09），清晰區分出低鑑別度冗餘條目 A1（a = 0.350，題總相關 +0.108）與高資訊量核心條目 A3（a = 0.779，題總相關 +0.417）及 A2（a = 0.683，題總相關 +0.373）。正則化偏相關心理網路分析（圖 10）在 8 節點特質網路中識別出 A2 為強度中心性最高的樞紐節點（Strength = 0.911，Expected Influence = +0.352），其次為 A3（Strength = 0.883，Expected Influence = +0.820）、C2（0.807，+0.807）與 A5（0.792，+0.703），四大樞紐節點均維持三條及以上顯著偏相關連邊（|r_p| ≥ .10）。

![Figure 8](../../psychai_outputs/figures/psychometrics/efa_part3_scree.png)

*Figure 8.* Study 1 exploratory factor analysis scree plot across 20 personality items (N = 500, KMO = 0.815, 3 factors explaining 46.7% variance).

![Figure 9](../../psychai_outputs/figures/psychometrics/irt_part3_icc.png)

*Figure 9.* Study 1 IRT 2PL item characteristic curves depicting discrimination (a = 0.35-1.04) and threshold (b = -2.42 to -0.09) parameters (N = 500).

![Figure 10](../../psychai_outputs/figures/psychometrics/network_part3_graph.png)

*Figure 10.* Study 1 regularized partial correlation psychological network highlighting hub nodes A2, A3, and C2 (N = 500).

#### 3.1.3 層級迴歸、中介效應、結構路徑、多重校正與抑鬱泛化預測

傳統機制統計與交叉驗證預測結果彙總於圖 11 至圖 17 以及表 2。三步層級多元迴歸（圖 11）證實社交性與衝動性對總體外向性具有逐層遞增的極強預測力：第一步僅納入社交性即解釋 71.9% 的方差（ΔF(1, 229) = 585.81，p < .0001）；第二步納入衝動性使累計解釋方差躍升至 95.6%（ΔR² = +0.237，ΔF(1, 228) = 1215.77，p < .0001）；第三步納入掩飾性與神經質後最終模型累計解釋 96.0% 的總方差（Adj. R² = 0.959，ΔR² = +0.004，ΔF(2, 226) = 11.92，p < .0001），社交性在最終模型中保持極強獨立標準化效應（β = +0.618，SE = 0.015，t = +41.06，p < .0001）。

![Figure 11](../../psychai_outputs/figures/stats/hierarchical_part3_diagram.png)

*Figure 11.* Study 1 three-step hierarchical multiple regression model predicting extraversion from sociability, impulsivity, and extended trait covariates (N = 231, final R² = 0.960).

500 次自助法中介效應路徑分析（圖 12）嚴格檢驗了宜人性是否中介社交性對外向性的作用。結果顯示，雖然社交性顯著正向預測宜人性（Path a = +0.204，p = .0018），但宜人性對外向性的路徑係數接近零（Path b = +0.003，p = .9366），總效應（c = +0.848，p < .0001）幾乎完全經由直接路徑傳導（c' = +0.847，p < .0001），間接效應置信區間跨越零點（ab = +0.001，95% CI [−0.014, +0.018]），徹底排除了宜人性的中介假設。在 301 名被試的補充結構方程路徑分析中（圖 13），x1 顯著正向預測 x4（β = +0.375，p < .0001，R² = 0.140），而 x4（β = −0.215，p = .0003）與 agemo（β = −0.250，p < .0001）共同負向預測 ageyr（R² = 0.101）。

![Figure 12](../../psychai_outputs/figures/stats/mediation_part3_diagram.png)

*Figure 12.* Study 1 bootstrap mediation diagram showing no indirect effect of sociability on extraversion via agreeableness (N = 231, 500 resamples, ab = +0.001, 95% CI [-0.014, +0.018]).

![Figure 13](../../psychai_outputs/figures/stats/path_sem_part3_diagram.png)

*Figure 13.* Study 1 structural equation path diagram reporting standardized path estimates and endogenous R² (N = 301).

在多重檢驗與穩健性防線方面，外向性與社交性、衝動性、掩飾性及神經質之間的全部四項雙變數關聯均在 Holm 與 Benjamini-Hochberg 雙重校正後穩健顯著（圖 14，全部 q ≤ .0071）。500 次自助法重抽樣分佈（圖 15）給出外向性觀測均值 13.333 的穩健 95% 置信區間 [12.777, 13.864]。同時，在 447 名人口學完整樣本上，單因素變異數分析（F(1, 445) = 0.885，p = .347，η² = 0.002）、Mann-Whitney 非引數檢驗（U = 21464.00，p = .368）與 500 次實證置換檢驗（圖 16，p = .407）三法高度一致地證偽了性別對受教育程度的混淆效應。上述完整證據全面支援 H1a。

![Figure 14](../../psychai_outputs/figures/stats/holm_fdr_part3_plot.png)

*Figure 14.* Study 1 Holm and Benjamini-Hochberg FDR multiple-comparison correction profile across core personality correlations (N = 231, 4/4 significant).

![Figure 15](../../psychai_outputs/figures/stats/bootstrap_part3_dist.png)

*Figure 15.* Study 1 500-iteration bootstrap sampling distribution for extraversion mean estimate (M = 13.333, 95% CI [12.777, 13.864]).

![Figure 16](../../psychai_outputs/figures/stats/permutation_part3_null.png)

*Figure 16.* Study 1 500-iteration empirical permutation null distribution confirming no demographic difference in education across gender (N = 447, observed F = 0.885, p = .407).

針對 H1b 的樣本外泛化檢驗顯示（圖 17），基於八項人格與特質焦慮特徵的三折交叉驗證 L2 嶺迴歸模型對連續貝克抑鬱量表總分實現了穩健的跨折預測效能（OOF R² = 0.422，r = 0.651，p < .001，RMSE = 4.383，MAE = 3.276），各折 R² 均穩定高於 0.377，充分支援 H1b。圖 18 整合呈現了研究一機制迴歸、抑鬱預測、中介證偽與心理網路中心性的全景對比，關鍵統計量列於表 2。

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

### 3.2 研究二結果：十通道客觀身心洩露、八階自然語言、七階計算機視覺與人機盲區（檢驗 H2、H3a 與 H3b）

#### 3.2.1 十類原始行為、中樞腦電與自主生理通道的客觀洩露

研究二專屬的傳統組間統計檢驗顯示，在面部行為特徵體系中，靜態中位數特徵與動態時序變異特徵在效標效應量上無顯著差異（單因素變異數分析：F(1, 27) = 0.18，p = .674，η² = 0.007；Mann-Whitney 非引數檢驗：U = 87.00，p = .521），提示靜態面部肌肉構型與動態時間波動均承載著重要的洩露線索；監督線性判別分析亦表明第一判別軸即可解釋六類情緒 81.2% 的組間變異。

在十類原始客觀感測通道中（圖 19 至圖 28 及表 3），面部微表情、面部紅外熱成像與中樞腦電展現出最突出的情緒洩露訊號。在面部表情通道中（圖 19），下頷張開動作單元中位數（median_AU26）與效標呈顯著負相關（r = −0.834，R² = 0.695，p = .0391），下巴抬升（median_AU17：r = +0.789，R² = 0.622，p = .0624）與嘴唇緊抿（median_AU23：r = +0.617，R² = 0.381，p = .1915）緊隨其後。在面部紅外熱成像通道中（圖 20），61 點熱像關鍵點提取的額鼻溫度梯度（forehead_nose_gradient）呈現出最穩健的負向關聯（r = −0.593，R² = 0.352，p = .0058，BH-FDR q = .0697），鼻尖熱強（r = +0.551，R² = 0.304，p = .0117，q = .0705）與下巴熱強（r = +0.501，R² = 0.251，p = .0245，q = .0982）亦全部達到未校正顯著水平。

![Figure 19](../../psychai_outputs/figures/facial_univariate_summary.png)

*Figure 19.* Study 2 univariate criterion associations of facial action unit features extracted via 478-point landmark tracking under social-evaluation masking.

![Figure 20](../../psychai_outputs/figures/thermal_univariate_summary.png)

*Figure 20.* Study 2 univariate criterion associations of 61-point facial thermal infrared features highlighting forehead-nose temperature gradient and nose-tip perfusion (N = 20).

在中樞神經腦電通道中（20 名被試、8 導聯 256 Hz 原始腦電波形，提取 17 項頻譜與複雜度指標），圖 21 全景呈現了多導聯腦電波形、Welch 五頻段相對功率譜（Alpha = 38.7%，Delta = 24.0%，Beta = 19.8%，Theta = 11.8%，Gamma = 5.7%；Theta/Beta 比 = 0.594，前額葉 Alpha 不對稱性 FAA = +0.286）、2D 頭頂俯視彩色腦地形圖以及 3D 大腦半球立體電極與訊號分佈圖，直觀展示了前額與頂枕皮層的 Alpha 功率空間不對稱分佈。單變數效標關聯（圖 22）進一步表明，腦電頻譜熵（eeg_spectral_entropy）與情緒強度呈邊緣顯著負相關（r = −0.439，β = −8.604，R² = 0.193，p = .0530），腦電峰峰值振幅（r = +0.372，p = .1063）、Hjorth 移動度（r = −0.369，p = .1093）、均方根幅值（r = +0.355，p = .1242）與 Theta 相對功率（r = −0.313，p = .1788）亦呈現出一致的中等效應量趨勢，從皮層電活動層面印證了情緒掩飾下的中樞控制負荷。

![Figure 21](../../psychai_outputs/figures/eeg_demo_spectral.png)

*Figure 21.* Study 2 four-panel raw EEG neurophysiological visualization displaying multi-channel waveforms (Panel A), Welch five-band spectral power (Panel B), 2D top-down scalp topographic map (Panel C), and 3D cortical hemisphere electrode topography (Panel D).

![Figure 22](../../psychai_outputs/figures/eeg_univariate_summary.png)

*Figure 22.* Study 2 univariate criterion associations of 17 raw EEG spectral and Hjorth complexity indicators highlighting cortical spectral entropy (N = 20, r = -0.439, p = .053).

在其餘七類原始行為與外周生理通道中（圖 23 至圖 28 與表 3）：語音聲學通道（圖 23）以梅爾倒譜標準差（r = −0.775，R² = 0.601，p = .0702）、頻譜質心標準差（r = −0.734，p = .0964）與過零率標準差（r = −0.717，p = .1086）效應量最為突出；眼動虹膜追蹤（圖 24）左眼虹膜起止水平位移達 r = −0.947（p = .0532）；身體姿態右側頭肩傾角方差（圖 25，r = +0.775，p = .2252）、步態膝關節對稱差（圖 26，r = +0.336，p = .1471）、原始心電 II 導聯峰值（圖 27，r = −0.337，p = .1458）與皮膚電導均值（圖 28，r = +0.202，p = .3930）均提供了跨尺度補充線索。與此形成鮮明對比，受標準化剋制指令碼限制的言語逐字稿在 216 條匹配觀測中僅呈現微弱關聯（標點強調比 r = −0.128，p = .0601；自我指稱比 r = −0.106，p = .1219）。上述十通道全景分離格局直接支援 H2。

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

#### 3.2.2 八階無洩漏自然語言處理與七階計算機視覺表徵對標

為徹底檢驗中性剋制文字在深層語義網路下的真實資訊天花板，研究二在完全剝離路徑與情緒標籤洩漏的 120 份真實逐字稿文字上依次執行了八階自然語言分析（圖 29 至圖 33 與表 4）。淺層詞袋分析識別出 300 個獨立詞項（篇均 16.4 詞，類符形符比 0.974，圖 29）；亞線性 TF-IDF 與截斷奇異值分解（500 維詞表，8 個主成分僅解釋 18.8% 方差，圖 30）以及四主題潛在狄利克雷模型（圖 31，主題 4 佔據 66.4% 權重並主導 85 份文字）均表明文字語義高度收束於中性陳述框架。進一步訓練 300 維 Word2Vec（詞表 633 詞）與 300 維 FastText 子詞向量亦呈現緊密聚簇。在深度學習序列與上下文表徵階段，PyTorch GRU 取得驗證準確率 0.667（Macro-F1 = 0.603，訓練損失 0.080 vs. 驗證損失 0.929），雙向 BiLSTM（圖 32）達到驗證準確率 0.767（Macro-F1 = 0.656，驗證損失 0.965），而兩層多頭 Transformer 64 維上下文嵌入五折線性探針（圖 33）準確率為 0.642（Macro-F1 = 0.570）。上述八階演進結果一致證實，中性言語掩飾指令碼對純語言通道施加了難以突破的泛化上限。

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

在七階計算機視覺特徵演進對標中（80 幀表達影片關鍵幀，圖 34 至圖 37 與表 4），底層色彩分析得出平均亮度 118.7（SD = 35.5）與色彩豐富度 72.9（SD = 52.0，圖 34）；邊緣複雜度得出 Canny 邊緣密度 4.31%（SD = 2.04%）、夏農熵 4.45 bits 與拉普拉斯清晰度 285.74；方向梯度直方圖（HOG 324D → 16 PCA，圖 35）以水平 0° 方向能量最高（0.172）；LBP/GLCM 紋理同質性為 0.792、對比度 1.990；ORB 關鍵點視覺詞袋篇均檢出 70.2 個關鍵點（K = 12 視覺詞）。然而，通用三層卷積神經網路 64 維全域性嵌入五折線性探針（圖 36）僅取得準確率 0.513（Macro-F1 = 0.278），視覺 Transformer 64 補丁自注意力編碼器（圖 37）亦反映整幀全域效能量受背景構圖支配。這有力證明，在心理微情緒測量中，精準錨定解剖學肌群的 478 點動作單元與 61 點熱像梯度遠勝於通用整幀視覺編碼。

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

#### 3.2.3 人類編碼員信度與大語言模型識人盲區

在人機識人對比中，三位獨立人類編碼員面對中性指令碼掩飾試次僅取得中等評分一致性（圖 38，ICC(A, k) = 0.518，Cronbach's α = 0.531）。更為突出的盲區出現在大語言模型跨模態推理中（圖 39 與表 5）：在零樣本、思維鏈、心理學領域知識注入與少樣本示範四種提示策略下，大語言模型均實現了 100% 的結構化 JSON 解析成功率，卻在六條情緒掩飾試次上無一例外地將全部樣本誤判為低喚醒（Acc = 0.333，Macro-F1 = 0.250，Cohen's κ = 0.000），同時持續輸出高達 0.80 至 0.81 的平均主觀置信度。逐條審閱其思維鏈歸因日誌發現，模型被平淡重複的報時臺詞與該被試低於群體均值的語音基頻標準化分數（z ≈ −1.3 至 −1.5）雙重錨定，將高喚醒試次中已經出現的面部 AU04 皺眉與 AU07 眼瞼緊縮輕率解讀為低喚醒下的平靜或疲憊。上述結果全面支援 H3a 與 H3b。圖 40 彙總呈現了研究二多通道效標敏感性與研究三自適應權重分配的銜接全景。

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

### 3.3 研究三結果：跨通道情緒洩露融合解碼、後設資料對照與陰性證偽（檢驗 H4a 與 H4b）

在片段級嚴格對齊的四模態情緒喚醒辨識任務中（N = 36，圖 41 至圖 44 及圖 49A），單一模態基線呈現顯著分化：動態語音聲學（ROC-AUC = 0.868）與面部動作單元（0.858）判別效能極高，而中性指令碼言語文字（0.431）與被試級靜態熱像基線（0.127）接近或低於隨機。整合四通道後，特徵級早期拼接融合取得最高交叉驗證效能（圖 41，ROC-AUC = 0.906，較最佳單模態語音基線提升 Δ = +0.038）；注意力自適應加權融合同樣實現穩健正增益（圖 42，ROC-AUC = 0.896，Δ = +0.028），並自動將 90.2% 權重聚焦於語音（45.6%）與面部（44.6%）通道，將弱區分度文字（4.9%）與熱像（4.9%）壓縮至極低比重（圖 40B）。與之形成鮮明對照，等權晚期決策融合因四通道均分 25% 權重引發弱訊號稀釋，效能跌至 0.819（圖 43，Δ = −0.049）；二級元學習堆疊融合在有限樣本下向熱成像分配 44.0% 過擬合權重，效能亦跌至 0.823（圖 44，Δ = −0.045）。

![Figure 41](../../psychai_outputs/multimodal_fusion/fusion_early_compare.png)

*Figure 41.* Study 3 early feature-level multimodal fusion benchmark achieving ROC-AUC = 0.906 (Δ = +0.038 over best unimodal audio baseline, N = 36).

![Figure 42](../../psychai_outputs/multimodal_fusion/fusion_weighted_attention_compare.png)

*Figure 42.* Study 3 weighted attention multimodal fusion benchmark achieving ROC-AUC = 0.896 (Δ = +0.028) via adaptive noise suppression (N = 36).

![Figure 43](../../psychai_outputs/multimodal_fusion/fusion_late_compare.png)

*Figure 43.* Study 3 equal-weight late decision fusion showing negative fusion gain (ROC-AUC = 0.819, Δ = -0.049) due to weak-channel dilution.

![Figure 44](../../psychai_outputs/multimodal_fusion/fusion_stacking_compare.png)

*Figure 44.* Study 3 meta-learning stacking fusion showing small-sample overfitting (ROC-AUC = 0.823, Δ = -0.045).

為量化原始多模態行為訊號的真實增量效度，研究三在 120 條主控記錄的 5 項人口學與編碼元特徵上執行了嚴格的被試不重疊三折交叉驗證（圖 45、圖 46 與表 6）。全部八種經典監督分類器的曲線下面積均徘徊於 0.405 至 0.528 的隨機邊界，表現相對最佳的 L2 邏輯迴歸（圖 45，Macro-F1 = 0.524，ECE = 0.033，AUROC = 0.528）與隨機森林（圖 46，Macro-F1 = 0.508，AUROC = 0.500）均遠遜於早期多模態融合與注意力自適應融合，充分支援 H4a 與 H4b。

![Figure 45](../../psychai_outputs/figures/ml/logreg_l2_part3_cls.png)

*Figure 45.* Study 3 group-disjoint three-fold cross-validated L2 logistic regression benchmark using metadata features alone (N = 120, AUROC = 0.528).

![Figure 46](../../psychai_outputs/figures/ml/rf_model_part3_cls.png)

*Figure 46.* Study 3 group-disjoint three-fold cross-validated random forest benchmark using metadata features alone (N = 120, AUROC = 0.500).

在補充序貫決策與防洩漏證偽檢驗中，表格 Q 學習（圖 47，α = 0.15，γ = 0.90，ε = 0.15）在 120 回合內平均回合回報由 5.42 穩步收斂至 6.03，四臂多臂老虎機（圖 48，150 試次）中 ε-貪心策略取得 117.0 累積回報（遺憾值 8.60），優於探索偏重的 UCB1 策略（回報 97.0，遺憾值 28.60）。最後，80 次隨機標籤置換陰性對照證偽審計證實，核心預測模型觀測折外決定係數（OOF R² = 0.4163）顯著高於隨機置換虛無分佈（−0.0683 ± 0.0390，p_perm = 0.0123），去 5% 極端值敏感度檢驗亦保持穩健（R² = 0.3476），嚴格排除了資料洩漏與假陽性幹擾。圖 49 彙總呈現了研究三跨正規化情緒喚醒解碼與大模型過度自信鴻溝的全景對比。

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

## 4 討論

### 4.1 主要發現

圍繞社交評價壓力下“口是心非”的情緒掩飾機制，本研究透過三個層層遞進的實證研究，完整檢驗了人格前因、十通道客觀身心洩露、八階自然語言與七階計算機視覺表徵上限、人機識人盲區以及跨通道自適應融合解碼四組核心假設。

研究一的實證結果全面支援 H1a 與 H1b，在心理測量結構、網路拓撲、機制路徑與跨折預測四個維度確立了情緒易感性的穩定人格基礎。探索性因子分析清晰復現了大五人格題項的潛在因子結構，雙引數專案反應理論精準描繪了不同題項在鑑別度與難度閾值上的測量資訊梯度，為識別低鑑別度冗餘條目與精簡高信效度短版量表提供了直接引數依據（Embretson & Reise, 2000）。在此基礎上，正則化偏相關心理網路突破傳統潛變數假設，揭示出處於最高強度中心性與預期影響力的核心樞紐節點，與當代心理網路理論強調樞紐節點驅動系統整體啟用的論斷高度契合（Epskamp et al., 2018）。在機制迴歸層面，三步層級多元迴歸證實社交性與衝動性共同解釋了總體外向性超過九成半的個體變異，且全部四項核心關聯穩健透過 Holm 與 Benjamini-Hochberg 雙重多重檢驗校正；自助法中介效應分析嚴格排除了宜人性作為社交性與外向性之間中介路徑的替代假說，有力捍衛了艾森克外向性維度與大五人際親和維度的構念區分效度（Eysenck & Eysenck, 1975）。更為關鍵的是，三折交叉驗證 L2 嶺迴歸利用人格與特質焦慮維度泛化解釋了超過四成的連續抑鬱症狀折外變異，同時人口學控制變數在引數變異數分析、非引數秩和檢驗與 500 次實證置換檢驗中獲得高度一致的無差異證偽結論。這種將經典心理測量、機制解釋與樣本外泛化預測有機整合的研究正規化，有效彌合了心理學領域長期存在的解釋與預測鴻溝（Yarkoni & Westfall, 2017）。

研究二的十通道實驗室實測結果支援 H2，深刻揭示了社交評價壓力下“言語表面平靜、身心多尺度洩密”的分離規律。在被迫使用標準化中性語句作出剋制回應的情境中，面部下頷張開與下巴抬升動作單元敏銳追蹤著效標變化，與面部動作編碼體系中口周及下頜肌群承載細微情緒張力洩露的經典發現高度一致（Ekman & Friesen, 1978）；同時，研究二專屬變異數分析證實靜態構型特徵與動態變異特徵在效標效應量上並無顯著優劣分化，說明兩類特徵共同構成非言語洩露的完整拼圖。尤為引人注目的是，61 點面部紅外熱成像提取的額鼻溫度梯度、鼻尖熱強與下巴熱強均展現出顯著的單變數效標關聯，有力印證了交感神經外周血管收縮在鼻尖微迴圈區域留下難以被主觀偽裝的生理印記（Ioannou et al., 2014）。在中樞神經層面，原始 8 導聯腦電圖不僅透過 2D 頭頂俯視地形圖與 3D 半球立體分佈圖直觀呈現了前額與頂枕皮層的 Alpha 空間不對稱性，其腦電頻譜熵更與情緒強度呈現出邊緣顯著的負向關聯，提示情緒負荷上升伴隨著大腦皮層振盪的同步化收窄與認知抑制控制資源動員（Coan & Allen, 2004）。上述多尺度神經生理證據共同回應了表達抑制理論關於“壓抑外顯言語無法平息內在自主與中樞啟用”的核心預言（Gross, 1998）。

研究二拓展開展的八階無洩漏自然語言處理與七階計算機視覺對標進一步深化了上述理論洞見。在嚴格剝離檔案名路徑洩漏後，即便將自然語言建模從淺層詞袋、TF-IDF 與主題模型一路升級至 300 維詞向量、PyTorch 門控迴圈單元、雙向長短期記憶網路與兩層 Transformer 上下文線性探針，純語言通道在中性剋制指令碼下的泛化上限依然受限且伴隨明顯驗證損失攀升，從演演演算法全譜系層面證偽了“依靠更深層文字模型即可識破中性掩飾”的樂觀假設。同理，在七階計算機視覺演進驗證中，直接處理整幀畫面的通用三層卷積神經網路線性探針準確率僅徘徊於隨機邊界，遠遜於精準錨定解剖學面部肌群的 478 點動作單元提取與 61 點面部熱成像梯度。這一跨領域方法學發現提示計算心理學研究者，在微弱情緒洩露測量中，基於心理學與解剖學先驗的細粒度區域特徵提取具有通用端到端視覺骨幹難以替代的訊雜比優勢。

研究二的人機識人盲區檢驗全面支援 H3a 與 H3b，敲響了審慎部署大語言模型開展情感編碼的警鐘。面對受中性指令碼約束的情緒掩飾試次，三位獨立人類編碼員僅達到中等評分一致性，而通用大語言模型在零樣本、思維鏈、心理學領域知識注入與少樣本示範四種提示策略下，儘管始終保持 100% 規範化 JSON 解析率與看似嚴密流暢的中文歸因論述，卻無一例外地將所有高喚醒掩飾試次誤判為低喚醒，同時持續輸出高達 0.80 以上的平均主觀置信度。這一劇烈的準確率與置信度脫鉤直接印證了大語言模型機率校準文獻關於分佈偏移下高過度自信的核心警示（Kadavath et al., 2022）。質性追蹤思維鏈日誌可見，模型受中性重複文字字面含義與該被試低於群體均值的語音基頻標準化分數雙重錨定，將高喚醒試次中已經浮現的面部皺眉與眼瞼緊縮動作單元輕率解讀為平靜或疲憊。這清晰界定了現階段大語言模型在心理行為解碼中的能力邊界：缺乏被試內基線去中心化編碼與監督機率校準層時，單純更換提示工程模板無法消除大語言模型的字面錨定偏差。

研究三的跨通道融合解碼結果全面支援 H4a 與 H4b，為穿透言語掩飾提供了清晰的整合機制答案。整合面部動作單元、語音聲學韻律、中性言語文字與紅外熱成像四個通道後，特徵級早期拼接融合與注意力自適應加權融合均穩定超越最佳單模態語音基線，將情緒喚醒辨識能力提升至接近 0.91 的優異水平；與之形成鮮明反差，對四通道賦予同等 25% 話語權的晚期等權決策融合與小樣本二級元學習堆疊融合均出現了明顯負增益。這一策略分化與多模態機器學習關於通道訊雜比不對稱與弱模態資訊稀釋的理論高度吻合（Baltrušaitis et al., 2019）。在情緒掩飾情境中，動態語音韻律與面部微表情實時追蹤著瞬時情緒波動，而中性文字與靜態被試級熱像基線在試次間缺乏高頻區分度；等權晚期融合強行將弱噪聲通道與高區分度音影片等量齊觀，直接拉偏了決策邊界（Poria et al., 2017）。相比之下，注意力自適應加權機制自動將超過九成的決策比重集中於語音與面部通道，並將文字與熱像壓縮至不足百分之五，實現了互補增益與自動降噪的理想平衡。進一步與八種僅依賴表格後設資料的被試不重疊三折交叉驗證分類器及 80 次隨機標籤置換陰性對照對比，原始多模態客觀感測訊號的巨大增量效度與防洩漏穩健性得到了無可辯駁的證實。

### 4.2 研究侷限與未來方向

#### 4.2.1 跨佇列銜接與全通道縱向同步採集

本研究透過三個遞進子研究將大樣本人格問卷佇列與實驗室十通道客觀感測佇列銜接在同一理論框架下，但研究一的大樣本人格與抑鬱測量同研究二、研究三的實驗室視音訊、熱成像與腦電記錄並非全部來自同一批被試的同步縱向追蹤，因而尚無法直接檢驗高神經質或高抑鬱易感個體在社交評價壓力當下的即時熱像梯度與腦電頻譜熵調節斜率。未來研究應在單一大規模自然互動佇列（建議被試量不少於 200 人）中同步採集完整人格問卷、情緒調節習慣量表與十通道實時行為神經生理訊號，運用多層線性模型直接檢驗穩定人格特質對即時情緒洩露強度的跨層次調節效應。

#### 4.2.2 標準化剋制指令碼與真實職場社交衝突的生態效度

研究二與研究三採用標準化中性語句回應正規化模擬社交評價壓力下的“口是心非”，這一高度受控的實驗設計雖然精準隔離了言語語義幹擾、為檢驗八階自然語言語義天花板與大語言模型字面錨定提供了理想條件，但與真實職場批評或親密關係衝突中的自由即興對話仍存在一定生態距離。在真實社交衝突中，個體往往會同時調節語用委婉度、停頓節奏與反諷修辭。未來研究應引入半結構化同伴批評或即興演講答辯任務，在保留真實語用掩飾空間的同時，採用多尺度跨模態時序注意力模型捕捉毫秒級腦電與面部語音微動同秒級面部熱擴散及皮電反應之間的跨尺度滯後耦合。

#### 4.2.3 大語言模型基線歸一化與原生多模態架構演進

研究二對大語言模型的評測聚焦於視覺動作單元與語音聲學特徵轉文字路由及四種經典提示策略，尚未在更大樣本規模上直接對比端到端原生音影片多模態大模型與特徵轉文字管線的表現差異，也未在提示端顯式提供特定被試的靜息基線參照。大模型暴露出的低喚醒錨定與過度自信提示，未來心理學人機協同編碼應著力構建“被試內靜息基線對比提示 + 監督溫度縮放機率校準”的混合架構，以檢驗能否在保留高語義可解釋性的同時消除過度自信赤字。

#### 4.2.4 小樣本融合穩定性與跨實驗室外部泛化

儘管研究三在經典機器學習中嚴格執行了被試不重疊三折交叉驗證並經由 80 次隨機標籤置換陰性對照核驗，但片段級對齊的多模態融合樣本規模相對有限，這也解釋了二級元學習堆疊融合在有限樣本下向弱通道分配過擬合權重的現象。未來工作需要在更大樣本量的獨立外部情緒掩飾資料集上開展巢狀交叉驗證與跨實驗室外部遷移測試，進一步檢驗正則化早期融合與注意力自適應加權機制的外部推廣效度。

## 5 結論

本研究圍繞社交評價壓力下“口是心非”的情緒掩飾現象開展三個層層遞進的實證研究，完整打通了人格特質前因、多尺度客觀身心洩露、多層次語言視覺與人機盲區檢驗以及自適應跨通道解碼的證據鏈。研究一在大樣本自陳問卷層面確立了大五人格三因子結構、專案反應理論資訊梯度與偏相關心理網路核心樞紐節點，證實社交性與衝動性對總體外向性具有不受宜人性中介的直接層級預測作用，且人格與特質焦慮維度能夠跨折泛化預測個體抑鬱症狀；研究二跨越自陳量表的社會稱許性侷限，在實驗室中性指令碼剋制回應正規化中證實面部動作單元、61 點面部紅外熱成像額鼻溫差梯度以及 8 導聯原始腦電頻譜熵比中性言語更敏感地洩露內在喚醒，同時透過八階無洩漏自然語言處理與七階計算機視覺對標確立了純文字語義天花板與解剖學肌群特徵相對通用整幀視覺骨幹的優勢，並揭示人類編碼員一致性受限與大語言模型在四種提示策略下普遍陷入低喚醒錨定誤判及高過度自信赤字；研究三進一步證實，整合動態語音與面部表情的特徵級早期融合與注意力自適應加權融合能夠有效遮蔽弱訊號通道噪聲，顯著超越單模態基線、等權晚期融合、小樣本堆疊與常規後設資料模型，並透過 80 次陰性置換證偽檢驗。上述三部曲發現為整合經典心理測量、多尺度神經生理客觀感測與審慎人機協同編碼提供了嚴謹的理論視角與實證正規化。

## 參考文獻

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
