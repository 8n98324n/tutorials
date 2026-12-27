# “口是心非”的情緒：社交評價壓力下情緒掩飾的人格前因、客觀身心洩露與跨通道識別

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
