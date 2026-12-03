# 創新性

> 回到 [README](../README.md)。原則：只寫有實驗紀錄支持的內容；新做法、對外部方法的修改、屬於標準作法的部分分開寫。數字的完整上下文見 [experiments.md](experiments.md)。

## 1. 主要貢獻

### 1.1 用「認出對手是誰」來推段位（最大的單一增益）

- 觀察：每盤訓練棋局只標註一方，但對手約九成也是訓練集裡有段位的 ID；測試題的棋手不在訓練集，他們的對手多半在。
- 作法：把棋手辨識模型（HSL3 編碼器、不讀 HumanSL 的版本）改用在**對手方**，查出候選對手的已知段位，經「對手段位 | 本人段位、讓子、顏色」轉換表換成本人段位的似然，再以 naive Bayes 與 LightGBM 整合成每題特徵（`train/rank_stack_lgbm/vote_features.py`）。
- 防洩漏：棋局依雜湊分成 2／3／5 份，每盤的對手都由「沒看過這盤」的 fold 模型認；溫度用本人方（答案已知）校準；名單中等於本人的候選者機率設為 0。
- 證據：同一批題目上，只看本人方 HumanSL 0.6279、只看對手方 HumanSL 0.6687、只用對手身分投票 0.7107；第一個只用投票的上傳 0.7281，與 Phase 3 堆疊後 0.8016（Phase 3 單獨 0.7253381）。
- 與標準作法的關係：naive Bayes 似然、LightGBM 堆疊 [Ke2017; Wolpert1992] 都是標準元件；新的是「把辨識模型當成對手段位的感測器」這個資料結構上的用法。是否有先行文獻：待查。

### 1.2 把 Muon 用在棋手辨識 Transformer（外部方法的應用與修改）

- 自行重寫 Muon [Jordan2024]（`train/hsl3_identifier/muon.py`），並決定參數分工：Transformer 區塊的二維矩陣與嵌入投影用 Muon，其餘（嵌入表、棋手分類矩陣、LayerNorm、偏差、段位頭）用 AdamW；q／k／v 融合矩陣拆成 3 個分別正交化；權重衰減換算成與 AdamW 相同的每步衰減；兩個最佳化器共用 OneCycle 排程與存檔／續訓介面（`Both`）。
- 證據：同配方只換最佳化器（vc AdamW → vm Muon），留出棋局第一名 0.371–0.382 → 0.435–0.442；公榜 0.8018 → 0.8063（bag7nm，加入 vn、vm 兩個 Muon 家族）。

### 1.3 LZ35 每盤向量接進每手 Transformer

- 作法：把 805 維每盤 Leela Zero 統計經兩層 MLP（最後一層初始化為 0，訓練起點等於原模型）加到每個 token（`train/hsl3_identifier/model.py`，`--gfeat`）。
- 證據：辨識模型留出棋局第一名 0.4592 → 0.4865、單組堆疊 0.7975 → 0.8041。
- 零初始化的旁路注入屬常見技巧，不宣稱為新方法。

### 1.4 分身（twin）修正與段位先驗

- 發現：訓練集的「棋手 ID」其實是帳號的分段（每 ID 約 50 盤），同帳號分段的棋風幾乎相同、段位 72–79% 相同。
- 作法：用 3 個 HSL3 棋手辨識模型（競賽一訓練的 AdamW 模型）找題目棋手在訓練集的分身，依相似度 z 把預測往分身段位拉；另依「每個段位的 ID 數比例」乘上先驗的 0.5 次方（label shift 校正 [Saerens2002; Lipton2018] 的簡化版，EM／BBSE 的估計與 ID 比例一致）。
- 證據：clean val s3 0.7883 → 先驗 0.7908 → 4 堆疊平均 0.7930 → 分身 0.7956；公榜 0.8018274。分身的增益有上限（約 +0.003），因為分段之間 25% 段位不同。

### 1.5 TabICL 當堆疊層的基學習器

- 用預訓練的表格 in-context 模型 TabICL [Qu2025; Qu2026] 補充 LightGBM：同一套 143 欄特徵、同 5 折，以依類別平衡抽樣的 48k／96k 題當 context，多個抽樣種子等權平均。堆疊層 OOF 0.7952 對 LightGBM 0.7925，5 折都較高；加進最終組合 +0.0026。
- 性質：現成模型的應用；自行設計的是 context 抽樣、bagging 與在堆疊層的定位。

## 2. 沿用的既有成分（最終版沒有修改）

- Phase 3：HumanSL10 408 維特徵、2,496 盤 KataGo 補標與 32 盤對齊閘門、Rank D 覆蓋率均化、四個家族的巢狀 LOFO 融合。
- 分身搜尋用的 3 個 HSL3 模型（`m10_rw05`、`m4_s3L224`、`m13_s21`）：沿用棋手辨識（競賽一）訓練好的權重，沒有重新訓練。
- 本隊私有資料集：HumanSL shard、LZ35、SE、m45 特徵。

## 3. 屬於標準作法的部分（不宣稱創新）

- 依棋手分組的交叉驗證、事先列出候選並在驗證上選版。
- 等權集成、LightGBM 堆疊、期望分數解碼。
- cosine-softmax 分類訓練、Transformer 序列編碼、OneCycle 學習率、AdamW。
- 偽標籤 [Lee2013]：辨識準確率有升（0.459 → 0.477），但堆疊沒有變好；只留在 vw 家族。

## 4. 修改了外部資源的哪一部分

| 外部資源 | 有沒有修改 | 說明 |
|---|---|---|
| KataGo 引擎 v1.18.2（程式 MIT）與 HumanSL 模型 `b18c384nbt-humanv0`（v1.15.0；權重依 https://katagotraining.org/network_license/ ） | 沒有修改程式或權重 | 直接：只在 Phase 3 以 analysis engine 補標 2,496 盤測試棋局。間接：分身模型與 Phase 3 讀的訓練棋局 HumanSL shard 是本隊私有資料集的存檔特徵 |
| Leela Zero 網路：LZ35（35 個）與 m45 另加的 10 個（程式 GPL-3.0-or-later；權重授權未核驗） | 比賽流程沒有直接使用 | 間接：只用資料集中算好的每盤統計（`v2_f35`、`v2_f35_opponent`、`v2_m45_snapshot`）。重新產生的程式 `external/strength_predict/strength_predict/lz_policy.py` 依 Leela Zero `src/Network.cpp` 的權重格式與前向計算以 PyTorch 重寫（沒有逐字複製） |
| GoAIRatings（MIT） | 沒有修改 | 只引用排行榜的分組與名稱，用來挑選 45 個 teacher |
| Strength Estimator `se_go.pt`（權重授權未核驗） | 沒有修改 | 間接：只經 Phase 3 的 `se.parquet`（74 維） |
| 競賽一的 3 個 HSL3 模型（本隊訓練，放在 Hugging Face `task2_models`） | 沒有修改、沒有重訓 | 分身搜尋的嵌入 |
| Muon | 自行重寫 | 參數分工、q／k／v 拆分、權重衰減換算、雙最佳化器包裝（§1.2） |
| TabICL 2.2.0（程式 BSD-3-Clause）與 checkpoint `tabicl-classifier-v2-20260212` | 沒有修改模型 | 自訂 context 抽樣、bagging；試過官方的微調介面但沒採用 |
| Phase 3 程式 | 兩支改成低記憶體版（`train/rank_phase3/patched/`，為了在 Colab L4 上跑並輸出各家族 OOF） | 其餘只改路徑（`train/rank_phase3/README.md`） |

## 5. 生成式 AI 的使用

- 工具：Claude Code [Anthropic2025]。比賽期間大量使用，賽後整理本程式庫時也使用。
- 它做了什麼：撰寫與重構程式（包括把比賽時的腳本整理成本 repo 的模組）、排程與監看實驗、整理實驗紀錄與數字、撰寫本 repo 的文件；2026-12 依合規檢查清單整理文件（授權、重現說明、`.gitignore`）也由它執行。
- 它沒有做的：不在預測流程內。repo 的程式不呼叫任何生成式 AI 模型或 API，預測只來自本文列出的模型與規則；選版依自己的驗證分數（[experiments.md](experiments.md)），數字都有實驗紀錄可查。
- 怎麼檢查：用可重跑的客觀檢查確認 AI 寫的程式——上傳檔由下載的中間檔逐位元組重現（sha256 `be2644fd…21187`，2026-11-27）、重構前後 19 個等價測試全部相同（`tests/equivalence/`）、smoke test 27／27 通過（[reproduce.md](reproduce.md)）。
- 隊員人工審查的分工與範圍沒有逐項紀錄：待查（由書面報告補充）。README 的「生成式 AI 使用聲明」與本節一致。
