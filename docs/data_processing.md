# 資料處理

> 回到 [README](../README.md)。路徑都相對於 `AICUP_GO_ROOT`（見 `configs/paths.json`）；程式在 `aicup_go/prepare/`、`external/`。

## 1. 官方資料

- 訓練集 v1.1 [AICUP2026Data]：`train_{D,C,B,A,1D,…,6D}.csv` 共 10 檔，每檔 10 萬盤，合計 1,000,000 盤；欄位 `player_id, game_id, rank, color, sgf_content`；8,007 個有段位的棋手 ID，每盤只標記其中一方（`color` = 被標記棋手執的顏色）。
- SGF 內只有棋盤大小、讓子數 `HD` 與著手，沒有其他資訊。
- 測試：棋力 800 題、10,000 盤；所有測試棋局的讓子都是 0 或 1。

## 2. SGF 解析（`aicup_go/sgf.py`、`prepare/train_arrays.py`、`prepare/test_bundle.py`）

- 以正規表示式 `;\s*([BW])\[([a-z]{0,2})\]` 取出著手；座標 `point = y·19 + x`，空座標或 `tt` 視為 pass（361）；每手存成 `color·512 + point`（uint16）。
- 所有棋局串接成 `data/proc/moves.npy`（443,788,144 B）、`offs.npy`（每盤起點，8,000,136 B）、`meta.npz`（player 索引、rank 0–9、color、hd、ID 字串、game_id；43,513,924 B）。
- 測試檔合併成一個 `data/proc/test.pkl`（52,934,183 B；`test_bundle.py` 同時讀入兩個競賽的測試檔，格式與比賽時相同）：所有測試棋局共用同一種陣列格式，另記每題的棋局索引與每個候選池的候選人清單。測試棋局之間沒有完全相同的著手序列。
- 前處理只做格式轉換，**沒有刪改任何棋譜**；也沒有做旋轉／鏡像增強（棋局沒有被旋轉過：讓子 0 的棋局有 86% 的第一手落在同一個象限）。

## 3. 讓子棋的顏色與「本人方／對手方」標記（對手標記）

- 主辦單位說明：讓子 ≥2 的棋譜（1）沒有記錄讓子石；（2）著手的黑白標記和實際相反，第一手標成 B 的其實是白棋；（3）勝負欄位不用對調。
- 換算：被標記棋手在 SGF 著手序列中的顏色 `scol = color XOR (hd ≥ 2)`（`aicup_go/games.py` 的 `sgf_color`）。以兩種方法驗證：補上讓子石後能否合法重播；同一棋手的棋風比對（讓子 ≥2 的棋局只有顏色對調後才對得上同一人）。
- **本人方** = 著手顏色等於 `scol` 的手；**對手方** = 另一方。
  - 辨識模型訓練時讀本人方，產生投票時讀對手方（`train.hsl3_identifier.embed --side opp`：`pcol = 1 − scol`，顏色輸入一併對調）。
  - 每盤都檢查「快取第一列的著手顏色 = 預期的一方」（`side_ok`）。
- 讓子 ≥2 共 36,421 盤（3.6%）；讓子 0／1／2／…／9 = 792,610／170,969／15,371／9,887／3,393／3,220／1,221／748／441／2,140。各處的處理：

| 地方 | 處理 |
|---|---|
| 辨識模型（`--nohsl 1`） | 顏色已換算正確，所以讓子 ≥2 也用來訓練；但重播棋盤時沒有補讓子石，這些棋局的棋形／氣數特徵不準 |
| 轉換表、段位先驗、clean val | 只用讓子 0／1 |
| 堆疊訓練題 | 20 萬題中 16.8% 含讓子 ≥2；排除後重訓反而變差（0.7934 → 0.7912），維持原樣 |
| LZ35 特徵 | 資料集的「本人方」是 SGF 標記方；讓子 ≥2 的棋局要把兩方對調。以每方手數逐盤核對：不對調只有 41% 相符，對調後 100% |

## 4. 驗證資料

### 4.1 驗證棋手（`aicup_go/prepare/val_split.py`，種子 20261116）

- 每個段位抽 40 位重度（≥125 盤）＋ 40 位輕度（15–124 盤）棋手，共 800 位；並依官方題型做模擬測試集（id1、id2、rank 題），寫入 `data/proc/val.pkl`（7,843,721 B）。
- 這 800 位驗證棋手定義 clean val（§4.2）；棋手辨識（競賽一）也用同一批棋手建驗證池。

### 4.2 驗證題

- 20 萬題：Phase 3 的 `runs/T2P3/cache/val_questions_200k.npz`（qidx、n、y、fold、pid），每題 5／10／15／20 盤，依棋手分 5 折；所有堆疊都是折外預測。
- clean val：其中屬於 800 位驗證棋手、且所有棋局讓子 ≤1 的題目，共 21,280 題；權重 `w ∝ 0.25·prior_n[r] / (該格棋手數 × 該棋手題數)`，即依「每個段位的 ID 數比例」配段位、每位棋手等權。換棋手抽樣的標準差約 0.0012。

## 5. HumanSL 特徵（向外部模型查詢；只經由 Phase 3 與分身模型）

- 模型：KataGo [Wu2019; KataGo2024; KataGo2026] analysis engine ＋ HumanSL 模型 `b18c384nbt-humanv0.bin.gz`；10 個 `humanSLProfile`：`preaz_10k`、`8k`、`6k`、`4k`、`2k`、`1d`、`3d`、`5d`、`7d`、`9d`；多棋力 profile 的標註作法依 [Kuboki2025]。
- 對手辨識模型不讀 HumanSL（`--nohsl 1`），所以 HumanSL 只在兩處進入本競賽：
  - Phase 3 的每盤 408 維彙總（§8）；
  - 分身搜尋用的 3 個 HSL3 模型（§11）：讀訓練棋局本人方的每手 30 維（每個 profile 3 個數：實際落子的 `log p`，截 [−14, 0]；`log(p / 該 profile 最大機率)`，截 [−14, 2]；一次評估的勝率）。來源是本隊私有資料集的 `humansl10_target/shard0..3`（`external/humansl/download_team_shards.py` 下載、`build_cache.py` 建快取 `runs/HSL3/cache/shard{0..3}_*`；每個 shard 的 `_x` 1.68–1.82 GB）；這些 shard 也含棋力測試棋局，由 `train/twin_prior/trank_cache.py` 抽出成 `runs/HSL3/cache/trank_*`。
- shard 的排法（各 shard 的 `config.json`，並和快取核對過）：選取 = strength_predict 前處理順序的全部 1,010,000 盤（訓練棋局 0–999,999 與我們的 `data/proc` 順序相同；棋力測試第 i 盤 = 1,000,000 + i，i 是 `test.pkl` 的棋局編號），每 32 盤一個 chunk，chunk 編號 mod 4 = shard 編號；設定：10 個 profile、1 visit、原始 policy、日本規則、貼目 6.5、輪走方勝率、上下鏡像棋盤；標註「SGF 標記的那一方」的所有手，讓子 ≥2 的棋局也標（不擺讓子石）；`shard0` 另外重複收了 20,096 盤。
- 寫出這些 shard 的原程式不在我們的備份裡。`external/humansl/regenerate_team_shards.sh` 用同一組設定（`annotate.py --side label`）從官方資料重新產生，輸出和本隊資料集同樣的檔案排法；在 20 盤訓練棋局（含 4 盤讓子 ≥2）與 6 盤棋力測試棋局上和存檔快取比對：每盤標註的手完全相同，30 維特徵最大絕對差 0.039（`log` 值）／0.0024（勝率），屬於 FP16 誤差。指令與時間見 [external/README.md](../external/README.md#從官方資料重新產生本隊資料集的特徵不下載)。

## 6. 局部棋形與戰術碼（`aicup_go/shapes.py`、`prepare/shape_codes.py`，numba 重播）

對每盤每一手（兩方都算），在落子**之前**的盤面上，以落子方為準（0 空、1 己、2 敵、3 盤外）：

| 欄位 | 內容 |
|---|---|
| `pat3` | 3×3 八鄰點的編碼，8 種對稱合併後的密集編號 |
| `pat12` | 半徑 2 的 12 點菱形，乘法雜湊到 8,192 桶 |
| `pat24` | 5×5（24 點）雜湊到 16,384 桶（只有第 2 級棋形用，最終版沒用） |
| `tact` | 落子後：該塊氣數 min(氣, 4) − 1（2 位元）、提子數 min(提, 3)（2 位元）、是否叫吃對方、是否接上既有的塊 |

- 輸出 `runs/HSL3/extra_train.npz`（1,553,259,292 B）、`extra_test.npz`（176,971,491 B）。
- 每個 token 再加上：和對手上一手、自己上一手的位移 (dy, dx)（37×37 類＋「無」）、對手上一手的 `tact`（`train/hsl3_identifier/data.py` 的 `row_feats`）。

## 7. LZ35 每盤特徵（`external/leelazero/build_lz_features.py`）

- 來源：本隊私有資料集 `features/v2_f35.parquet`、`v2_f35_opponent.parquet`（35 個 Leela Zero [LeelaZero] teacher 網路 × 23 個統計 = 805 維，每盤每方一列，101 萬列 = 100 萬訓練＋1 萬棋力測試），以及 v13 套件中的 `test_base35_joint1610.npz`（pool-2 的 14,200 盤，兩方各 805 維；本競賽不用這些列，沒有這個檔時它們是 0）。重現與重新訓練預設只用算好的統計，不執行這些網路。
- 產生方式（[external/strength_predict/](../external/strength_predict/README.md)，本隊程式庫的 `strength_predict` 套件）：`prep`（官方 CSV → 1,010,000 盤的著手與 `games_meta.parquet`）→ `annotate --set base35`（對目標方每一手，在落子前的局面算 35 個網路的實際落子機率、最大機率、勝率；FP32）→ `aggregate --teachers-set f35`（每盤 23 個統計；公式見 [features.md](../external/strength_predict/docs/features.md)）。`v2_f35_opponent` 是同一種標注用在另一個顏色上（原檔 1,010,000 盤的 `nply` 100% 等於另一個顏色的手數；寫出它的腳本不在備份裡，`opponent_cache.py` 依此重建）。
- `external/strength_predict/regenerate.sh` 可從官方資料重新產生 `ext/lz/` 的三個 parquet（要下載 35 個網路、要 GPU）；`prep` 在 390 盤真實資料上和本隊資料集逐位元組相同，標注與聚合沒有在真實權重上驗證（備份裡沒有權重）。
- 處理：讓子 ≥2 兩方對調（§3）；以訓練棋局每 4 盤取 1 盤、兩方合併後的平均與標準差做 z 標準化，NaN（約 1%）補 0，截在 ±6，存 float16：`lz_own.npy`、`lz_opp.npy`（[1e6, 805]，各 1,610,000,128 B）、`lzt_own.npy`、`lzt_opp.npy`（[114,200, 805]）、`lz_stats.npz`。pool-1 的 90,000 盤沒有特徵，全為 0（pool 1 不用 LZ35）。
- 對齊與分布檢查：棋局編號、讓子數、手數、段位逐盤相同；棋力測試 1 萬盤依題號與題內順序對應，手數 100% 相同；pool-2 的 14,200 盤棋局編號一致、本人方手數 100% 相同。棋力測試棋局對訓練棋局的標準化平均差 |SMD| 中位數 0.03–0.04、p90 0.07–0.08。只用這 805 維做線性迴歸預測段位，相關 0.32。
- 用法：讀誰的棋就給誰的特徵（辨識模型訓練讀 `lz_own`，認對手時讀 `lz_opp`／`lzt_opp`）。

## 8. Phase 3 的特徵（只用其輸出）

- 每盤本人方 HumanSL 10 個 profile 的彙總 408 維（`train/rank_phase3/phase3_humansl/p3_download_and_agg.py`）：依 profile 的實際落子機率平均、`log p` 平均與標準差、`log(p/max)` 平均、「實際落子是不是該 profile 的第一選擇」的比例（`top1`）、開局／中盤／官子（≤60、61–150、≥151 手）分段平均、勝率與其變化、對 profile 的 softmax（多個溫度下的期望 profile、標準差與熵）、斜率／曲率等。
- 另含 LZ35、SE（74 維）、m45 與對手方特徵（產生程式都在 [external/strength_predict/](../external/strength_predict/README.md)：m45 = 35 + 額外 10 個 Leela Zero teacher，只有 snapshot 的 356,912 盤——每段位前 34,720／34,688 盤訓練棋局＋全部棋力測試棋局，和 Phase 3 的 `has_m45.npy` 逐盤相同；SE = Strength Estimator [Chen2025SE] `se_go.pt` 對每個局面的分數再彙總成 74 維；各檔的產生程式總表見 [upstream.md](upstream.md)）；並做了 Rank D 覆蓋率均化（只在訓練折把 D 段的 HumanSL 覆蓋率降到 75%）與 2,496 盤測試棋局的 KataGo 補標（32 盤對齊檢查：著手 100% 相符、408 維相關 0.99999973）。

## 9. 對手身分投票

- 每個辨識模型對每盤棋輸出前 30 名候選棋手與機率（`--classes 30`），存成投票檔（`games`、`cls_arg`、`cls_p`、`cls_players`）。
- 投票轉成特徵的步驟（溫度校準、去掉本人、段位質量、轉換表、每盤似然、每題 83 個特徵）見 [task2_method.md §5](task2_method.md#5-投票特徵每題)。

## 10. 偽標籤（vw 家族）

- `train/rank_identifier_votes/pseudo_labels.py`：對每盤訓練棋局，取 vn、vm、vp 三個家族「沒看過這盤」的 fold 模型對**對手方**的投票，去掉本人後平均；第一名平均機率 ≥ 0.5 的有 231,429 盤（同樣作法在本人方的準確率 93.5%；門檻 0.3 有 357,168 盤、84%）。
- 訓練第 k 份模型時，加入其他 4 份對手方的偽標籤棋局（每份約 18.5 萬盤），顏色輸入對調、段位頭目標用偽標籤棋手的段位；第 k 份的棋局兩方都不進訓練 [Lee2013]。

## 11. 分身（twin）資料

- 訓練 ID 是帳號的分段：每個 ID 的棋局數中位數 51、平均 125；同帳號分段的棋風幾乎相同，段位 72–79% 相同。
- `train/twin_prior/twin_search.py`：3 個競賽一模型對所有訓練棋局本人方的嵌入（各模型區塊置中、L2 正規化後串接），建每個 ID 的質心；對 20 萬驗證題（本人 ID 遮掉）與 800 題測試題，各取最相似的 50 個 ID（`runs/T2X/twin/twin_h3.npz`，29 MB）。

## 12. 主要快取

| 檔案 | 大小 | 用途 |
|---|---|---|
| `data/proc/{moves,offs,meta}`、`test.pkl`、`val.pkl` | 0.44 GB／8 MB／44 MB／53 MB／7.8 MB | 前處理結果 |
| `runs/HSL3/cache/shard{0..3}_{g,off,t,x}.npy` | `_x` 各 1.68–1.82 GB | 訓練棋局 HumanSL（分身模型的輸入） |
| `runs/HSL3/cache/nh_{own,opp}_*`、`nht_opp_*` | 各約 222 MB／25 MB | 不含 HumanSL 的著手列（辨識模型） |
| `runs/HSL3/extra_{train,test}.npz` | 1.55 GB／177 MB | 棋形與戰術碼 |
| `runs/HSL3/cache/lz_*.npy`、`lzt_*.npy` | 各 1.61 GB／184 MB | LZ35 |
| `runs/T2X/<fam>_{train,ownchk,test}_f*.npz` | 每個家族 0.87–2.32 GB | 投票 |
| `runs/T2X/pseudo_nmp.npz` | 28 MB | 偽標籤 |
| `runs/T2X/twin/twin_h3.npz` | 29 MB | 分身 |
| `runs/T2TAB/feat_{vuwx,vnmp}.npz` | 115 MB（200,000 × 143） | TabICL 輸入 |

## 13. 資料的刪減、更正、增補

- 刪減：轉換表、先驗、clean val 排除讓子 ≥2；辨識模型每個類別至少 3 盤。
- 更正：讓子 ≥2 棋局的顏色換算（`sgf_color`）；LZ35 特徵兩方對調。
- 增補：LZ35 每盤特徵；對手方偽標籤（約 18.5 萬盤／fold）；Phase 3 的 2,496 盤測試棋局 KataGo 補標；訓練時每盤隨機遮掉 10% 的手。
- 沒做：棋盤對稱增強、補讓子石重播（缺讓子石只影響 3.6% 的訓練棋局）。
