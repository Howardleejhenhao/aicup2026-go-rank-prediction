# 競賽二（棋力預測）：方法、架構與流程

> 回到 [README](../README.md)。資料前處理見 [data_processing.md](data_processing.md)，實驗與版本見 [experiments.md](experiments.md)，模型清單見 [models.md](models.md)。
> 方括號內是引用鍵，完整書目見 [references.md](references.md)。

## 1. 任務與評分

- 800 題（public、private 各 400），每題是同一位棋手的 5、10、15 或 20 盤棋，預測 10 級段位之一（D、C、B、A、1D–6D）。
- 評分：猜對 1 分、差一級 e^−1、其他 0 分。
- 解碼：選「期望分數最高」的段位，`E[r] = P(r) + e^−1·(P(r−1) + P(r+1))`（`aicup_go/official.py` 的 `decode_rank`）。

## 2. 核心想法：認出對手是誰

- 每盤訓練棋局只標註一方，但對手約九成也是訓練集裡有段位的 ID。測試題的棋手不在訓練集，但他們的對手多半在。
- 所以訓練「棋手辨識模型」去認每盤棋的**對手**是哪一位訓練棋手，查出對手的已知段位，再經轉換表推回本人段位。
- 同一批題目上：只看本人方 HumanSL 0.6279、只看對手方 HumanSL 0.6687、只用對手身分投票 0.7107。

## 3. 整體架構

最終上傳檔 `submission_rank_bag14_tabfam2_half.csv`（sha256 `be2644fd534f0fad73a938a0611e226debb1c74cd3601c32ce44726745421187`；公榜 0.8149880，上傳當時第 8 名／175；私榜 0.7778638，第 8 名／175）。

```mermaid
flowchart TD
  A["official data<br/>1,000,000 train games, 800 test questions"] --> B["aicup_go.prepare<br/>data/proc, shape codes, move-only caches nh_own / nh_opp / nht_opp"]
  A --> L["LZ35 per-game 805-d, per side"]
  B --> I["A: 11 opponent-identifier families, 40 fold models<br/>va..ve AdamW, vn vm vp Muon, vu vw vx Muon + LZ35"]
  L --> I
  I --> V["top-30 votes on the OPPONENT side<br/>train games: unseen fold only; test: fold mean"]
  P["B: Phase 3 model<br/>HumanSL10 408-d + LZ35 + SE + m45, 4 families"] --> S
  V --> S["C: 14 LightGBM stacks<br/>L7 on vu vw vx, N7 on vn vm vp"]
  V --> T["C': 17 TabICL members on the s3 features<br/>tabfam2_vuwx 9, tabfam2_vnmp 8"]
  S --> M["D: 28 bases, equal weight<br/>L7 + N7 + 7 x each TabICL family"]
  T --> M
  M --> R["x rank prior ^ 0.5"]
  R --> W["twin kernel, z >= 0.7"]
  W --> O["expected-score decoding<br/>800 rows question_id, pred_rank"]
```

文字版：

```
official data (1,000,000 train games, 800 test questions)
  |
  +--> aicup_go.prepare: data/proc/*, shape codes, nh_own / nh_opp / nht_opp (moves only)
  +--> external.leelazero: LZ35 805-d per game and side
  |
  +--> [A] opponent identifiers: 11 families (va..ve AdamW; vn vm vp Muon;
  |        vu vw vx Muon + LZ35), each split into 2/3/5 game folds;
  |        fold k trains on own-side moves outside fold k, then names the
  |        OPPONENT of every game in fold k (top-30 players + probs)
  |
  +--> [B] Phase 3: HumanSL10 408-d + LZ35 + SE + m45 + opponent features,
  |        4 families -> OOF log-probs on 200k validation questions (5 player folds)
  v
[C]  14 LightGBM stacks (vote features + Phase 3 log-probs)
     L7 = 7 recipes on {vu,vw,vx}(+AdamW)   N7 = same on {vn,vm,vp}(+AdamW)
[C'] 17 TabICL members on the s3 features -> tabfam2_vuwx (9), tabfam2_vnmp (8)
  |
  v
[D]  28 bases, equal weight: L7 + N7 + 7 x tabfam2_vuwx + 7 x tabfam2_vnmp
     (TabICL = half) -> x rank prior^0.5 -> twin kernel (z >= 0.7)
  |
  v
expected-score decoding -> 800 rows question_id,pred_rank
```

## 4. 對手辨識模型（identifier）

程式：`train/rank_identifier_votes/run_family.py`（逐 fold 訓練＋投票）、`train/hsl3_identifier/`（模型）；設定 `configs/task2_identifiers.json`。

### 4.1 架構

- 與競賽一相同的 HSL3 Transformer，但 `--nohsl 1`：不讀 HumanSL（對手方大多沒有標註），只讀落子、手數、3×3 棋形、半徑 2 棋形雜湊、戰術碼、位移、顏色、讓子。
- 類別 = 所有有標註的訓練棋手（`--all_players 1`），每類至少 3 盤；cosine-softmax（尺度 24）＋ 0.2 × 段位交叉熵。
- LZ35 家族（vu、vw、vx）另把下棋那一方的 LZ35 805 維經兩層 MLP（最後一層初始化為 0）加到每個 token；384 維模型參數從 1,519 萬增加到 1,565 萬。

### 4.2 game fold 交叉擬合（防洩漏）

- 棋局依 `(gid · 2654435761 mod 2^32) >> 7 mod nfold` 分成 2、3 或 5 份（與種子無關；`aicup_go.games.game_fold`）。第 k 份的模型只用其他份的本人方著手訓練，然後輸出三種投票檔（前 30 名候選棋手與機率）：
  - `<fam>_train_f<k>.npz`：第 k 份訓練棋局的**對手方**（這個模型從沒看過這些棋局）；
  - `<fam>_ownchk_f<k>.npz`：第 k 份的本人方（答案已知），用來校準溫度；
  - `<fam>_test_f<k>.npz`：所有測試棋局的對手方；測試時同一家族的所有 fold 模型取平均。

### 4.3 家族與參數

| 家族 | 寬×層 | 頭數／嵌入 | L | epoch | 最佳化 | fold | 其他 |
|---|---|---|---|---|---|---|---|
| va | 128×4 | 4／128 | 120 | 24 | AdamW | 2 | — |
| vb | 256×6 | 8／256 | 160 | 20 | AdamW | 3 | — |
| vc | 384×6 | 8／256 | 192 | 16 | AdamW | 3 | seed 7 |
| vd | 512×6 | 8／256 | 192 | 16 | AdamW | 3 | seed 11 |
| ve | 384×6 | 8／256 | 256 | 16 | AdamW | 3 | seed 23 |
| vn、vm | 384×6 | 8／256 | 192 | 16 | Muon lr 0.02 | 3 | seed 8、7 |
| vp | 384×6 | 8／256 | 192 | 16 | Muon lr 0.02 | 5 | seed 12 |
| vu | 同 vp | | | | | 5 | ＋LZ35，seed 12 |
| vw | 同 vp | | | | | 5 | ＋LZ35＋偽標籤（`--pseudo_min 0.5`），seed 17 |
| vx | 同 vp | | | | | 5 | ＋LZ35，seed 19 |

- 留出棋局（本人方）第一名正確率（7,984 類，5 份平均）：vp 0.4592、vs（偽標籤）0.4772、vu（LZ35）0.4865；AdamW 家族 0.37–0.41，Muon 3 份版 0.438。

## 5. 投票特徵（每題）

程式：`train/rank_stack_lgbm/vote_features.py`。

1. **溫度校準**：用 ownchk 檔（答案已知）在 τ ∈ [0.8, 2.0]（步長 0.05）上最小化負對數似然；前 30 名以外的機率視為平均分給其他類別。
2. **去掉自己**：訓練棋局的對手不可能是被標記棋手本人，前 30 名中等於本人的機率設為 0 並重排。
3. **對手段位質量 M**：前 30 名候選對手的機率按其已知段位累加成 10 維；另記錄名單內質量 kn、第 1 名機率 t1p、第 1 名的段位 t1r。
4. **轉換表** P(對手段位 j | 本人段位 r, 讓子類別, 本人顏色)：只用讓子 0／1、第 1 名機率 > 0.5 的棋局估計，向同讓子／顏色的「段位差」核平滑（權重 20）。
5. **每盤似然** `L_g(r) = Σ_j M_j · P(j | r) + (1 − kn)·0.1`。
6. **每題特徵**：盤數／20、顏色、讓 1 子比例、手數平均與標準差；依讓子類別分開的平均段位質量、有把握（t1p > 0.5）的第 1 名段位直方圖與比例；naive Bayes 對數似然 Σ_g log L_g、其後驗、平均對數似然、argmax、期望段位、kn 平均、t1p 平均、t1p > 0.5 與 > 0.9 的比例。s3 特徵檔共 143 欄，其中 83 欄是投票特徵。

## 6. Phase 3 模型（當成堆疊的輸入）

程式：`train/rank_phase3/`（原樣保留，只改路徑；兩支資源設定修補版在 `patched/`）。

- 內容：本人方 HumanSL10 每盤 408 維統計＋LZ35＋SE（Strength Estimator [Chen2025SE]）＋m45＋對手方特徵；四個家族：A `GoSetAttentionNetV3`（3 層 pre-norm Set Transformer [Lee2019]、5 種池化）、B LightGBM [Ke2017]、C GPU CatBoost [Prokhorenkova2018]、D GPU XGBoost [Chen2016]；另有對手方家族 `opp_a1`；巢狀 5-fold LOFO 融合。
- 11/21 在 Colab L4 重跑（為了輸出各家族的折外機率）；`metrics_v3.json` 的分數和原版相同，All 200k LOFO = 0.70988。
- 堆疊取 6 組折外機率的 `log(P + 1e-4)`：famA、famB、famC、famD、final、opp_a1。題目集合 = `runs/T2P3/cache/val_questions_200k.npz` 的 20 萬題與其依棋手分組的 5 折。

## 7. LightGBM 堆疊（14 個）

程式：`train/rank_stack_lgbm/stack.py`；設定 `configs/task2_stacks.json`。

- 每個堆疊：
  - `P_stack`：LightGBM 吃「投票特徵＋Phase 3 對數機率」；800 棵樹、lr 0.03、31 葉、subsample 0.8、colsample 0.5、min_child_samples 40、reg_lambda 2.0；各段位等權重的樣本權重；依棋手分組 5 折產生折外預測。
  - `P_blend`：「只用投票」的 LightGBM 折外機率，和 Phase 3 final 做對數線性混合（權重 w 在 0–2、步長 0.1 上選）。
  - 輸出 = 0.5·(P_stack + P_blend)。
- 四種配方：`s3`（各家族投票先平均）、`s5`（各家族分開成特徵，`--per-family`）、`s8`（再加對手段位頭特徵，`--rank-head`）、`s7`（`s3` 再加入 vd、ve）。
- L7 = `s3_vuwx, s5_vuwx_g, s8_vuwx_rlp, s3_vabcuwx, s5_vabcuwx_g, s7_vabcdeuwx, s8_vabcuwx_rlp`；N7 = 同樣 7 個配方換成 vn、vm、vp。
- 範例：`s3_vuwx` stack OOF 0.7925。

## 8. TabICL 成員（17 個）

程式：`train/rank_stack_lgbm/export_features.py`（特徵）、`train/rank_tabicl/member.py`（成員）；設定 `configs/task2_tabicl.json`。

- 套件 tabicl 2.2.0、checkpoint `tabicl-classifier-v2-20260212.ckpt`（TabICLv2 [Qu2026]；初版方法 [Qu2025]），`n_estimators=8`；不訓練、不微調，以「依類別平衡抽樣的訓練題」當 context（48,000 或 96,000 題），在和 `s3` 完全相同的 143 欄特徵與 5 折上預測。
- 家族：`tabfam2_vuwx` = 5 個 48k ＋ 4 個 96k 成員；`tabfam2_vnmp` = 4 個 48k ＋ 4 個 96k；成員等權平均（`inference/task2/tab_families.py`）。組成是事先寫定的「約 17:00 前跑完的所有成員，等權、不挑選」。
- 堆疊層分數：TabICL 48k OOF 0.7952 對 LightGBM 0.7925，5 折都較高；兩個家族 0.7967／0.7898。
- 微調版（`FinetunedTabICLClassifier`）在第 0 折只多 +0.0011／+0.0001，沒過事先定的 +0.002 門檻，不採用。

## 9. 最終組裝

程式：`inference/task2/assemble_submission.py`；設定 `configs/task2_final.json`。

1. **28 個 base 等權平均**：L7、N7，加上 `tabfam2_vuwx`、`tabfam2_vnmp` 各重複 7 次（TabICL 合計佔一半）。
2. **段位先驗**：堆疊用各段位等權訓練，但測試集的段位比例接近「每個段位的 ID 數比例」；對 n = 5／10／15／20，先驗 = 「至少有 n 盤同色、讓子 ≤1 棋局的 ID」的段位比例，乘上它的 0.5 次方（`PRIOR_GAMMA=0.5`）。EM／BBSE 估計的測試先驗與 ID 比例一致 [Saerens2002; Lipton2018]。
3. **分身（twin）核**：訓練集的 ID 是帳號的分段，同帳號分段的段位 72–79% 相同。用 3 個競賽一 AdamW HSL3 模型（`m10_rw05`、`m4_s3L224`、`m13_s21`）的本人方嵌入建每個 ID 的質心（各模型區塊置中、L2 正規化後串接），找題目最相似的其他 ID（`train/twin_prior/twin_search.py` → `twin_h3.npz`）。相似度依 n 正規化成 z（0 = 典型的「最像的別人」、1 = 典型的「同一人」）；`log P(y) += Σ_{j≤topk} w(z_j)·min(|y − label_j|, 3)·log a`，`w = scale·clip((z − 0.7)/(1 − 0.7), 0, cap)`。
4. **參數**：(topk, th, scale, a, cap) 的 120 組網格（topk 5 種 × scale 4 × a 3 × cap 2，th 固定 0.7）在 clean val 上以 5 個棋手 fold 巢狀估計；最後套到測試題的是「全部 clean val 上最佳」的 (5, 0.7, 1.0, 0.5, 1.0)——這是網格挑選，clean val 分數因此略偏樂觀。
5. **解碼**：期望分數最高的段位。和 s3 相比改了 18 題（public 那一半 10 題）。

## 10. 最終設定與分數

| 項目 | 值 |
|---|---|
| 最終檔 | `submission_rank_bag14_tabfam2_half.csv`，sha256 `be2644fd534f0fad73a938a0611e226debb1c74cd3601c32ce44726745421187` |
| 公榜 | 0.8149880（11/24 18:54 首傳；22:48 重傳同一檔），第 8 名／175 |
| 私榜 | 0.7778638（第 8 名／175） |
| 驗證（clean val） | cv 0.8096012；分身修正前 base 0.8071977 |
| 從存檔逐位元組重現 | `scripts/reproduce.sh`，CPU 約 20 秒、< 1 GB（見 [reproduce.md](reproduce.md)） |

## 11. 已知限制

- 舊 AdamW 家族部分 fold 權重沒有保留（`idb_f0`、`idc_f0`、`idc_f1`、`idd_*`、`ide_*`），只剩投票檔（不影響逐位元組重現）。
- 租用機器的 Python 環境沒有備份，版本只來自執行紀錄（`requirements.txt` 開頭註解）。
- 幾個指令只能由 log 推定（部分特徵檔參數、`tab_*_s0`、`pseudo_nmp.npz` 參數等）。
- Phase 3 的輸入是本隊私有資料集（限競賽用途、不可轉傳），repo 只附重跑腳本，無法附資料。
- 已知偏差：堆疊的訓練題每盤每家族只有 1 個沒看過該局的 fold 模型投票，測試題則是同家族所有 fold 模型平均，所以驗證會低估測試。
