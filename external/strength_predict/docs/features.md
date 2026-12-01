# 特徵字典

本文件是特徵定義**唯一**的來源：公式只寫在這裡，其他文件和 AGENTS.md 都連過來，不重抄。每一條都和下列程式核對過，程式改了就要同步改這裡：

- `strength_predict/annotate.py`、`strength_predict/lz_policy.py`：逐手標注
- `strength_predict/aggregate.py`：v2 聚合
- `strength_predict/se_score.py`、`strength_predict/se_features.py`、`strength_predict/gofeat.py`：SE

符號說明：

- 一盤棋共 N 手，0-based 第 j 手（j = 0..N−1）的「手數」是 ply = j + 1。
- `boards[k]` 是下完前 k 手後的盤面（k = 0..N），`boards[0]` 是空盤。
- **目標玩家**是題目 / 訓練列的那位玩家，對應 meta 的 `color`：+1 黑、−1 白。
- 只有目標玩家下的手才會被標注；對手的手只出現在盤面歷史裡。

## 1. teacher 逐手標注（`annotate`）

**哪些手、在什麼時點**：取目標玩家下的每一手 j，連 pass 也算（pass 的 action = 361）。輸入是**這手落子之前**的局面 `boards[j]`，加上往前 7 個歷史局面。

**輸入平面**（Leela Zero 排法，18 × 19 × 19）：

- 平面 h（h = 0..7）：`boards[j−h]` 中目標玩家的棋子。
- 平面 8 + h：`boards[j−h]` 中對手的棋子。若 j − h < 0，這兩個平面全為 0。
- 平面 16 / 17：輪黑走 / 輪白走時全為 1，輪走方就是目標玩家。

**輸出**（每手 × 每個 teacher 各一個值，float32）：

| 欄位 | 語意 |
|---|---|
| `actual` = **p** | teacher policy 在實際落子（含 pass）上的機率。policy 是 362 類（361 個點 + pass）的原始 softmax，**沒有遮掉非法點**（已有子、自殺、打劫），溫度 1，沒有搜尋。 |
| `maximum` = **q** | 同一個 softmax 的最大值。最大值可能落在 pass 或非法點上，一定有 q ≥ p。 |
| `value` = **v** | 這手**落子前**、從**目標玩家（輪走方）視角**看的勝率，介於 0 到 1：(1 + tanh(value head)) / 2。v2 格式的權重會在輪白走時改成 1 − v，換成同一個視角。目前註冊的權重裡，v2 的有 extra10 的 `LZ ELF v0`，以及 test_only 的 `LZ17 ELF v2 0.1k`、`LZ ELF v1`，其他都是 v1。 |

另外每一手會存 `gidx`、`move_number`（= ply = j + 1，是整盤的手數，不是目標玩家的第幾手）和 `action`（0..361）。

**精度**：

- base35：FP32，GPU 上關閉 TF32。
- extra10：CUDA FP16 autocast 跑主幹和兩個 head 的線性層，softmax 和 tanh / value 用 FP32 計算（避免 FP16 機率下溢）。
- 兩種精度的輸出都以 float32 存。

**讓子**：`HD[n]` 只記成 meta 的 `hd`。SGF 的 setup stones 不會擺到盤上，重播只依照落子序列，而且要求黑白嚴格交替、由黑先下。

## 2. v2 每盤統計（`aggregate`，每個 teacher 23 個）

**計算前的處理**：

- 每盤棋的逐手資料依 (gidx, move_number) 排序，以 float64 計算。
- p̃ = clip(p, 1e−6, 1)、q̃ = clip(q, 1e−6, 1)，**取 log 前先截斷**；v 不截斷。
- 以下 n = 這盤被標注的目標手數（就是 `nply`），mean_t 表示對這盤的 n 手取平均，m 是 teacher，M 是一起聚合的 teacher 集合。
- std 一律是母體標準差：sqrt(max(mean(x²) − mean(x)², 0))。
- **階段**依 ply 分：p1 是 ply ≤ 60，p2 是 61 ≤ ply ≤ 150，p3 是 ply ≥ 151。某階段沒有目標手時，該值為 **NaN**。
- 輸出存成 float32。

| # | 名稱 | 公式（對 teacher m） | 跨模型 |
|---|---|---|---|
| 1 | `a` | mean_t p̃ | |
| 2 | `la` | mean_t log p̃ | |
| 3 | `las` | std_t log p̃ | |
| 4 | `lr` | mean_t (log p̃ − log q̃) | |
| 5 | `top1` | mean_t 1[p̃ ≥ q̃ − 1e−7]（實際落子是或幾乎是 teacher 的首選） | |
| 6–8 | `la_p1`, `la_p2`, `la_p3` | 各階段內的 mean log p̃（空階段為 NaN） | |
| 9 | `q` | mean_t q̃ | |
| 10 | `lq` | mean_t log q̃ | |
| 11 | `lqs` | std_t log q̃ | |
| 12 | `pn` | mean_t ( p̃_m / Σ_{m'∈M} p̃_{m'} )：**先在每一手對 teacher 正規化，再對整盤平均** | 是 |
| 13 | `qn` | mean_t ( q̃_m / Σ_{m'∈M} q̃_{m'} )，順序同上 | 是 |
| 14 | `v` | mean_t v | |
| 15 | `vs` | std_t v | |
| 16–18 | `v_p1`, `v_p2`, `v_p3` | 各階段內的 mean v（空階段為 NaN） | |
| 19 | `dv` | Σ_{t=2..n} (v_t − v_{t−1}) / max(n − 1, 1) | |
| 20 | `adv` | Σ_{t=2..n} \|v_t − v_{t−1}\| / max(n − 1, 1) | |
| 21 | `vrel` | mean_t ( v_m − mean_{m'∈M} v_{m'} )：先在每一手減掉所有 teacher 的平均，再對整盤平均 | 是 |
| 22 | `sm` | softmax_{m∈M}(la_m)：**先算出整盤的 la，再在每盤對 teacher 做 softmax** | 是 |
| 23 | `smq` | softmax_{m∈M}(lq_m)，順序同上 | 是 |

- **`dv` / `adv` 的意義**：v_t 是目標玩家第 t 個被標注局面（落子前）的勝率。相鄰兩項之間隔著目標玩家自己的一手**和**對手的一手。所以 `dv` / `adv` 是「目標玩家連續兩個被標注局面之間的 value 變化」，**不是同一手落子造成的損失**。
  - 每盤第一手的差值設為 0，跨盤不相減。
  - `dv` 會互相抵銷，等於 (v_n − v_1) / (n − 1)。
  - n = 1 時兩者都是 0，不是 NaN。
- **跨模型特徵**（pn、qn、vrel、sm、smq）的值取決於 M。teacher 集合一變（例如 35 → 45），這 5 × |M| 欄都會改變，其餘 18 個統計量不變（已驗證，見 docs/status.md）。所以換 teacher 集合時必須重跑整個 `aggregate`。
- **欄位**：`gidx`、`nply`，接著依上表順序排 23 個區塊，每個區塊內依 teacher 順序排列，欄名是 `<統計>_<teacher id>`。
  - teacher 順序就是 `assets/teachers.json` 裡 `feature_sets` 的順序：f35 有 35 個，m45 = f35 + extra10。
  - 欄數 = 2 + 23 × |M|：35 teacher 是 807 欄（805 維特徵），45 teacher 是 1037 欄（1035 維）。
- `nply` = 目標手數 = (N + [color 為黑]) // 2，pass 也算。沒有任何目標手的棋局不會出現在標注檔裡，所以也不會出現在特徵檔裡。

## 3. SE 特徵（`se_score` + `se_features`，74 個）

**SE 分數**：

- 對每盤的每個局面 k = 0..N 都算一次（共 N + 1 個），輸入是 `boards[k]` 的 MiniZero 18 平面，由 `gofeat.features_at` 產生。
- 平面 2i / 2i+1 分別是 `boards[k−i]` 中輪走方 / 對手的棋子（i = 0..7，k − i < 0 時為 0），平面 16 / 17 是輪黑 / 輪白。
- **這個交錯排法和 LZ 的不同**。
- 輪走方：k < N 時是第 k 手的下子方；k = N 時取最後一手的對手。
- 輸出是 `se_go.pt(x)['score'][:, 0]`，存成 float16。
- 模型來源和版本見 docs/assets.md。這個分數如何對應 Chen et al. 論文中「狀態 + 落子」的 strength score，本 repo 沒有和上游程式逐項核對。這裡沿用原實驗的慣例：`se[k]` 是下完第 k 手後的局面，視為「評估第 k 手」。

**每盤特徵**：目標手 j = first, first + 2, …（黑方 first = 0，白方 first = 1，j < N）。

- **after_j = se[j + 1]**：目標玩家落子**後**的局面，輪對手走。
- **before_j = se[j]**：目標玩家落子**前**的局面，也就是對手上一手之後；黑方第一手時是空盤。
- ply = j + 1。std 是母體標準差，percentile 用 numpy 預設的線性內插。

| 組 | 欄位 | 數量 | 定義 |
|---|---|---|---|
| after 統計 | `se_mean, se_std, se_min, se_max, se_q10, se_q25, se_q50, se_q75, se_q90` | 9 | 全盤 after 的平均、標準差、最小、最大，以及 10/25/50/75/90 百分位 |
| 階段 | `se_p1, se_p2, se_p3` | 3 | ply ≤ 60、61–150、≥ 151 的 after 平均，空階段為 NaN |
| 10 手窗平均 | `se_w1_10, se_w11_20, …, se_w291_300` | 30 | ply 在 [a, a+9] 內的 after 平均，空窗為 NaN |
| 10 手窗標準差 | `se_ws1_10, …, se_ws291_300` | 30 | 同一窗內的標準差，空窗為 NaN，只有一手時為 0 |
| before | `se_bmean, se_bstd` | 2 | before 的平均與標準差 |

- **超過 300 手**：ply > 300 的目標手不屬於任何 10 手窗，但仍計入 9 個 after 統計、`se_p3` 和 before 統計。
- **空值**：棋局沒有目標手時，整列 74 欄都是 NaN。中盤結束的棋局，後面的窗會是 NaN。LightGBM 直接處理 NaN，不做填補。
- 輸出欄位為 `gidx`（int64）加上 74 個 float32。
