# 模型：外部模型與自行訓練的模型

> 回到 [README](../README.md)。下載方式見 [reproduce.md](reproduce.md)；每個檔案的路徑、大小、sha256 見 `configs/weights_manifest.csv`。授權欄只寫查得到的，查不到的標「待查」或「授權未核驗」（網路核對日期 2026-11-26；KataGo network license、TabICL v2.2.0 LICENSE、GoAIRatings 的授權依 2026-12 的合規檢查補上）。

## 1. 外部模型與軟體

| 名稱 | 版本／檔案 | 來源 | 授權（程式／權重分開） | 實際使用方式 |
|---|---|---|---|---|
| KataGo 引擎 [Wu2019; KataGo2026] | v1.18.2，`katago-v1.18.2-cuda13.2-cudnn9.24.0-linux-x64.zip`（sha256 `f75ad848…bb169`） | https://github.com/lightvector/KataGo/releases/tag/v1.18.2 | 程式：MIT（待逐字核對） | **直接**：Phase 3 以 analysis engine 補標 2,496 盤棋力測試棋局（`train/rank_phase3/run_phase3.sh` 下載並核對 sha256）；`TEAM_FEATURES=generate` 時也用來重新產生 HumanSL shard |
| KataGo HumanSL 模型 [KataGo2024] | `b18c384nbt-humanv0.bin.gz`（99,066,230 B，sha256 `637746e4…4ab5`），隨 KataGo v1.15.0 發布 | https://github.com/lightvector/KataGo/releases/tag/v1.15.0 | 權重：KataGo network license（https://katagotraining.org/network_license/） | **直接**：Phase 3 補標（10 個 `humanSLProfile`，每手 1 visit、取 policy 與勝率）。**間接**：訓練棋局的 HumanSL shard 是本隊資料集裡已算好的存檔特徵，經 Phase 3 的 408 維彙總與分身搜尋的 3 個 HSL3 模型進入最終版 |
| Leela Zero 網路：base35（「LZ35」，35 個 teacher） [LeelaZero] | 35 個網路，名稱、網路 hash 與 `.gz` sha256 見 `external/strength_predict/assets/teachers.json` | 網路：https://zero.sjeng.org/ ；分組與名稱：GoAIRatings | 程式（Leela Zero）：GPL-3.0-or-later；權重：**授權未核驗** | **間接**：只用本隊資料集中算好的每盤統計（35 × 23 = 805 維／方；`v2_f35`、`v2_f35_opponent`）→ vu／vw／vx 家族與 Phase 3。重新產生時由 `strength_predict/lz_policy.py`（PyTorch 重寫的前向計算）直接執行 |
| Leela Zero 網路：m45 另加的 10 個（extra10） [LeelaZero] | `LZ 098`、`LZ 111`、`LZ 122`、`LZ 127`、`LZ 143`、`LZ bjiyxo 15b-195-184k quantized`、`LZ ELF v0`、`LZ 206`、`LZ17 234`、`LZ17 263`（hash 與 sha256 見 `teachers.json`；FP16 autocast） | 同上 | 同上：權重**授權未核驗** | **間接**：只經 Phase 3 讀本隊資料集的 `v2_m45_snapshot.parquet`（取出額外 10 個 teacher 的 230 欄，356,912 盤） |
| GoAIRatings | 排行榜的分組與名稱（引用在 `teachers.json`） | https://github.com/breakwa11/GoAIRatings | MIT | 只引用分組與名稱的短表列，用來挑選 45 個 teacher；不執行任何程式 |
| Strength Estimator（SE，`se_go.pt`） [Chen2025SE] | `se_go.pt`（97,033,576 B，sha256 `95fc2951…418126`），取自 `go.tar.gz` | https://rlg.iis.sinica.edu.tw/papers/strength-estimator/ | 權重：**授權未核驗**（下載頁沒有寫授權；2026-11-13 查） | **間接**：只透過 Phase 3 讀本隊資料集的 `se.parquet`（74 維）。重新產生時由 `se_score.py` 直接執行 |
| HumanSL 多棋力標註作法 [Kuboki2025] | — | 論文 | — | 訓練 shard 的「多個棋力 profile」標註作法依此（方法引用） |
| TabICL [Qu2025; Qu2026] | 套件 tabicl 2.2.0；checkpoint `tabicl-classifier-v2-20260212.ckpt`（110 MB，sha256 `bdc7dbd5…4ed0`），HF `jingang/TabICL` snapshot `4dcd344e…` | https://github.com/soda-inria/tabicl ；https://huggingface.co/jingang/TabICL | 程式：BSD-3-Clause（https://github.com/soda-inria/tabicl/blob/v2.2.0/LICENSE）；checkpoint：HF 模型頁標 BSD-3-Clause | **直接**：競賽二堆疊層的 in-context 分類器，17 個成員；不訓練、不微調 |
| 競賽一的 3 個 HSL3 模型 `m10_rw05`、`m4_s3L224`、`m13_s21` | 本隊在競賽一（棋手辨識，repo `aicup2026-go-player-identification`）訓練的 AdamW HSL3 checkpoint | 本隊；放在 Hugging Face `StrengthPredict/aicup2026-go-models` 的 `task2/runs/HSL3/out/`（`--set task2_models`；sha256 在 `configs/sha256/task2_models.sha256`） | 本隊自有權重；因為用本隊私有 HumanSL 特徵訓練，限競賽用途、不公開（manifest `distributable` = `no`） | **直接**：分身搜尋時嵌入訓練棋局與棋力測試棋局（`train/twin_prior/`）；本競賽沒有重新訓練（推定的訓練指令見 [upstream.md §4](upstream.md#4-分身先驗步驟-10)） |
| Muon 最佳化器 [Jordan2024] | 自行重寫（`train/hsl3_identifier/muon.py`），沒有複製原始碼 | https://kellerjordan.github.io/posts/muon/ | 方法引用 | 辨識模型 Transformer 區塊的二維矩陣 |
| LightGBM [Ke2017] | 4.7.0（Phase 3 用 4.6.0） | PyPI | MIT（待逐字核對） | 競賽二 14 個堆疊；Phase 3 家族 B |
| XGBoost [Chen2016]、CatBoost [Prokhorenkova2018] | xgboost 3.4.1、catboost 1.2.10 | PyPI | Apache-2.0（待逐字核對） | 只在 Phase 3（家族 D、C） |
| PyTorch [Paszke2019] | 2.14.1+cu130（筆電）、2.14.1+cu132（租用機） | PyPI／download.pytorch.org | BSD-3-Clause（待逐字核對） | 所有神經網路 |
| NumPy、pandas、scikit-learn、Numba [Harris2020; McKinney2010; Pedregosa2011; Lam2015] | 見 `requirements.txt` | PyPI | 各自的開源授權 | 資料處理、棋盤重播（numba）、評估 |

- 「直接」= 本 repo 的程式在重現或重新訓練時會下載並執行；「間接」= 最終版只讀本隊資料集裡已算好的存檔特徵，比賽流程沒有直接執行該模型。
- 第三方權重（KataGo HumanSL、Leela Zero、SE）repo 都只放下載網址與 sha256（`configs/weights_source.json`、`train/rank_phase3/run_phase3.sh`、`external/strength_predict/assets/`），不轉存。
- `external/strength_predict/strength_predict/lz_policy.py` 依 Leela Zero `src/Network.cpp`（GPL-3.0-or-later）的權重格式與前向計算重寫，授權全文在 `external/strength_predict/third_party/licenses/GPL-3.0-or-later.txt`；細節與 `third_party/README.md` 的補充見 [external/strength_predict/README.md](../external/strength_predict/README.md#第三方授權補充2026-12)。本 repo 沒有根目錄 LICENSE（需由權利人決定）。
- 本隊私有資料集（HumanSL shard、LZ35、SE、m45 特徵、45 個 teacher 權重、`se_go.pt`）限競賽用途、不可公開或轉傳；由它衍生的快取與模型也比照辦理（manifest 的 `distributable` 欄）。

## 2. 自行訓練的模型

### 2.1 對手辨識模型（identifier）

| 家族 | fold 模型數 | 進最終版 | 權重保留 | 訓練機器 |
|---|---|---|---|---|
| va | 2 | 是（`vabc*`、`vabcde*` 堆疊） | 有 | RTX 5060 Laptop |
| vb | 3 | 是 | `idb_f0` 沒有保留 | Colab L4、RTX 5060 Laptop |
| vc | 3 | 是 | `idc_f0`、`idc_f1` 沒有保留 | Colab L4、RTX 5060 Laptop |
| vd、ve | 各 3 | 是（只在 s7） | 全部沒有保留 | Colab L4 與另一台 GPU 機器（待查） |
| vn、vm | 各 3 | 是（N7） | 有 | 租用 RTX 4090、Colab L4 |
| vp | 5 | 是（N7） | 有 | 租用 RTX 4090 |
| vu、vw、vx | 各 5 | 是（L7） | 有 | 租用 RTX 4090 |
| vo、vq、vs | 3、5、5 | 否（ALL+ 組合未勝出） | 有（未上傳 Hugging Face） | Colab L4、租用 RTX 4090 |

- 進最終版的家族共 11 個、40 個 fold 模型；其中 31 個權重有保留並放在 Hugging Face（`configs/task2_identifiers.json` 的 `weights_kept`）。
- 每個 fold 1.9–3.4 小時（RTX 4090）；GPU 峰值約 0.7–3.8 GB。

### 2.2 分身搜尋用的 HSL3 模型（沿用棋手辨識的模型）

- 3 個 AdamW HSL3 模型 `m10_rw05`、`m4_s3L224`、`m13_s21`：棋手辨識（競賽一）時期訓練的 AdamW 家族成員（讀 HumanSL 每手特徵，11/21–11/23；該家族的訓練機器為 RTX 5060 Laptop 8 GB、Colab L4 與另一台 GPU 機器，這 3 個模型各自的機器：待查）。本競賽沒有重新訓練，只用來嵌入訓練棋局與棋力測試棋局（`train/twin_prior/`）。權重放在 Hugging Face 的 `task2_models` 集合；每個 checkpoint 約 110–115 MB。

### 2.3 堆疊、TabICL 與 Phase 3

- 14 個 LightGBM 堆疊（每個約 22 MB 的 OOF／測試機率），租用機 CPU，每個 592–1,689 秒。
- 17 個 TabICL 成員（不訓練，只用預訓練 checkpoint 做 in-context 推論），RTX 4090 上 48k context 約 13–22 分鐘、96k 約 19–55 分鐘。
- Phase 3 的 4 個家族在 Colab L4 重跑：set attention s0 1,521 s、s1 1,422 s、LightGBM 7,630 s（CPU）、XGBoost 3,288 s、CatBoost 1,641 s、融合 368 s。

## 3. Hugging Face 上的檔案

- 私有 model repo `StrengthPredict/aicup2026-go-models`（需被授予讀取權限；兩個競賽共用，本競賽的檔案在 `task2/` 底下，其下與 `AICUP_GO_ROOT` 的結構相同）；repo 內路徑 = `configs/weights_manifest.csv` 的 `hf_path` 欄（共 101 列）。
- 集合（`scripts/download_weights.py --set`）：

| 集合 | 檔案數 | 大小（約） | 內容 |
|---|---|---|---|
| `task2_reproduce` | 67 | 0.74 GiB | 28 個堆疊 OOF／測試機率、34 個 TabICL 成員檔、Phase 3、`twin_h3.npz`、驗證棋手清單 `m9_nohsl.npz` 等 |
| `task2_models` | 34 | 5.26 GiB | 31 個對手辨識 fold 模型 ＋ 3 個分身模型 |

- 所有列的 `distributable` 都不是 `yes`（由本隊私有特徵或官方資料衍生），下載時要加 `--include-restricted`。

## 4. 沒有保留的權重（對重現的影響）

| 缺的權重 | 影響 |
|---|---|
| `idb_f0`、`idc_f0`、`idc_f1`、`idd_*`、`ide_*` | 投票檔都在，重現最終檔不受影響；無法重新產生這些投票 |
