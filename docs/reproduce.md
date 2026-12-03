# 重現步驟

> 回到 [README](../README.md)。兩條路：
> (a) **下載權重與中間檔，逐位元組重現上傳檔**（CPU、數十秒，已驗證）；
> (b) **從官方資料完整重新訓練**（GPU、數百 GPU 小時；結果接近但不會逐位元組相同）。
> 所有指令都在 repo 根目錄執行；所有資料、快取、模型與輸出都在 `AICUP_GO_ROOT`。預設 `<repo>/workdir` 在 checkout 裡面（已列入 `.gitignore`）；要讓輸出不落在 repo 內，請把 `AICUP_GO_ROOT` 設到 repo 外（Hugging Face 快取與 Phase 3 的 `T2P3_BASE` 可另外指定，見 README「資料放置」）。
> 腳本在 Linux／WSL2（bash＋GNU coreutils）上驗證。
> 審查者請先看 README 的[審查者入口](../README.md#審查者入口)（權限取得、重要模組的輸入／輸出表、重新訓練的缺口）。

## 0. 共同準備

```bash
git clone https://github.com/Howardleejhenhao/aicup2026-go-rank-prediction.git aicup2026-go-rank-prediction
cd aicup2026-go-rank-prediction
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt                    # 完整環境（訓練用；torch 請裝符合驅動的 CUDA 版）
# 只做 (a) 逐位元組重現時，只需要：
#   pip install numpy==2.3.5 "pandas>=2.3" huggingface_hub
export AICUP_GO_ROOT=$PWD/workdir                  # 可改到任何有足夠空間的位置
```

`scripts/env.sh`（每支腳本都會 `source`）讀的環境變數：

| 變數 | 預設 | 意義 |
|---|---|---|
| `AICUP_GO_ROOT` | `<repo>/workdir` | 資料、快取、模型、輸出的根目錄；結構見 `configs/paths.json` |
| `PY` | `python3` | 使用的 Python 直譯器 |
| `NPROC` | 全部核心 | 多程序步驟的程序數 |

## (a) 下載權重，逐位元組重現

重點：只需要 `task2_reproduce` 的 **67 個檔案**與 CPU；成功時最後一行為
`REPRO_TASK2_OK sha256 be2644fd534f0fad73a938a0611e226debb1c74cd3601c32ce44726745421187`（= 上傳檔 `submission_rank_bag14_tabfam2_half.csv` 的 SHA-256）。不需要官方資料原檔、競賽一的檔案或本隊資料集：兩個競賽共用的測試棋局包 `data/proc/test.pkl` 已在 67 個檔內（重建它需要競賽一的 8 個 `player_identification_*.csv`，見 b.1）。

### a.1 取得 Hugging Face 讀取權限

- 權重與中間檔放在私有 model repo `StrengthPredict/aicup2026-go-models`（`configs/weights_source.json` 的 `hf_repo_id`；兩個競賽共用，本競賽的檔案在 `task2/` 底下），repo 內路徑 = `configs/weights_manifest.csv` 的 `hf_path` 欄。
- 必須先被授予這個私有 repo 的讀取權限（由本隊把審查者的 Hugging Face 帳號加入 `StrengthPredict` 組織，read 即可；GitHub 私有 repo 本身則由 repo 擁有者加為 collaborator），再登入：

```bash
huggingface-cli login            # 或 export HF_TOKEN=...（不要把 token 寫進任何檔案或指令列紀錄）
```

### a.2 下載

```bash
# 先看會下載什麼（不需要權限）
python3 scripts/download_weights.py --set task2_reproduce --include-restricted --dry-run

# 67 個檔案（約 0.74 GiB）
python3 scripts/download_weights.py --set task2_reproduce --include-restricted
```

- 檔案先存到 Hugging Face 快取（`HF_HUB_CACHE`，否則 `$HF_HOME/hub`，否則 `$AICUP_GO_ROOT/.hf_cache`），再以 symlink 放到 `AICUP_GO_ROOT` 下的正確位置；每個檔案都會核對 sha256。
- 預設關閉 Xet 傳輸（`HF_HUB_DISABLE_XET=1`）。
- 所有檔案都由本隊私有特徵或官方資料衍生（manifest 的 `distributable` 不是 `yes`），所以要加 `--include-restricted`。
- 已在 `AICUP_GO_ROOT` 的檔案只核對、不重下載：`python3 scripts/download_weights.py --verify`。

### a.3 重現

```bash
bash scripts/reproduce.sh      # 最後一行：REPRO_TASK2_OK sha256 be2644fd534f0fad73a938a0611e226debb1c74cd3601c32ce44726745421187
```

| 做什麼 | 輸出（相對於 `AICUP_GO_ROOT`） | 時間 |
|---|---|---|
| 核對 67 個輸入的 sha256 → `inference.task2.tab_families`（17 個 TabICL 成員 → 2 個家族）→ `inference.task2.assemble_submission`（28 個 base、先驗、分身核）→ 核對 6 個輸出的 sha256 | `runs/T2S/chk_bag14_tabfam2_half/submission_rank_chk_bag14_tabfam2_half.csv`（= 上傳的 `submission_rank_bag14_tabfam2_half.csv`） | CPU 約 20 秒、< 1 GB |

- 驗證紀錄（2026-11-27）：從 Hugging Face 下載到全新的空目錄後執行，67 個檔案 sha256 全對，上傳檔逐位元組相同（上面的 sha256）。
- `SKIP_INPUT_SHA=1` 可跳過輸入核對（不建議）。驗證棋手清單 `runs/HSL3/out/m9_nohsl.npz` 也在下載集合內；沒有它時可先執行 `python -m inference.task2.val_players_file` 產生同一組 800 位驗證棋手的替代檔，再設 `SKIP_INPUT_SHA=1`。

### a.4 只拿模型權重（推論或檢查用）

```bash
python3 scripts/download_weights.py --set task2_models --include-restricted   # 31 個對手辨識 fold 模型 + 3 個分身模型（約 5.3 GiB）
```

### a.5 測試

```bash
EQ_T2_ROOT=$AICUP_GO_ROOT python3 -m pytest -s -p no:cacheprovider tests/reproduce
```

- 新舊程式的等價測試（`tests/equivalence/`）需要比賽時的參考程式與資料根目錄，環境變數見 `tests/README.md`；2026-11-27 的 19 個測試全部相同。

## (b) 完整重新訓練

### b.1 先決條件

| 需要 | 來源 | 用在 |
|---|---|---|
| 官方訓練集 v1.1 | [AICUP2026Data]；放成 `data/raw/aicup2026_go_training_v1.1.tar.xz` | 步驟 1 |
| 官方測試檔 | 競賽平台下載；三個 zip 放成 `data/tests_raw/id1.zip`、`id2.zip`、`rank.zip`（解開後在 `tests/*.csv`：`player_identification_{test,candidates,test2,candidates2}_{public,private}.csv`、`rank_prediction_test_{public,private}.csv`）；平台上 zip 的原始檔名：待查。**競賽一的 8 個 `player_identification_*.csv` 也必須有**：`test_bundle` 把兩個競賽的測試棋局編進同一個 `test.pkl`，缺一個檔就停止 | 步驟 1 |
| KataGo v1.18.2 與 HumanSL 模型 | 官方 release，`train/rank_phase3/run_phase3.sh` 自動下載並核對 sha256 | 步驟 4（Phase 3） |
| TabICL checkpoint | `pip install tabicl==2.2.0`，第一次執行時自動從 Hugging Face `jingang/TabICL` 下載 | 步驟 9 |
| **本隊私有資料集的讀取權限** | `configs/weights_source.json` 的 `team_dataset`；限競賽用途、不可轉傳。步驟 3、10 沒有權限時可改用 `TEAM_FEATURES=generate`，從官方資料重新產生（[b.5](#b5-從官方資料重新產生本隊資料集的特徵不下載)）；Phase 3 仍需要資料集裡的 `runs/opponent_a1`、`runs/opponent_sel` | 訓練棋局的 HumanSL shard（步驟 10）、LZ35 parquet（步驟 3）、Phase 3 全部輸入（步驟 4） |
| LZ35 檔 | 手動放到 `ext/lz/`：資料集的 `features/v2_f35.parquet`、`features/v2_f35_opponent.parquet`、`cache/games_meta.parquet`，以及 v13 套件的 `test_base35_joint1610.npz`（`build_lz_features.py` 一併讀入；那是棋手辨識 pool-2 測試棋局的 LZ35 向量，限本隊使用；本競賽不用那些列，沒有這個檔也可以）；或依 b.5 重新產生 | 步驟 3 |
| 分身搜尋用的 3 個 HSL3 模型 | `runs/HSL3/out/{m10_rw05,m4_s3L224,m13_s21}.pt`，`--set task2_models` 下載 | 步驟 10 |
| 硬體 | 一張 CUDA GPU（8 GB 即可，每個程序可用 `--vram` 限制）；磁碟：資料與快取數十 GB，Phase 3 另需約 41 GB | — |

### b.2 步驟（`scripts/retrain.sh`）

```bash
GPU=0 bash scripts/retrain.sh                 # 全部：1 2 3 4 5a 6 5b 7 8 9 10 11
GPU=0 bash scripts/retrain.sh 7 8 9 11        # 只跑指定步驟
```

| 步驟 | 內容 | 資源 |
|---|---|---|
| 1 | 解開官方資料 → `data/proc`（`aicup_go.prepare.train_arrays`、`test_bundle`、`val_split`） | CPU |
| 2 | 棋形碼、單方著手快取 `nh_own`／`nh_opp`／`nht_opp` | CPU |
| 3 | LZ35 每盤向量 | CPU；需 `ext/lz/` |
| 4 | Phase 3（`train/rank_phase3/run_phase3.sh`；`T2P3_BASE` 預設 `$AICUP_GO_ROOT/t2p3_work`） | GPU；Colab L4 約 6 小時、約 41 GB 磁碟；需資料集權限 |
| 5a | 辨識家族 va vb vc vd ve vn vm vp（`train.rank_identifier_votes.run_family`，依 `configs/task2_identifiers.json`） | GPU；每 fold 1.9–3.4 小時（RTX 4090） |
| 6 | 由 vn＋vm＋vp 產生偽標籤 `runs/T2X/pseudo_nmp.npz` | CPU |
| 5b | 辨識家族 vu vx vw（LZ35；vw 用偽標籤） | GPU |
| 7 | 14 個 LightGBM 堆疊（`train.rank_stack_lgbm.stack`，依 `configs/task2_stacks.json`；`JOBS` 預設 16） | CPU；每個 10–28 分鐘 |
| 8 | TabICL 輸入特徵 `runs/T2TAB/feat_{vuwx,vnmp}.npz` | CPU |
| 9 | 17 個 TabICL 成員（`train.rank_tabicl.member`，依 `configs/task2_tabicl.json`） | GPU；每個 13–55 分鐘（RTX 4090） |
| 10 | 分身先驗：下載訓練棋局的 HumanSL shard → `runs/HSL3/cache/shard{0..3}`（`external.humansl.download_team_shards`、`build_cache`；`KEEP_PARTS=1` 保留原始 part 檔；需資料集權限）、rank 測試題快取（`train.twin_prior.trank_cache`）、3 個 HSL3 模型的嵌入（需 `runs/HSL3/out/{m10_rw05,m4_s3L224,m13_s21}.pt`，`--set task2_models` 下載）、分身搜尋 | GPU |
| 11 | 最終組裝（`inference.task2.tab_families`、`inference.task2.assemble_submission --tag chk_bag14_tabfam2_half_retrain`） | CPU |

### b.3 重新訓練的結果與限制

- GPU 訓練與多執行緒 LightGBM 都不是逐位元組可重現的，所以重新訓練的上傳檔會接近、但不會和上傳檔逐位元組相同；要比對最終檔，請用 (a)。
- 從零重新訓練目前的缺口（和 README「重新訓練的缺口」同一份清單）：

| 缺口 | 步驟 | 現況 | 替代作法 |
|---|---|---|---|
| Phase 2 的 `runs/opponent_a1`、`runs/opponent_sel`（各 5 折 LightGBM，Phase 3 的輸入）**產生程式不在我們的備份裡** | 4 | 只能從本隊私有資料集下載（需資料集權限） | 下載後照 b.5 的指令接上；或直接用 (a)：Phase 3 的輸出 `oof_probs_v3`、`val_questions_200k` 等已在 67 個檔內 |
| 本隊資料集的其他輸入（HumanSL shard、LZ35、m45、SE） | 3、4、10 | 有產生程式（b.5），數百 GPU 小時；Leela Zero 與 SE 沒有在真實權重上驗證 | 有資料集權限時直接下載 |
| 分身搜尋用的 3 個 HSL3 模型 `m10_rw05`、`m4_s3L224`、`m13_s21`（競賽一訓練） | 10 | 訓練指令是由 checkpoint 內存的參數**推定**的，沒有重跑；例如 `python -m train.hsl3_identifier.train runs/HSL3/out/m10_rw05.npz --shards shard0,shard1,shard2,shard3 --d 256 --layers 6 --heads 8 --emb 256 --L 176 --epochs 18 --rankw 0.5 --seed 9 --save runs/HSL3/out/m10_rw05.pt`（另兩個見 [upstream.md §4](upstream.md#4-分身先驗步驟-10)） | 用 Hugging Face 上的權重（`--set task2_models`） |
| 9 個辨識 checkpoint 沒有保留：`idb_f0`、`idc_f0`、`idc_f1`、`idd_f0..2`、`ide_f0..2` | 5a（→ 7） | 投票檔的 sha256 在 `configs/sha256/task2_votes.sha256`，但投票檔沒有放上 Hugging Face | 依 `configs/task2_identifiers.json` 的相同設定重練（結果不會和比賽時相同）；要比對比賽時的輸出請用 (a)（28 個 base 已固定） |

### b.4 快速測試（smoke test）

在真實資料的小子集上確認每個訓練步驟都跑得通（1–2 epoch、30 棵樹、2,000 列 context；分數沒有意義）：

```bash
PYTHONPATH=$PWD python3 tests/smoke/make_subset.py $AICUP_GO_ROOT <子集目錄> --nq 6000   # 由完整根目錄建子集
SMOKE_T2_SUBSET=<子集目錄> SMOKE_ROOT=<空目錄> VRAM_GB=2.3 bash scripts/smoke_test.sh
```

- 結果：27／27 步驟 PASS（RTX 5060 Laptop，每個 GPU 程序上限 2.3 GB）。
- TabICL 需事先能取得 checkpoint（線上，或 `HF_HOME` 指到已有 `models--jingang--TabICL` 的快取）。

### b.5 從官方資料重新產生本隊資料集的特徵（不下載）

**有本隊資料集的讀取權限時，直接下載算好的檔仍是最快的作法**（`retrain.sh` 的預設）。重新產生需要數百 GPU 小時，而且結果不會和下載的檔逐位元組相同（GPU 浮點誤差），重新訓練的結果因此也只會接近。

```bash
TEAM_FEATURES=generate GPU=0 bash scripts/retrain.sh      # 步驟 3、10 改成重新產生；其他步驟不變
```

| 步驟 | 產生 | 程式 | 需要的第三方權重 | 資源 |
|---|---|---|---|---|
| 3 | `ext/lz/{games_meta,v2_f35,v2_f35_opponent}.parquet` → `runs/HSL3/cache/lz*` | `external/strength_predict/regenerate.sh prep fetch ann agg oppann oppagg place` → `build_lz_features` | 35 個 Leela Zero 網路 base35（zero.sjeng.org；`external/strength_predict/assets/teachers.json`） | GPU＋CPU；原始執行每一方的標注約 45 GB |
| 10 | `ext/strength_predict-artifacts/humansl10_target/shard{0..3}/part_*.npz`（本隊資料集的檔案排法，含棋力測試棋局）→ 快取 `runs/HSL3/cache/shard{0..3}_*`、`trank_*` | `external/humansl/regenerate_team_shards.sh` → `build_cache`、`trank_cache` | KataGo v1.18.2、`b18c384nbt-humanv0.bin.gz`（KataGo 官方 release，sha256 見 `configs/weights_source.json`） | GPU；約 1.1×10⁹ 次評估，推算約 190 L4 小時 |

Phase 3（步驟 4）沒有接上這個開關，因為它的程式保持比賽時的樣子（只改了 `T2P3_BASE`），而且還需要本隊資料集裡的 `runs/opponent_a1`、`runs/opponent_sel`（產生程式不在我們的備份裡）。要讓 Phase 3 讀重新產生的特徵（沒有實際跑過）：

```bash
bash external/strength_predict/regenerate.sh ann10 agg45 se placep3        # m45 snapshot、SE，並把 Phase 3 的輸入放到 $T2P3_BASE/hf/
bash external/humansl/regenerate_team_shards.sh                            # 若步驟 10 還沒跑
B=${T2P3_BASE:-$AICUP_GO_ROOT/t2p3_work}/hf; mkdir -p $B/humansl10_target
for k in 0 1 2 3; do ln -sfn $AICUP_GO_ROOT/ext/strength_predict-artifacts/humansl10_target/shard$k $B/humansl10_target/shard$k; done
hf download StrengthPredict/strength_predict-artifacts --repo-type dataset --include "runs/opponent_a1/*" "runs/opponent_sel/*" --local-dir $B
bash train/rank_phase3/run_phase3.sh
```

- 已有 `features/v2_m45_snapshot.parquet` 時，`p3_download_and_agg.py` 的 Step 1A 不會下載任何核心檔，所以 `runs/opponent_*` 要像上面那樣自己下載。
- Step 1B 仍會列出資料集裡的 shard 檔，名字與大小都相同的檔會略過，其餘會下載；重新產生的 part 檔和資料集用同樣的檔名（32 盤一個 chunk），大小是否相同沒有核對過。
- 每一步的輸入、輸出、指令全文與注意事項：[external/README.md](../external/README.md#從官方資料重新產生本隊資料集的特徵不下載)、[external/strength_predict/README.md](../external/strength_predict/README.md)；各檔的產生程式總表：[upstream.md](upstream.md)。
- 驗證（2026-12-01）：HumanSL 在 20 盤訓練棋局與 6 盤棋力測試棋局上和存檔快取比對，每盤標註的手完全相同、特徵差在 FP16 誤差內；`prep` 在 390 盤上和本隊資料集逐位元組相同；m45 snapshot 的棋局規則和 `has_m45.npy` 逐盤相同；`strength_predict` 的原測試與本 repo 的測試（CPU、合成資料）全部通過。Leela Zero 標注、聚合與 SE **沒有**在真實權重上驗證（備份裡沒有權重）。

### b.6 上游產生程式（沒有重跑）

- 最終版讀到的每個輸入（28 個 base、投票、Phase 3 那一次執行的輸入、LZ35、分身先驗）→ 產生程式 → 指令 → 輸入 → 資源的對照表在 [upstream.md](upstream.md)。
- 沒有在本 repo 重跑的：本隊資料集的特徵與 HumanSL shard 的完整重新產生、Phase 3（需要約 41 GB 的本隊資料）、分身用的 3 個棋手辨識模型（指令由 checkpoint 內存的參數推定）。`runs/opponent_a1`、`runs/opponent_sel` 的產生程式：待查。
