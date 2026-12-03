# AI CUP 2026 圍棋棋力與風格預測：競賽二（棋力預測，TEAM_11489）

本 repo 是競賽二（棋力預測）的程式：資料前處理、以 HSL3 逐手 Transformer 為骨幹的對手辨識模型與投票特徵、Phase 3、LightGBM 堆疊、TabICL 成員、段位先驗與分身修正。程式、設定與 sha256 都在 repo 內；權重與中間檔在 Hugging Face（私有）。上傳檔可由下載的中間檔在 CPU 上逐位元組重現；**從官方資料從零重新訓練則還有缺口**（部分上游輸入只存在本隊私有資料集、其產生程式不在備份裡，另有 9 個辨識 checkpoint 沒有保留），見[重新訓練的缺口](#重新訓練的缺口)。競賽一（棋手辨識）在另一個 repo `aicup2026-go-player-identification`；本 repo 用到的競賽一程式（HSL3 編碼器）已複製進來，3 個分身搜尋用的 HSL3 模型權重放在 Hugging Face（`--set task2_models`），不需要另一個 repo。

| 競賽 | 最終上傳檔 | 公榜 | 上傳當時名次 | 私榜 | sha256 |
|---|---|---|---|---|---|
| 競賽二 棋力預測 | `submission_rank_bag14_tabfam2_half.csv`（bag14_tabfam2_half） | 0.8149880 | 8／175 | 0.7778638（第 8 名／175） | `be2644fd534f0fad73a938a0611e226debb1c74cd3601c32ce44726745421187` |

## 概要

- **方法**：用棋手辨識模型認出每盤棋的**對手**是哪位有段位的訓練棋手，把對手段位轉成本人段位的證據；與 Phase 3 模型的機率一起進 14 個 LightGBM 堆疊與 17 個 TabICL 成員，等權平均後乘段位先驗、加分身（twin）修正，以期望分數解碼。
- **重現**：從 Hugging Face 下載的檔案可逐位元組重現上傳檔（2026-11-27 驗證，見[重現（下載權重）](#重現下載權重)）；新舊程式的 19 個等價測試全部相同（2026-11-27）；smoke test 27／27 通過（RTX 5060 Laptop，每程序 VRAM 上限 2.3 GB）。

詳細文件（`docs/`）：

| 文件 | 內容 |
|---|---|
| [docs/task2_method.md](docs/task2_method.md) | 架構圖、對手辨識、game fold、投票特徵、Phase 3、堆疊、TabICL、先驗與分身 |
| [docs/data_processing.md](docs/data_processing.md) | SGF 解析、讓子棋顏色與本人方／對手方標記、驗證題、棋形碼、LZ35、Phase 3 特徵、偽標籤、分身資料 |
| [docs/models.md](docs/models.md) | 外部模型與授權、自行訓練的模型（數量、機器、時間、保留與否）、Hugging Face 檔案集合 |
| [docs/experiments.md](docs/experiments.md) | 所有版本：改動、驗證、公榜、是否上傳、保留／放棄原因 |
| [docs/innovation.md](docs/innovation.md) | 創新性與「修改了外部資源的哪一部分」 |
| [docs/reproduce.md](docs/reproduce.md) | 重現的完整步驟：(a) 下載權重逐位元組重現、(b) 完整重新訓練 |
| [docs/upstream.md](docs/upstream.md) | 最終版讀到的每個輸入 → 產生程式 → 指令 → 輸入 → 資源（含本隊資料集的特徵與 Phase 3 的輸入） |
| [docs/references.md](docs/references.md) | 參考文獻（APA 7）與核對狀態 |

repo 結構（每個資料夾都有自己的 README）：

```
aicup_go/     library: paths, official scoring, SGF parsing, board replay, shape codes, prepare/ CLIs
external/     team HumanSL shard download or regeneration + cache build, Leela Zero (LZ35) features, and the generator of
              the team features (strength_predict/: LZ35, m45, SE)
train/        one folder per trainable method (hsl3_identifier, rank_identifier_votes, rank_stack_lgbm, rank_tabicl,
              rank_phase3, twin_prior)
inference/    final assembly of the upload (task2/)
configs/      the only configuration source: paths, model lists, locked values, weights manifest, sha256
scripts/      env.sh, download_weights.py, reproduce.sh, retrain.sh, smoke_test.sh
tests/        reproduce/, equivalence/ (old vs new code), smoke/
docs/         detailed documentation (this README links every page)
```

## 環境

| 項目 | 比賽時 | 本 repo 的重現驗證 |
|---|---|---|
| 作業系統 | WSL2 Ubuntu 24.04 LTS（筆電）；Google Colab；租用雲端 GPU 主機 | WSL2 Ubuntu 24.04 LTS |
| GPU | RTX 5060 Laptop 8 GB、Colab L4、租用 RTX 4090 | 重現只用 CPU；smoke test 用 RTX 5060 Laptop（每程序上限 2.3 GB） |
| CPU | Intel Core i9-14900HX（筆電） | 同左 |
| Python | 筆電 CPython 3.11；租用機 Python 3.12 | CPython 3.11 |
| 主要套件 | torch 2.14.1（cu130／cu132）、numpy 1.26.4（筆電）／2.x（租用機）、pandas 3.0.6、numba 0.68.1、scikit-learn 1.9.1、lightgbm 4.7.0、tabicl 2.2.0 | numpy 2.3.5、pandas 2.3.3、torch 2.12.1（CPU）、lightgbm 4.7.0、tabicl 2.2.0、numba 0.68.1 |
| Phase 3 | 自己的版本清單 `train/rank_phase3/requirements-phase3.txt`（xgboost 3.4.1、catboost 1.2.10、lightgbm 4.6.0） | — |

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt     # torch 請裝符合驅動的 CUDA 版本（download.pytorch.org）
```

- 只做逐位元組重現時，只需要 `numpy`、`pandas`、`huggingface_hub`（見 [docs/reproduce.md](docs/reproduce.md#0-共同準備)）。
- **作業系統前提**：所有 shell 腳本都在 Linux／WSL2（bash＋GNU coreutils 的 `nproc`、`sha256sum`、`tar -J`）上驗證；macOS 與原生 Windows 沒有驗證。`scripts/env.sh` 在沒有 `nproc` 時改用 `getconf _NPROCESSORS_ONLN`（再不行就用 1），其餘指令請自備 GNU coreutils，或直接設 `NPROC`。
- 外部模型：TabICL checkpoint `tabicl-classifier-v2-20260212.ckpt`（`pip install tabicl==2.2.0` 後第一次執行自動下載）；Phase 3 的 KataGo v1.18.2 與 HumanSL 模型 `b18c384nbt-humanv0` 由 `train/rank_phase3/run_phase3.sh` 從官方 release 下載並核對 sha256。網址與 sha256 在 `configs/weights_source.json`。
- 生成式 AI：比賽期間使用 Claude Code [Anthropic2025] 協助撰寫程式、執行與整理實驗（見[生成式 AI 使用聲明](#生成式-ai-使用聲明)與 [docs/innovation.md §5](docs/innovation.md#5-生成式-ai-的使用)）。

## 資料放置

所有資料、快取、模型與輸出都在一個根目錄 `AICUP_GO_ROOT`（結構只寫在 `configs/paths.json`，和比賽時的工作目錄相同）。預設值 `<repo>/workdir` **在 checkout 裡面**（已列入 `.gitignore`，不會被 commit）；要讓輸出完全不落在 repo 內，請把 `AICUP_GO_ROOT` 設到 repo 外。另外兩個可以在根目錄外的位置：Hugging Face 快取（`HF_HUB_CACHE`／`HF_HOME`；都沒設時是 `$AICUP_GO_ROOT/.hf_cache`）與 Phase 3 工作目錄 `T2P3_BASE`（預設 `$AICUP_GO_ROOT/t2p3_work`）。寫檔時拒絕寫進 symlink 的檔案或資料夾。

```
$AICUP_GO_ROOT/
  data/raw/aicup2026_go_training_v1.1.tar.xz     official training set v1.1 (retrain only)
  data/tests_raw/{id1,id2,rank}.zip              official test files (retrain only; CSVs inside tests/)
  data/proc/                                     moves.npy, offs.npy, meta.npz, test.pkl (test CSVs of BOTH tasks), val.pkl
  ext/strength_predict-artifacts/                team dataset HumanSL shards (team-restricted), or the regenerated ones + Leela Zero / SE weights (models/)
  ext/lz/                                        LZ35 parquet (team-restricted, or regenerated)
  ext/strength_predict_work/                     work dir of the feature regeneration (TEAM_FEATURES=generate)
  runs/HSL3/{cache,out}/                         move caches, LZ35 vectors, the 3 twin HSL3 models, validation-player file
  runs/T2X/  runs/T2P3/  runs/T2S/  runs/T2TAB/  votes and identifiers, Phase 3, stacks, TabICL
```

- 官方資料（訓練集 v1.1 [AICUP2026Data] 與測試檔）只限本競賽使用，repo 不附資料。
- `data/proc/test.pkl`（`aicup_go.prepare.test_bundle`）是兩個競賽共用的測試棋局包：**重建它除了 `rank_prediction_test_{public,private}.csv`，還需要競賽一的 8 個 `player_identification_{test,candidates,test2,candidates2}_{public,private}.csv`**（程式會讀這 10 個檔，缺一個就停止；測試快取與投票檔的棋局編號涵蓋全部這些棋局）。CPU 重現不需要重建：`test.pkl` 本身就在 `task2_reproduce` 的 67 個下載檔內（sha256 `6600800852cd…7fd69`，由 `reproduce.sh` 核對），所以不需要任何官方 CSV 或競賽一的檔。
- 本隊私有資料集（訓練棋局的 HumanSL shard、LZ35、SE、m45 特徵、teacher 權重、`se_go.pt`）限競賽用途、不可公開或轉傳，不在 repo 內；由它衍生的快取與模型也比照辦理。
- 這些特徵也可以從官方資料重新產生（產生程式在 `external/humansl/`、`external/strength_predict/`，需要 GPU 與公開的 KataGo／Leela Zero／SE 權重；見 [docs/reproduce.md b.5](docs/reproduce.md#b5-從官方資料重新產生本隊資料集的特徵不下載)）；有資料集權限時，直接下載仍是最快的作法。

## 審查者入口

### 1. 取得讀取權限

| 需要 | 用途 | 取得方式 |
|---|---|---|
| GitHub 私有 repo `Howardleejhenhao/aicup2026-go-rank-prediction` 的讀取權限 | clone 本 repo | 由 repo 擁有者把審查者的 GitHub 帳號加為 collaborator（Read 即可）；請經競賽主辦單位或書面報告上的隊伍聯絡方式提出 |
| Hugging Face 私有 model repo `StrengthPredict/aicup2026-go-models` 的讀取權限 | 下載 CPU 重現用的 67 個檔（`task2_reproduce`）與 34 個模型（`task2_models`） | 由本隊把審查者的 Hugging Face 帳號加入 `StrengthPredict` 組織（read）；之後 `huggingface-cli login`，或在環境變數設 `HF_TOKEN`（不要寫進任何檔案） |
| （只有從零重新訓練才需要）本隊資料集 `StrengthPredict/strength_predict-artifacts`（dataset）的讀取權限 | 步驟 3、4、10 的上游輸入 | 同上；限競賽用途、不可轉傳 |

### 2. CPU 逐位元組重現（最短路徑）

- 需要：Linux／WSL2、Python 3.11、`numpy==2.3.5 "pandas>=2.3" huggingface_hub`、約 1 GB 磁碟；**不需要** GPU、官方資料原檔、競賽一的檔案或本隊資料集。
- 下載 `task2_reproduce` 集合的 **67 個檔案**（約 0.74 GiB）；`scripts/reproduce.sh` 先核對這 67 個輸入的 sha256（`configs/sha256/task2_reproduce_inputs.sha256`），再跑組裝，最後核對 6 個輸出（`configs/sha256/task2_reproduce_outputs.sha256`）。CPU 約 20 秒、< 1 GB 記憶體。
- 成功標準：最後一行是
  `REPRO_TASK2_OK sha256 be2644fd534f0fad73a938a0611e226debb1c74cd3601c32ce44726745421187`，
  也就是上傳檔 `submission_rank_bag14_tabfam2_half.csv` 的 SHA-256（`configs/task2_final.json` 的 `expected.sha256`）。
- 2026-11-27 驗證：從 Hugging Face 下載到全新的空目錄後執行，67 個輸入 sha256 全對、上傳檔逐位元組相同。指令見下方[快速開始](#快速開始)；細節見 [docs/reproduce.md (a)](docs/reproduce.md#a-下載權重逐位元組重現)。

### 3. 重要模組的輸入／輸出

路徑都相對於 `AICUP_GO_ROOT`；「步驟」是 `scripts/retrain.sh` 的編號。CPU 重現只跑最後兩列。

| 階段 | 入口 | 主要輸入 | 主要輸出 | 資源 |
|---|---|---|---|---|
| 資料處理（步驟 1） | `python -m aicup_go.prepare.train_arrays` | `data/raw/training/train_{D,C,B,A,1D..6D}.csv`（官方訓練集 v1.1） | `data/proc/{moves.npy, offs.npy, meta.npz, stats.json}` | CPU |
| 資料處理（步驟 1） | `python -m aicup_go.prepare.test_bundle` | `data/tests/rank_prediction_test_{public,private}.csv` **＋競賽一的 8 個** `player_identification_*.csv` | `data/proc/test.pkl` | CPU |
| 資料處理（步驟 1） | `python -m aicup_go.prepare.val_split` | `data/proc/meta.npz` | `data/proc/val.pkl`（800 位驗證棋手） | CPU |
| 資料處理（步驟 2） | `python -m aicup_go.prepare.shape_codes {train,test}`、`python -m aicup_go.prepare.move_caches …` | `data/proc/*` | `runs/HSL3/extra_{train,test}.npz`、`runs/HSL3/cache/{nh_own,nh_opp,nht_opp}_*.npy` | CPU |
| 資料處理（步驟 3） | `python -m external.leelazero.build_lz_features` | `ext/lz/{games_meta,v2_f35,v2_f35_opponent}.parquet`（本隊資料集，或 `TEAM_FEATURES=generate` 重新產生）、`nh_*` 快取 | `runs/HSL3/cache/{lz_own,lz_opp,lzt_own,lzt_opp}.npy`、`lz_stats.npz` | CPU、大量 RAM |
| 訓練（步驟 4） | `bash train/rank_phase3/run_phase3.sh` | `$T2P3_BASE/hf/`（本隊資料集的 HumanSL shard、LZ35、m45、SE、`runs/opponent_{a1,sel}`）、KataGo v1.18.2＋HumanSL 模型 | `runs/T2P3/deliverables/{oof_probs_v3,test_probs_v3}.npz`、`runs/T2P3/cache/{val_questions_200k,test_questions}.npz` | GPU，約 41 GB 磁碟 |
| 訓練（步驟 5a、5b） | `python -m train.rank_identifier_votes.run_family FAM` | `nh_*` 快取、`configs/task2_identifiers.json`（LZ 家族另讀 `lz*`；vw 另讀偽標籤） | `runs/T2X/<prefix>_f<k>.pt`、`runs/T2X/<FAM>_{train,ownchk,test}_f<k>.npz`（投票檔） | GPU |
| 訓練（步驟 6） | `python -m train.rank_identifier_votes.pseudo_labels` | vn、vm、vp 的投票檔 | `runs/T2X/pseudo_nmp.npz` | CPU |
| 訓練（步驟 7） | `python -m train.rank_stack_lgbm.stack NAME` | 投票檔、Phase 3 輸出、`configs/task2_stacks.json` | `runs/T2S/NAME/{oof.npz, test_probs.npz, summary.json}`（14 個） | CPU |
| 訓練（步驟 8、9） | `python -m train.rank_stack_lgbm.export_features`、`python -m train.rank_tabicl.member` | 同上；TabICL checkpoint；`configs/task2_tabicl.json` | `runs/T2TAB/feat_{vuwx,vnmp}.npz`；`runs/T2S/<member>/{oof,test_probs}.npz`（17 個） | GPU |
| 訓練（步驟 10） | `external.humansl.build_cache`、`train.twin_prior.trank_cache`、`train.hsl3_identifier.embed`、`train.twin_prior.twin_search` | HumanSL shard（本隊資料集或重新產生）、`runs/HSL3/out/{m10_rw05,m4_s3L224,m13_s21}.pt` | `runs/T2X/twin/twin_h3.npz` | GPU |
| 推論（步驟 11） | `python -m inference.task2.tab_families` | 17 個 TabICL 成員的 `runs/T2S/<member>/` | `runs/T2S/{tabfam2_vuwx,tabfam2_vnmp}/` | CPU |
| 推論（步驟 11） | `python -m inference.task2.assemble_submission` | 28 個 base（`configs/task2_final.json`）、`data/proc/{meta.npz,test.pkl}`、`runs/T2P3/cache/val_questions_200k.npz`、`runs/HSL3/out/m9_nohsl.npz`、`runs/T2X/twin/twin_h3.npz` | `runs/T2S/<tag>/submission_rank_<tag>.csv`（800 列）、`cv.json`、`test_probs.npz` | CPU，約 20 秒 |

各資料夾 README 與 [docs/data_processing.md](docs/data_processing.md)、[docs/upstream.md](docs/upstream.md) 有每個檔案的欄位與產生指令。

### 重新訓練的缺口

從官方資料從零重新訓練（`scripts/retrain.sh`）**不會**逐位元組等於上傳檔（GPU 與多執行緒 LightGBM 不可逐位元組重現），而且下列步驟目前不能只靠官方資料與本 repo 完成：

| 缺口 | 影響的步驟 | 現況與替代作法 |
|---|---|---|
| Phase 2 的兩組 LightGBM `runs/opponent_a1`、`runs/opponent_sel`（Phase 3 的輸入）：**產生程式不在我們的備份裡** | 4（Phase 3） | 只能從本隊私有資料集下載（[docs/reproduce.md b.5](docs/reproduce.md#b5-從官方資料重新產生本隊資料集的特徵不下載)）；Phase 3 的輸出已在 CPU 重現集合內 |
| 其他本隊資料集輸入（HumanSL shard、LZ35、m45、SE） | 3、4、10 | 有產生程式（`TEAM_FEATURES=generate`），需數百 GPU 小時；Leela Zero／SE 部分沒有在真實權重上驗證 |
| 分身搜尋用的 3 個 HSL3 模型（競賽一訓練）：訓練指令是**從 checkpoint 內存參數推定**的，沒有重跑 | 10 | 直接用 Hugging Face 上的權重（`--set task2_models`）；推定指令見 [docs/upstream.md §4](docs/upstream.md#4-分身先驗步驟-10) |
| 9 個辨識 checkpoint 沒有保留：`idb_f0`、`idc_f0`、`idc_f1`、`idd_f0..2`、`ide_f0..2` | 5a、7 | 依 `configs/task2_identifiers.json` 的相同設定重練（結果不會相同）；比賽時的輸出已固定在 CPU 重現集合的 28 個 base 內 |

完整清單見 [docs/reproduce.md b.3](docs/reproduce.md#b3-重新訓練的結果與限制)。

## 快速開始

```bash
git clone https://github.com/Howardleejhenhao/aicup2026-go-rank-prediction.git aicup2026-go-rank-prediction && cd aicup2026-go-rank-prediction
pip install numpy==2.3.5 "pandas>=2.3" huggingface_hub
huggingface-cli login                                                  # 需被授予私有 repo 讀取權限
python3 scripts/download_weights.py --set task2_reproduce --include-restricted
bash scripts/reproduce.sh     # -> REPRO_TASK2_OK sha256 be2644fd...
```

## 重現（下載權重）

- 權重與重現用的中間檔放在 Hugging Face 私有 model repo `StrengthPredict/aicup2026-go-models`（兩個競賽共用這個 HF repo，本競賽的檔案都在 `task2/` 底下）；repo 內的路徑 = `configs/weights_manifest.csv` 的 `hf_path` 欄（共 101 列）。必須先被授予這個私有 repo 的讀取權限。
- 所有檔案都由本隊私有特徵或官方資料衍生（`distributable` 不是 `yes`），下載時要加 `--include-restricted`。

| 集合（`--set`） | 檔案數 | 大小（約） | 用途 |
|---|---|---|---|
| `task2_reproduce` | 67 | 0.74 GiB | `reproduce.sh` |
| `task2_models` | 34 | 5.26 GiB | 31 個對手辨識 fold 模型 ＋ 3 個分身模型 |

```bash
python3 scripts/download_weights.py --set task2_reproduce --include-restricted --dry-run   # 列出會下載的檔案
python3 scripts/download_weights.py --set task2_reproduce --include-restricted
python3 scripts/download_weights.py --verify                                              # 只核對已存在檔案的 sha256
bash scripts/reproduce.sh
```

- 核對 67 個輸入 → 17 個 TabICL 成員合成 2 個家族 → 28 個 base、先驗、分身核（`inference.task2.assemble_submission`，設定在 `configs/task2_final.json`）→ 輸出 `runs/T2S/chk_bag14_tabfam2_half/submission_rank_chk_bag14_tabfam2_half.csv`，sha256 必須等於 `be2644fd…21187`。CPU 約 20 秒、< 1 GB。
- 2026-11-27 驗證：從 Hugging Face 下載到全新的空目錄後執行，上傳檔逐位元組相同。完整說明見 [docs/reproduce.md (a)](docs/reproduce.md#a-下載權重逐位元組重現)。

## 重現（重新訓練）

從官方資料完整重新訓練，依相依順序：

```bash
GPU=0 bash scripts/retrain.sh           # 1 2 3 4 5a 6 5b 7 8 9 10 11（例如 "7 8 9 11"）
```

- 每一步都會跳過已存在的輸出，可中斷後續跑。
- 先決條件：官方資料、**本隊私有資料集的讀取權限**（訓練棋局的 HumanSL shard、LZ35、Phase 3 輸入），以及分身搜尋用的 3 個 HSL3 模型（`--set task2_models`）。
- 沒有資料集權限時：`TEAM_FEATURES=generate GPU=0 bash scripts/retrain.sh` 讓步驟 3、10 從官方資料重新產生 LZ35 與 HumanSL shard（KataGo HumanSL 約 1.1×10⁹ 次評估、推算約 190 L4 小時，另加 Leela Zero 標注）；Phase 3 的 m45、SE 也有產生程式，但 Phase 3 仍需要資料集裡的 `runs/opponent_a1`、`runs/opponent_sel`（產生程式待查）。見 [docs/reproduce.md b.5](docs/reproduce.md#b5-從官方資料重新產生本隊資料集的特徵不下載)、[external/README.md](external/README.md)。
- 最終版每個輸入的上游產生程式對照表：[docs/upstream.md](docs/upstream.md)；Phase 3、特徵的完整重新產生、分身用的 3 個模型**沒有**在本 repo 重跑（[docs/reproduce.md b.6](docs/reproduce.md#b6-上游產生程式沒有重跑)）。
- 計算量：40 個對手辨識 fold 模型，每個在 RTX 4090 上 1.9–3.4 小時；Phase 3 在 Colab L4 上約 6 小時。
- GPU 訓練與多執行緒 LightGBM 不是逐位元組可重現的：重新訓練的結果會接近、但不會等於上傳檔；要比對最終檔請用上一節。
- smoke test（小子集、1–2 epoch，只驗證每個訓練步驟能跑）：`scripts/smoke_test.sh`。
- 每一步的指令、資源與環境變數（`JOBS`、`KEEP_PARTS`、`T2P3_BASE`）見 [docs/reproduce.md (b)](docs/reproduce.md#b-完整重新訓練)。

## 方法

### HSL3 逐手 Transformer 棋手編碼器（對手辨識的骨幹）

- 每一手一個 token：落點、手數、3×3 與半徑 2 棋形碼、戰術碼（氣、提子、叫吃、接上）、與前兩手的位移、顏色、讓子；對手辨識模型不讀 HumanSL（`--nohsl 1`），LZ 家族另加每盤 805 維 LZ35 向量（零初始化的兩層 MLP）。
- pre-norm Transformer [Vaswani2017; Xiong2020]（辨識模型寬 128–512），遮罩平均 → L2 正規化棋局向量；cosine-softmax 棋手分類 [Wang2017NormFace] ＋ 0.2 × 段位交叉熵。
- 最佳化：AdamW [Loshchilov2019] 或 Muon [Jordan2024]（自行實作，負責 Transformer 區塊的二維矩陣），OneCycle [Smith2019]。

### 競賽二（棋力預測）

```
opponent identifiers (11 families, 40 fold models; game-fold cross-fitting)
   -> top-30 votes on the OPPONENT side -> opponent-rank mass -> P(opp rank | own rank, handicap, colour)
   -> per-question vote features (83 of 143 columns)
           +  Phase 3 OOF log-probs (HumanSL10 / LZ35 / SE / m45; set attention + GBDTs)
   -> 14 LightGBM stacks (L7 + N7)  +  17 TabICL members (2 families)
   -> 28 bases, equal weight -> x rank prior^0.5 -> twin kernel -> expected-score decoding -> 800 rows
```

1. **對手辨識**：HSL3 編碼器，但不讀 HumanSL（`--nohsl 1`）；類別 = 所有有標註的訓練棋手。棋局依雜湊分成 2／3／5 份，每盤的對手只由沒看過該盤的 fold 模型辨認。vw 家族另用對手方偽標籤 [Lee2013]。
2. **投票特徵**：溫度校準（用本人方答案已知的 ownchk 檔）、去掉本人、對手段位質量、轉換表、每盤似然與 naive Bayes 彙總。
3. **Phase 3**：本人方 HumanSL10 408 維＋LZ35＋SE [Chen2025SE]＋m45 特徵上的 Set Transformer [Lee2019]、LightGBM [Ke2017]、CatBoost [Prokhorenkova2018]、XGBoost [Chen2016]；取 6 組折外對數機率。
4. **堆疊**：14 個 LightGBM（L7：LZ35 家族 vu／vw／vx；N7：Muon 家族 vn／vm／vp）[Wolpert1992] ＋ 17 個 TabICL 成員 [Qu2025; Qu2026]（不訓練、48k／96k context）。
5. **組裝**：28 個 base 等權（TabICL 佔一半）→ 段位先驗^0.5 [Saerens2002; Lipton2018] → 分身核（用 3 個競賽一 HSL3 模型找同帳號分段）→ 期望分數解碼。

詳見 [docs/task2_method.md](docs/task2_method.md)。

### 資料處理重點

- **對手標記**：讓子 ≥2 的棋譜黑白標記相反，被標記棋手在著手序列中的顏色 `scol = color XOR (hd ≥ 2)`；「本人方」= 該顏色的手，「對手方」= 另一方。辨識模型以本人方訓練、以對手方投票（`--side opp`）。LZ35 特徵在讓子 ≥2 的棋局要兩方對調（對調前 41% 相符、對調後 100%）。
- **HumanSL 特徵**：只經由 Phase 3 的每盤 408 維彙總（KataGo HumanSL `b18c384nbt-humanv0` [KataGo2024] 的 10 個 profile，多棋力 profile 的標註作法依 [Kuboki2025]），以及分身搜尋用的 3 個 HSL3 模型的輸入。
- **驗證題**：20 萬題 OOF（依棋手分 5 折）與 21,280 題 clean val（800 位驗證棋手，種子 20261116）。
- 只做格式轉換，沒有刪改任何棋譜；沒有做旋轉／鏡像增強。

詳見 [docs/data_processing.md](docs/data_processing.md)。

## 實驗結果

完整表格（含沒有上傳的版本與單項實驗）見 [docs/experiments.md](docs/experiments.md)。下表只列上傳過的版本；驗證是自己的切分（11/22 前為 20 萬題 OOF，之後為 clean val），公榜是上傳當時的分數；私榜只計算最後一次上傳（最終版 0.7778638，第 8 名／175）。選版一律依驗證，公榜雜訊約 ±0.007–0.009。

| 版本 | 改動 | 驗證 | 公榜 | 保留／放棄 |
|---|---|---|---|---|
| Phase 3（v3_humansl） | HumanSL10＋m45＋4 家族融合 | 0.70988 | 0.7253381 | 當堆疊輸入 |
| t1_nh_small | 只用對手身分投票 | CV 0.7324 | 0.7281 | 證明新訊號有效 |
| s2_vab_avg | 投票＋Phase 3 堆疊 | OOF 0.7802 | 0.8016 | 保留 |
| s3_vabc | 三個辨識家族 | OOF 0.7808 | 0.7939 | 公榜差在雜訊內 |
| rc9c（R-C） | 在訓練棋局對手方找題目棋手 | test-like 0.7881 | 0.7873 | 放棄 |
| bag4_prior_twin7 | 4 堆疊＋段位先驗＋分身修正 | 0.7956 | 0.8018274 | 保留 |
| bag7nm | ＋ Muon 辨識家族 vn、vm | 0.7999 | 0.8063092 | 保留 |
| bag3vnmp | 只含 vn、vm、vp 的 3 堆疊 | 0.80085 | 0.8018274 | 方向檢查 |
| bag7u | 只配 LZ35 家族 vu | 0.80620 | 0.8030062 | 改為 LZ35／非 LZ35 各半 |
| **bag14_tabfam2_half（最終）** | L7＋N7＋17 個 TabICL 成員（佔一半） | 0.80960 | 0.8149880 | 最終版 |
| bag7uwx_tabfam2_half | 全押 LZ35 的 7 堆疊＋TabICL | 0.81052 | 0.8149880 | 公榜同分；未選 |

## 外部資源

### 外部模型與資料（細節與授權見 [docs/models.md](docs/models.md)）

| 資源 | 用途 | 是否修改 |
|---|---|---|
| 官方訓練集 v1.1 與測試檔 [AICUP2026Data] | 全部 | 只做格式轉換，未刪改棋譜 |
| KataGo v1.18.2 [Wu2019; KataGo2026] ＋ HumanSL `b18c384nbt-humanv0`（v1.15.0；權重依 KataGo network license）[KataGo2024] | Phase 3 補標；訓練棋局 HumanSL shard（分身模型的輸入） | 未修改，只以 analysis engine 查詢 |
| Leela Zero 網路 35 個（LZ35）＋ m45 另加的 10 個 [LeelaZero]（程式 GPL-3.0-or-later；權重授權未核驗） | 只用本隊資料集中算好的每盤統計 | 比賽流程未直接執行；重新產生時用 `lz_policy.py`（PyTorch 重寫的前向計算） |
| GoAIRatings（MIT） | 挑選 45 個 Leela Zero teacher 的分組與名稱 | 只引用短表列 |
| Strength Estimator `se_go.pt` [Chen2025SE]（權重授權未核驗） | 經 Phase 3 的 SE 特徵 | 未修改 |
| 競賽一的 3 個 HSL3 模型 `m10_rw05`、`m4_s3L224`、`m13_s21`（本隊訓練） | 分身搜尋的嵌入 | 未修改；本競賽沒有重訓 |
| TabICL 2.2.0（BSD-3-Clause）checkpoint `tabicl-classifier-v2-20260212` [Qu2025; Qu2026] | 17 個堆疊層成員 | 未修改；未微調 |
| Muon [Jordan2024] | 辨識模型最佳化 | 依方法自行重寫 |
| LightGBM、XGBoost、CatBoost、PyTorch、NumPy、pandas、scikit-learn、Numba [Ke2017; Chen2016; Prokhorenkova2018; Paszke2019; Harris2020; McKinney2010; Pedregosa2011; Lam2015] | 訓練與資料處理 | 未修改 |
| Google Colab [GoogleColab]、Hugging Face Hub [HFHub] | 算力；權重與 checkpoint 下載 | — |

### 自行訓練的模型

| 家族 | 練完 | 進最終版 | 權重 |
|---|---|---|---|
| 對手辨識 va–ve（AdamW）、vn／vm／vp（Muon）、vu／vw／vx（Muon＋LZ35） | 11 家族 40 個 fold 模型（另有 vo、vq、vs 未進最終版） | 40 | 31 個在 Hugging Face；`idb_f0`、`idc_f0`、`idc_f1`、`idd_*`、`ide_*` 沒有保留（投票檔都在） |
| 分身搜尋用的 HSL3 AdamW 模型（競賽一訓練） | 3（`m10_rw05`、`m4_s3L224`、`m13_s21`） | 3 | 3 個都在 Hugging Face（`task2_models`） |
| LightGBM 堆疊 | 14 | 14 | 預測機率在 Hugging Face |
| TabICL 成員（不訓練） | 17 | 17 | 預測機率在 Hugging Face |
| Phase 3（4 家族，Colab L4 重跑） | 1 套 | 是 | 折外／測試機率在 Hugging Face |

訓練機器：RTX 5060 Laptop 8 GB、Colab L4、租用 RTX 4090。

## 創新性

摘要如下，證據與「修改了外部資源的哪一部分」見 [docs/innovation.md](docs/innovation.md)。

1. **認出對手來推段位**。把棋手辨識模型用在對手方，經「對手段位 | 本人段位、讓子、顏色」轉換表得到本人段位的證據；以 game fold 交叉擬合防洩漏。同一批題目上，只用對手身分投票 0.7107，高於本人方 HumanSL 0.6279；與 Phase 3 堆疊後公榜 0.7253 → 0.8016。
2. **Muon 用於辨識 Transformer**（自行實作與參數分工）：辨識準確率 0.371–0.382 → 0.435–0.442；公榜 0.8018 → 0.8063（bag7nm）。
3. **LZ35 每盤向量零初始化注入每手 Transformer**：留出棋局第一名 0.4592 → 0.4865、單組堆疊 0.7975 → 0.8041。
4. **分身修正與段位先驗**：clean val s3 0.7883 → 先驗 0.7908 → 4 堆疊平均 0.7930 → 分身 0.7956。
5. **TabICL 當堆疊層基學習器**：OOF 0.7952 對 LightGBM 0.7925。

## 生成式 AI 使用聲明

- 工具：Claude Code [Anthropic2025]（Anthropic 的程式助理）。比賽期間與賽後整理本 repo 時都有使用。
- 用途：撰寫與重構程式、排程與監看實驗、整理實驗紀錄、撰寫本 repo 的文件；2026-12 的 repo 整理（授權與重現說明、`.gitignore` 等）也由 Claude Code 依合規檢查清單執行。
- 沒有用在：預測流程本身。repo 的程式不呼叫任何生成式 AI 模型或 API；所有預測都來自上面列出的模型（對手辨識、Phase 3、LightGBM、TabICL）與規則。
- 檢查方式（repo 內可重跑）：上傳檔由下載的中間檔逐位元組重現（sha256 `be2644fd…21187`，2026-11-27）；重構後的程式與比賽時程式的 19 個等價測試全部相同（`tests/equivalence/`，2026-11-27）；smoke test 27／27 通過；選版一律依自己的驗證分數（[docs/experiments.md](docs/experiments.md)）。
- 隊員人工審查的分工與範圍沒有逐項紀錄，由書面報告補充；細節見 [docs/innovation.md §5](docs/innovation.md#5-生成式-ai-的使用)。

## 參考文獻

內文以方括號鍵引用（例如 [Jordan2024] = Jordan et al., 2024）；各鍵與核對狀態見 [docs/references.md](docs/references.md)。APA 7：

AILAB-NDHU. (2026). *2026 AI CUP 圍棋競賽訓練資料集* (Version 1.1) [Data set]. GitHub. https://github.com/AILAB-NDHU/aicup2026-go-dataset

Anthropic. (2025). *Claude Code* [Computer software]. https://code.claude.com/docs

Chen, C.-J., Shih, C.-C., & Wu, T.-R. (2025). Strength estimation and human-like strength adjustment in games. In *Proceedings of the Thirteenth International Conference on Learning Representations (ICLR 2025)*. https://arxiv.org/abs/2502.17109

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785–794). https://doi.org/10.1145/2939672.2939785

Google. (n.d.). *Google Colaboratory* [Computing platform]. https://colab.research.google.com/

Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, D., Wieser, E., Taylor, J., Berg, S., Smith, N. J., Kern, R., Picus, M., Hoyer, S., van Kerkwijk, M. H., Brett, M., Haldane, A., del Río, J. F., Wiebe, M., Peterson, P., … Oliphant, T. E. (2020). Array programming with NumPy. *Nature, 585*(7825), 357–362. https://doi.org/10.1038/s41586-020-2649-2

Hugging Face. (n.d.). *Hugging Face Hub* [Computing platform]. https://huggingface.co/

Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., & Bernstein, J. (2024, December 8). *Muon: An optimizer for hidden layers in neural networks*. https://kellerjordan.github.io/posts/muon/

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. In *Advances in Neural Information Processing Systems 30* (pp. 3146–3154).

Kuboki, K., Ogawa, T., Hsueh, C.-H., Yen, S.-J., & Ikeda, K. (2025). *Policies of multiple skill levels for better strength estimation in games* (arXiv:2505.00279). arXiv. https://doi.org/10.48550/arXiv.2505.00279

Lam, S. K., Pitrou, A., & Seibert, S. (2015). Numba: A LLVM-based Python JIT compiler. In *Proceedings of the Second Workshop on the LLVM Compiler Infrastructure in HPC* (Article 7). https://doi.org/10.1145/2833157.2833162

Lee, D.-H. (2013). Pseudo-label: The simple and efficient semi-supervised learning method for deep neural networks. *ICML 2013 Workshop on Challenges in Representation Learning*.

Lee, J., Lee, Y., Kim, J., Kosiorek, A., Choi, S., & Teh, Y. W. (2019). Set Transformer: A framework for attention-based permutation-invariant neural networks. In *Proceedings of the 36th International Conference on Machine Learning* (PMLR 97, pp. 3744–3753). https://proceedings.mlr.press/v97/lee19d.html

Lipton, Z. C., Wang, Y.-X., & Smola, A. J. (2018). Detecting and correcting for label shift with black box predictors. In *Proceedings of the 35th International Conference on Machine Learning* (PMLR 80, pp. 3122–3130). https://proceedings.mlr.press/v80/lipton18a.html

Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. In *International Conference on Learning Representations (ICLR 2019)*. https://arxiv.org/abs/1711.05101

McKinney, W. (2010). Data structures for statistical computing in Python. In S. van der Walt & J. Millman (Eds.), *Proceedings of the 9th Python in Science Conference* (pp. 56–61). https://doi.org/10.25080/Majora-92bf1922-00a

Pascutto, G., & Leela Zero contributors. (2017). *Leela Zero* [Computer software]. GitHub. https://github.com/leela-zero/leela-zero

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., … Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. In *Advances in Neural Information Processing Systems 32* (pp. 8024–8035).

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). CatBoost: Unbiased boosting with categorical features. In *Advances in Neural Information Processing Systems 31* (pp. 6638–6648).

Qu, J., Holzmüller, D., Varoquaux, G., & Le Morvan, M. (2025). TabICL: A tabular foundation model for in-context learning on large data. In *Proceedings of the 42nd International Conference on Machine Learning* (PMLR 267, pp. 50817–50847). https://proceedings.mlr.press/v267/qu25d.html

Qu, J., Holzmüller, D., Varoquaux, G., & Le Morvan, M. (2026). TabICLv2: A better, faster, scalable, and open tabular foundation model. In *Proceedings of the 43rd International Conference on Machine Learning* (PMLR 306). https://proceedings.mlr.press/v306/qu26a.html

Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure. *Neural Computation, 14*(1), 21–41. https://doi.org/10.1162/089976602753284446

Smith, L. N., & Topin, N. (2019). Super-convergence: Very fast training of neural networks using large learning rates. In *Proceedings of SPIE 11006, Artificial Intelligence and Machine Learning for Multi-Domain Operations Applications* (Article 1100612). https://doi.org/10.1117/12.2520589

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. In *Advances in Neural Information Processing Systems 30* (pp. 5998–6008).

Wang, F., Xiang, X., Cheng, J., & Yuille, A. L. (2017). NormFace: L2 hypersphere embedding for face verification. In *Proceedings of the 25th ACM International Conference on Multimedia* (pp. 1041–1049). https://doi.org/10.1145/3123266.3123359

Wolpert, D. H. (1992). Stacked generalization. *Neural Networks, 5*(2), 241–259. https://doi.org/10.1016/S0893-6080(05)80023-1

Wu, D. J. (2019). *Accelerating self-play learning in Go* (arXiv:1902.10565). arXiv. https://doi.org/10.48550/arXiv.1902.10565

Wu, D. J. (2024). *KataGo v1.15.0: New human-like play and analysis* [Computer software]. GitHub. https://github.com/lightvector/KataGo/releases/tag/v1.15.0

Wu, D. J. (2026). *KataGo v1.18.2* [Computer software]. GitHub. https://github.com/lightvector/KataGo/releases/tag/v1.18.2

Xiong, R., Yang, Y., He, D., Zheng, K., Zheng, S., Xing, C., Zhang, H., Lan, Y., Wang, L., & Liu, T.-Y. (2020). On layer normalization in the Transformer architecture. In *Proceedings of the 37th International Conference on Machine Learning* (PMLR 119, pp. 10524–10533). https://proceedings.mlr.press/v119/xiong20b.html
