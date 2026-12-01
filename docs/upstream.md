# 最終版讀到的每個輸入是怎麼產生的（上游產生程式總表）

> 回到 [README](../README.md)。只列最終上傳檔（`bag14_tabfam2_half`）實際讀到的路徑：28 個 base（14 個 LightGBM 堆疊＋TabICL 兩個家族）、它們讀的投票與 Phase 3 輸出、Phase 3 那一次執行的輸入、vu／vw／vx 家族的 LZ35、分身先驗的輸入。路徑都相對於 `AICUP_GO_ROOT`；Phase 3 的路徑相對於 `$T2P3_BASE`（預設 `$AICUP_GO_ROOT/t2p3_work`）。

## 1. 本 repo 自己的程式產生的（`scripts/retrain.sh`）

| 檔案 | 產生程式（指令） | 輸入 | 資源 | 在本 repo 重跑過嗎 |
|---|---|---|---|---|
| `data/proc/{moves.npy, offs.npy, meta.npz}`、`test.pkl`、`val.pkl` | `aicup_go/prepare/train_arrays.py`、`test_bundle.py`、`val_split.py`（步驟 1） | 官方訓練集 v1.1、官方測試檔 | CPU | 是：新舊程式逐位元組相同，完整資料的輸出也和比賽存檔的 sha256 相同（`tests/equivalence/test_prepare.py`） |
| `runs/HSL3/extra_{train,test}.npz`、`runs/HSL3/cache/{nh_own,nh_opp,nht_opp}_*` | `aicup_go.prepare.shape_codes`、`move_caches`（步驟 2） | `data/proc` | CPU | 同上 |
| `runs/HSL3/cache/lz_*.npy`、`lzt_*.npy` | `external/leelazero/build_lz_features.py`（步驟 3） | `ext/lz/*`（§2） | CPU | 沒有小型等價測試（輸入 7 GB） |
| 投票 `runs/T2X/<家族>_{train,ownchk,test}_f*.npz`、偽標籤 `pseudo_nmp.npz` | `train/rank_identifier_votes/`（步驟 5a、6、5b） | `data/proc`、步驟 2、3 | GPU | 等價測試（`tests/equivalence/`） |
| 14 個堆疊、TabICL 輸入與 17 個成員、分身 `twin_h3.npz`、最終組裝 | `train/rank_stack_lgbm/`、`train/rank_tabicl/`、`train/twin_prior/`、`inference/task2/`（步驟 7–11） | 上列＋Phase 3 輸出（§3）＋分身輸入（§4） | CPU／GPU | 等價測試；最終組裝逐位元組重現（[reproduce.md (a)](reproduce.md#a-下載權重逐位元組重現)） |

## 2. 本隊資料集的特徵（下載，或從官方資料重新產生）

| 檔案 | 讀它的地方 | 產生程式 | 指令 | 輸入 | 第三方權重 | 資源／規模 |
|---|---|---|---|---|---|---|
| `ext/lz/games_meta.parquet`、Phase 3 的 `hf/cache/games_meta.parquet`、`hf/humansl10_target/cache/{games_acts.npy, games_off.npy, games_meta.parquet}` | 步驟 3；Phase 3 全部步驟、KataGo 補標 | `external/strength_predict/strength_predict/prep.py` | `python -m strength_predict.prep --train-dir data/raw/training --test-dir data/tests --out W/cache` | 官方 CSV | — | CPU；約 440 MB |
| `ext/lz/v2_f35.parquet`、`hf/features/v2_f35.parquet` | 步驟 3（vu／vw／vx）、Phase 3 | `annotate.py --set base35` → `aggregate.py --teachers-set f35` | `bash external/strength_predict/regenerate.sh prep fetch ann agg` | prep 輸出 | 35 個 Leela Zero 網路（zero.sjeng.org） | GPU FP32；標注 31,568 chunk、45 GB；GPU 時間沒有紀錄 |
| `ext/lz/v2_f35_opponent.parquet`、`hf/features/v2_f35_opponent.parquet` | 同上 | 同上，用在另一個顏色（`opponent_cache.py`）。**推定**：寫出原檔的腳本不在備份裡；原檔 1,010,000 盤的 `nply` 100% 等於另一個顏色的手數 | `regenerate.sh oppann oppagg place` | 同上 | 同上 | 同上 |
| `hf/features/v2_m45_snapshot.parquet` | Phase 3（額外 10 個 teacher 的 230 欄、`has_m45`） | `annotate.py --set extra10 --precision fp16`（每段位前 34,720／34,688 盤＋全部棋力測試棋局）→ `aggregate.py --teachers-set m45` | `regenerate.sh ann10 agg45` | prep 輸出、base35 標注 | 額外 10 個 Leela Zero 網路（zero.sjeng.org） | GPU FP16；約 5 GB；snapshot 規則和 Phase 3 的 `has_m45.npy` 逐盤相同 |
| `hf/features/se.parquet` | Phase 3 | `se_score.py`（`se_go.pt`，half）→ `se_features.py` | `regenerate.sh se placep3` | prep 輸出 | `se_go.pt`（[Chen2025SE] 專案頁的 `go.tar.gz`；sha256 `95fc2951…8126`） | GPU；SE 分數 445 MB |
| `ext/strength_predict-artifacts/humansl10_target/shard{0..3}/part_*.npz`（Phase 3 的 `hf/humansl10_target/shard*`） | 步驟 10（分身）、`trank_cache`、Phase 3 的 408 維彙總與補標的參照 | **原產生程式不在備份裡**；等價程式 `external/humansl/annotate.py --side label`（同一組設定，20＋6 盤比對：標註的手完全相同、特徵差在 FP16 誤差內） | `bash external/humansl/regenerate_team_shards.sh` | `data/proc`、`test.pkl` | KataGo v1.18.2 ＋ `b18c384nbt-humanv0`（KataGo 官方 release） | GPU；約 1.1×10⁹ 次評估，推算約 190 L4 小時 |

指令全文與驗證：[external/README.md](../external/README.md#從官方資料重新產生本隊資料集的特徵不下載)、[external/strength_predict/README.md](../external/strength_predict/README.md)。

## 3. Phase 3（`train/rank_phase3/run_phase3.sh`，比賽時在 Colab L4 跑一次）

| Phase 3 讀的檔（`hf/` 底下） | 產生程式 | 狀態 |
|---|---|---|
| `cache/games_meta.parquet`、`humansl10_target/cache/*`、`features/{v2_f35, v2_f35_opponent, v2_m45_snapshot, se}.parquet`、`humansl10_target/shard*/part_*.npz` | §2 | 可從官方資料重新產生（`regenerate.sh … placep3`、`regenerate_team_shards.sh`） |
| `runs/opponent_a1/fold_{0..4}/{pred_eval.npz, model.txt, feature_names.json}`、`runs/opponent_sel/fold_{0..4}/…` | 本隊資料集裡 Phase 2 的兩組 LightGBM（`p3_build_cache.py` 用它們重新推論，10／10 折和存檔的最大差 0.0）。**產生程式不在我們的備份裡：待查** | 只能從本隊資料集下載 |
| `data/test/sample_submission_rank.csv` | 官方測試檔 | `regenerate.sh placep3` 從 `data/tests/` 複製 |
| KataGo v1.18.2、`b18c384nbt-humanv0.bin.gz` | KataGo 官方 release | `run_phase3.sh` 下載並核對 sha256 |
| `runs/opponent_manifests/*`、`runs/m45se_{game,set,set_reg}/*` | — | `p3_download_and_agg.py` 會下載，但 Phase 3 的程式沒有讀它們 |

- Phase 3 的程式保持比賽時的樣子（只改了 `T2P3_BASE`），所以有兩處一定會連到本隊資料集：`p3_download_and_agg.py` 的 Step 1B 會列出資料集裡的 shard 檔，名字或大小不同的檔會重新下載；`features/v2_m45_snapshot.parquet` 已存在時 Step 1A 整個略過，`runs/opponent_*` 也就不會下載，要自己下載。作法見 [reproduce.md b.5](reproduce.md#b5-從官方資料重新產生本隊資料集的特徵不下載)。
- 輸出（之後的步驟讀的）：`runs/T2P3/deliverables/{oof_probs_v3, test_probs_v3}.npz`、`runs/T2P3/cache/{val_questions_200k, test_questions}.npz`；比賽用的版本以 `configs/sha256/task2_intermediate.sha256` 為準。

## 4. 分身先驗（步驟 10）

| 檔案 | 產生程式 | 指令／參數 | 狀態 |
|---|---|---|---|
| `runs/HSL3/cache/shard{0..3}_*`、`trank_*` | `external/humansl/build_cache.py`、`train/twin_prior/trank_cache.py` | 步驟 10 | 輸入是 §2 的 HumanSL shard |
| `runs/HSL3/out/m10_rw05.pt` | `train.hsl3_identifier.train`（棋手辨識時期的 AdamW 模型；本競賽沒有重訓） | checkpoint 內存的參數：`L 176, d 256, layers 6, heads 8, emb 256, epochs 18, rankw 0.5, seed 9, shards shard0..3, nohsl 0, all_players 0, lr 0.001, wd 0.01, bs 256, minp 3, moves_drop 0.1, scale 24, vram 5`（另有 `colin 1, extras 1` 等目前程式沒有的參數） → **推定**：`python -m train.hsl3_identifier.train runs/HSL3/out/m10_rw05.npz --shards shard0,shard1,shard2,shard3 --d 256 --layers 6 --heads 8 --emb 256 --L 176 --epochs 18 --rankw 0.5 --seed 9 --save runs/HSL3/out/m10_rw05.pt` | 權重在 Hugging Face（`--set task2_models`） |
| `runs/HSL3/out/m4_s3L224.pt` | 同上 | `L 224, epochs 20, rankw 0.2, seed 3, vram 21, threads 8`，其餘同上 → **推定**：同上，`--L 224 --epochs 20 --rankw 0.2 --seed 3` | 同上；訓練機器待查（`vram 21` 表示不是 8 GB 筆電） |
| `runs/HSL3/out/m13_s21.pt` | 同上 | `L 192, epochs 18, rankw 0.2, seed 21`，其餘同上 → **推定**：同上，`--L 192 --epochs 18 --rankw 0.2 --seed 21` | 同上 |
| `runs/HSL3/out/m9_nohsl.npz`（只讀其中的 800 位驗證棋手清單） | 棋手辨識時期 HSL3 訓練的輸出檔 | `python -m inference.task2.val_players_file` 可產生同一組棋手的替代檔 | 下載集合內 |

## 5. 沒有在本 repo 重跑的上游階段

- §2 的特徵與 HumanSL shard：只在小量資料上驗證（`prep` 390 盤逐位元組相同；HumanSL 26 盤；Leela Zero 與 SE 沒有權重可驗證）；完整重新產生需要數百 GPU 小時，沒有做。
- §3 的 Phase 3：沒有在本 repo 重跑（需要本隊資料集約 41 GB 的輸入）；`runs/opponent_a1`、`runs/opponent_sel` 的產生程式待查。
- §4 的 3 個分身模型：沒有重訓；指令是從 checkpoint 的參數推定的。
