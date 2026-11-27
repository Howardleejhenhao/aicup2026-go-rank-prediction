# external：本隊特徵的下載／特徵抽取（只有程式，不含任何權重）

| 資料夾 | 內容 | 用在 |
|---|---|---|
| `humansl/` | `download_team_shards.py`（本隊 HF dataset 的 HumanSL shard；需要資料集權限）、`build_cache.py`（shard → HSL3 快取 `PREFIX_{g,off,t,x}.npy`） | `retrain.sh` 步驟 10（分身模型的輸入、`trank` 快取） |
| `leelazero/build_lz_features.py` | 本隊資料集裡算好的 Leela Zero 35 teacher × 23 統計（parquet）→ 我們的棋局編號 `runs/HSL3/cache/lz*`。我們沒有直接執行 Leela Zero 權重 | 步驟 3（vu／vw／vx 家族） |

- KataGo 只在 Phase 3 使用，由 `train/rank_phase3/run_phase3.sh` 自己下載並核對 sha256。
- 本隊私有資料（`ext/strength_predict-artifacts/`、`ext/lz/`）只限競賽用途，不可公開或轉傳；由它們算出的快取同樣受限。
- `build_lz_features.py` 的主體和比賽時的 `lz_build.py` 完全相同（只改了路徑設定），因為輸入是 7 GB 的本隊 parquet，無法做小型等價測試（見 `tests/README.md`）。
