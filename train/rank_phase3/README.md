# rank_phase3：Phase 3（原樣保留）

除了路徑設定外沒有修改。隊內資料集（HumanSL10、LZ35、SE、m45 特徵）、第三方 teacher 權重與 `se_go.pt` 不在 repo 內，要有隊伍權限才能下載。

- `phase3_humansl/`：比賽期間的 Phase 3 程式，只把固定暫存目錄 `BASE` 改成環境變數 `T2P3_BASE`（比賽後整理時改的）。
- `patched/`：兩個只動資源設定的修補版（`make_patch.py`、`make_patch_trees.py` 產生）。
- `run_phase3.sh`：原 `scripts/04_phase3.sh`，步驟與參數不變，只改路徑。需要隊內私有 HF dataset 權限、CUDA GPU、約 41 GB 磁碟。
- `requirements-phase3.txt`：Colab 上實際的套件版本。
- 沒有重構，也沒有等價測試：需要隊內約 41 GB 的私有資料，備份裡沒有它的特徵快取。輸出 `runs/T2P3/deliverables/*` 以存檔的 sha256 為準（`configs/sha256/task2_intermediate.sha256`）。
- 每個輸入的產生程式（本隊資料集的特徵可用 `external/strength_predict/`、`external/humansl/` 從官方資料重新產生；`runs/opponent_a1`、`runs/opponent_sel` 的產生程式待查）：[docs/upstream.md](../../docs/upstream.md) §3。
