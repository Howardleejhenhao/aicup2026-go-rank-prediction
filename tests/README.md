# tests

| 檔案 | 內容 | 需要 |
|---|---|---|
| `reproduce/test_reproduce.py` | `scripts/reproduce.sh`：從存檔逐位元組重現上傳檔（sha256 `be2644fd…`） | `EQ_T2_ROOT` |
| `equivalence/test_prepare.py` | 資料前處理：原 `src/*.py`、`hsl3_extra.py`、`hsl3_build_nh.py` vs `aicup_go.prepare.*`，逐位元組比對，完整資料的輸出再和比賽存檔的 sha256 比對（原程式在棋手辨識的參考程式庫 `AICUP_REF_T1`） | `AICUP_REF_T1`、`EQ_TESTS_CSV_DIR`、`EQ_PROC_DIR`、`EQ_TINY_TRAIN` |
| `equivalence/test_hsl3_identifier.py` | 對手辨識的 HSL3 訓練（AdamW＋game fold、Muon＋LZ＋偽標籤）與投票檔嵌入（`--side opp`、`--classes 30`、`--gamefold`；含比賽 checkpoint `idu_f0`）：原程式（CPU）vs 新程式 `--device cpu`，checkpoint 每個 tensor、每 epoch 的 loss 行、輸出都完全相同 | `AICUP_EQ_DATA`（`make_micro_roots.py` 的輸出）、`EQ_CKPT_DIR` |
| `equivalence/test_rank_pipeline.py` | 疊加模型（3 種配方）、TabICL 特徵與成員、偽標籤、trank 快取、twin 搜尋 | `EQ_T2_SMOKE_ROOT`、`EQ_HF_HOME` |
| `equivalence/run_patched.py` | 在 CPU 上執行原本寫死 CUDA 的比賽程式：只替換裝置相關的呼叫（`dev = "cuda"`、`torch.autocast("cuda"`、記憶體上限、`pin_memory`），其餘原封不動 | |
| `smoke/make_subset.py`、`smoke/overlay.py` | `scripts/smoke_test.sh` 用的小型子集與 symlink overlay | |

共同環境變數：`AICUP_REF_T2`（參考程式庫：比賽時的棋力預測程式）、`AICUP_EQ_WORK`（輸出位置）、`EQ_THREADS`（預設 6）。
執行：`python -m pytest -s -p no:cacheprovider tests/equivalence`（每個測試都在 symlink overlay 裡寫輸出，輸入根目錄不會被寫入）。
結果另外寫進 `$AICUP_EQ_WORK/results.jsonl`。
