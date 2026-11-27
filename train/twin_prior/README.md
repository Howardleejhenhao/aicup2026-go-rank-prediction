# twin_prior：twin 先驗

- `trank_cache.py`（原 `mk_trank.py`）：從本隊 HumanSL shard 快取抽出 rank 測試題棋局 → `runs/HSL3/cache/trank_*`。
- 嵌入：`train.hsl3_identifier.embed` 用 3 個 HSL3 模型（棋手辨識時期訓練的 AdamW 模型 `m10_rw05`、`m4_s3L224`、`m13_s21`；`download_weights.py --set task2_models`）嵌入訓練棋局（4 個 shard）與 rank 測試棋局。
- `twin_search.py`（原 `twin_gpu2.py`）：多模型嵌入串接 → 棋手中心 → 每題最像的其他已標記棋手（top 50）→ `runs/T2X/twin/twin_h3.npz`。
- 核參數的選擇在 `inference/task2/assemble_submission.py`。
