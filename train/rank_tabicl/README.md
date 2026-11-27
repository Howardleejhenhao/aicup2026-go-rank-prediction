# rank_tabicl：TabICL 成員

- `member.py`（原 `t2tab.py`）：TabICL 2.2.0（checkpoint `tabicl-classifier-v2-20260212.ckpt`，`pip install tabicl==2.2.0` 後第一次執行自動下載）在 `export_features.py` 的特徵上做 5-fold OOF 與測試預測。context 是其他 fold 的分層隨機抽樣（種子 seed×10+fold）。
- 17 個成員的設定在 `configs/task2_tabicl.json`；`inference/task2/tab_families.py` 依家族等權平均。
- 拿掉：`--folds`／`--test`（最終版一律 5 fold + 測試）、`--ref`（只在 log 印對照）。`--gpu G` 改成 `--device cuda:G`。
