# rank_identifier_votes：對手辨識家族

- `run_family.py FAM`：依 `configs/task2_identifiers.json` 逐 fold 訓練（`train.hsl3_identifier.train`，最多重試 3 次），再寫三種投票檔：`<FAM>_train_f<k>`（該 fold 沒看過的棋局的對手方）、`<FAM>_ownchk_f<k>`（同一批棋局的本人方，用來校正溫度）、`<FAM>_test_f<k>`（所有測試棋局的對手方）。取代原本的 `scripts/05_identifier.sh`。
- `pseudo_labels.py`（原 `probe/pseudo_build.py`）：vn＋vm＋vp 投票平均 → 訓練棋局對手方的偽標籤（vw 家族用，門檻 0.5）。
- 11 個家族：va–ve（AdamW）、vn／vm／vp（Muon）、vu／vw／vx（Muon + LZ35；vw 再加偽標籤）。`idb_f0`、`idc_f0/f1`、`idd_f*`、`ide_f*` 的權重沒有保留，只剩投票檔。
