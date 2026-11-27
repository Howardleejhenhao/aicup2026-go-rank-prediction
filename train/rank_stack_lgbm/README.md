# rank_stack_lgbm：LightGBM 疊加模型

- `vote_features.py`（原 `t2x_v3.py` 的函式）：投票 → 對手段位分布 → 依讓子／執色的轉移表 → 每盤似然 → 每題 83 維特徵；另有對手方 rank head 特徵（原 `t2s3.py --rlp`）。
- `stack.py`：原本的 `t2s.py`、`t2s2.py`（`--groups`）、`t2s3.py`（`--rlp`）合成一支；原本 `t2s*.py` 在執行時讀 `t2x_v3.py` 原始碼再 `exec`，現在改成正常 import。選項：`--per-family`（＝`--groups`，每家族 fold 數由設定檔推出）、`--rank-head`（＝`--rlp`）。14 個疊加模型的家族與選項在 `configs/task2_stacks.json`。
- `export_features.py`（原 `t2tab_feats.py`，原本 `exec` `t2s.py` 前半段）：和 s3 完全相同的特徵矩陣，給 TabICL 用。
- 拿掉：`--novote`、`--extra_*`、`--testlike`（最終版沒用）、`--avg`（最終版一律平均）、`--p3`（固定 6 個 Phase 3 家族）、三個不上傳的診斷 CSV。
