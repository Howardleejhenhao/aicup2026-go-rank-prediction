# train：每個可訓練方法一個資料夾

| 資料夾 | 方法 | 程式狀態 |
|---|---|---|
| `hsl3_identifier/` | HSL3 逐手 Transformer 棋手辨識模型（AdamW／Muon／LZ 家族、偽標籤）：`train.py`（對手辨識 fold 模型）、`embed.py`（投票檔、分身嵌入） | 已重構 |
| `rank_identifier_votes/` | 對手辨識家族：逐 fold 訓練＋三種投票檔（`run_family.py`）、偽標籤（`pseudo_labels.py`） | 已重構 |
| `rank_stack_lgbm/` | 投票特徵（`vote_features.py`）與 14 個 LightGBM 疊加模型（`stack.py`，三種配方合成一支），TabICL 特徵匯出（`export_features.py`） | 已重構 |
| `rank_tabicl/` | TabICL 成員（`member.py`） | 已重構 |
| `rank_phase3/` | Phase 3（HumanSL10／LZ35／SE／m45 特徵上的 set attention + 樹模型 + 融合），`run_phase3.sh` 包裝 | 原樣保留 |
| `twin_prior/` | twin 先驗：rank 測試題快取（`trank_cache.py`）、相似棋手搜尋（`twin_search.py`） | 已重構 |

- 執行：`source scripts/env.sh` 之後 `$PY -m train.<資料夾>.<程式> ...`；完整順序見 `scripts/retrain.sh`。
- 每支程式的輸入／輸出寫在檔頭 docstring；所有相對路徑都相對於 `AICUP_GO_ROOT`。
