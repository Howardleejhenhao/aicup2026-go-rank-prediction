# inference：從訓練好的模型／存檔組出上傳檔

| 檔案 | 內容 |
|---|---|
| `task2/tab_families.py` | 17 個 TabICL 成員依家族等權平均 → `tabfam2_vuwx`、`tabfam2_vnmp` |
| `task2/assemble_submission.py` | 28 個 base 等權平均 × 段位先驗^0.5，twin 核（120 組網格，在 clean val 上選）→ 上傳檔；設定在 `configs/task2_final.json` |
| `task2/val_players_file.py` | 沒有 `runs/HSL3/out/m9_nohsl.npz`（驗證棋手清單）時，產生同一組 800 位驗證棋手的替代檔 |

逐位元組重現：`scripts/reproduce.sh`。
