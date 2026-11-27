# configs：唯一的設定來源

| 檔案 | 內容 |
|---|---|
| `paths.json` | `AICUP_GO_ROOT` 底下的資料夾結構（和比賽時的工作目錄相同，存檔可直接放進去） |
| `task2_identifiers.json` | 11 個對手辨識家族的訓練參數、fold、硬體、權重是否保留 |
| `task2_stacks.json` | 14 個 LightGBM 疊加模型的家族（順序）與選項 |
| `task2_tabicl.json` | 17 個 TabICL 成員與 2 個特徵檔 |
| `task2_final.json` | 最終組裝：BASES（L7 + N7 + 7×兩個 TabICL 家族）、`PRIOR_GAMMA`、`THS`、twin 網格、期望 sha256 |
| `weights_source.json` | 下載來源：本隊 HF model repo id（**唯一一處**，`StrengthPredict/aicup2026-go-models`，私有）、本隊 dataset、KataGo（Phase 3）／TabICL 官方來源與 sha256 |
| `weights_manifest.csv` | 重現與推論需要的每個檔案（本競賽的 101 列）：名稱、任務、家族、用途、`AICUP_GO_ROOT` 內路徑、HF repo 內路徑、大小、sha256、可否公開、在備份中的位置 |
| `sha256/` | 各階段輸入／輸出的 sha256（`task2_*`），路徑相對於 `AICUP_GO_ROOT`，可直接 `sha256sum -c` |
| `evidence/` | 對手辨識 checkpoint 內的 `args`、工作站 venv 套件清單 |
