# external/strength_predict：LZ35、m45、SE 每盤特徵的產生程式（本隊程式庫的 `strength_predict` 套件）

> 回到 [external/README.md](../README.md)。

本資料夾是本隊程式庫裡 `strength_predict` 套件中、**產生本競賽最終版用到的每盤特徵**的那幾支程式，加上我們自己寫的兩支小工具。本競賽讀這些特徵的地方：

| 本隊資料集的檔案 | 讀它的程式 | 用途 |
|---|---|---|
| `cache/games_meta.parquet` | `external/leelazero/build_lz_features.py`（`ext/lz/`）、Phase 3 全部步驟 | 1,010,000 盤的順序與 meta |
| `features/v2_f35.parquet`、`features/v2_f35_opponent.parquet` | `build_lz_features.py` → vu／vw／vx 家族（步驟 3、5b）；Phase 3 | 35 個 Leela Zero teacher × 23 統計 = 805 維，本人方／對手方 |
| `features/v2_m45_snapshot.parquet` | Phase 3（`p3_build_cache.py` 取出額外 10 個 teacher 的 230 欄） | 45 個 teacher 的 1035 維，只有 356,912 盤 |
| `features/se.parquet` | Phase 3 | Strength Estimator 74 維 |
| `humansl10_target/cache/{games_acts.npy, games_off.npy, games_meta.parquet}` | Phase 3 的 KataGo 補標（`p3_katago_test_backfill.py`） | 就是 `prep` 的輸出 |

- `games_meta`、`v2_f35`、`v2_m45_snapshot`、`se` 是這套程式算的（套件整理自原本的實驗腳本；原程式庫的紀錄：前處理、聚合、SE 特徵和實驗腳本逐位元組相同，標注只差浮點捨入）。`v2_f35_opponent` 是同一種標注＋聚合用在另一個顏色上（寫出它的那支腳本不在我們的備份裡，依據見「驗證」）。
- 用 `regenerate.sh` 可以從官方 SGF 重新產生這些檔，不需要資料集權限（但要自己下載 45 個 Leela Zero 網路與 `se_go.pt`，並且要 GPU）。**有資料集讀取權限時，直接下載算好的檔仍是最快的作法**（[docs/reproduce.md b.5](../../docs/reproduce.md#b5-從官方資料重新產生本隊資料集的特徵不下載)）。
- HumanSL shard（`humansl10_target/shard*`）的產生程式在 [`../humansl/`](../humansl/)（`regenerate_team_shards.sh`）。

## 內容

| 檔案 | 來源 | 用途 |
|---|---|---|
| `strength_predict/prep.py`、`gofeat.py`、`questions.py` | 原程式，未改 | 官方 CSV → `games_acts.npy`、`games_off.npy`、`games_meta.parquet`（訓練棋局依段位 D…6D、各 CSV 原順序，接著棋力測試 public、private） |
| `strength_predict/annotate.py`、`lz_policy.py`、`teachers.py` | 原程式，未改 | 每手 teacher 標注：對目標方每一手算 `actual`（實際落子機率）、`maximum`（最大機率）、`value`（勝率）；base35 用 FP32（關閉 TF32），extra10 用 CUDA FP16 autocast |
| `strength_predict/aggregate.py` | 原程式，未改 | 每盤 23 個統計 × teacher 數（f35 = 805 維、m45 = 1035 維；公式見 [docs/features.md](docs/features.md)） |
| `strength_predict/se_score.py`、`se_features.py` | 原程式，未改 | 每個局面的 SE 分數（`se_go.pt`）→ 每盤 74 維 |
| `strength_predict/assets.py` | 原程式，**刪掉**不屬於產生流程的子命令（見改動紀錄） | 下載 teacher 權重與 `se_go.pt` 並核對 sha256 |
| `strength_predict/__init__.py` | 原程式，未改 | |
| `assets/teachers.json` | 原登錄檔，**只留 base35 與 extra10**（45 個 teacher；順序 = 特徵欄順序） | |
| `assets/assets.json` | 原清單，留 `se_go.pt` 與官方資料的 sha256 | |
| `docs/features.md` | 原文件，刪掉 §4（`train` 的輸入維度） | 標注、23 個統計量、74 個 SE 特徵的定義 |
| `tests/` | 原測試，刪掉訓練／評估／預測的部分；`test_opponent_cache.py` 是我們加的 | CPU、合成資料 |
| `third_party/README.md`、`third_party/licenses/GPL-3.0-or-later.txt` | 原文件，未改（sha256 釘在 `SHA256SUMS_original.txt`，所以更新的授權資訊寫在本 README 的[第三方授權補充](#第三方授權補充2026-12)） | `lz_policy.py` 依 Leela Zero（GPL-3.0-or-later）的網路格式與前向計算重寫；SE 權重的出處 |
| `opponent_cache.py` | **我們寫的** | 對手方特徵用：把 `games_meta.parquet` 的 `color` 取反，其餘不變 |
| `regenerate.sh` | **我們寫的** | 依序執行全部步驟，輸出到 `ext/lz/` 與 Phase 3 的目錄 |
| `SHA256SUMS_original.txt` | | 複製進來的原檔（改動前）的 sha256 |

- 沒有複製：訓練／評估／預測（`train.py`、`evaluate.py`、`predict.py`；Phase 3 會下載本隊資料集的 `runs/m45se_*`，但沒有讀它們）、只用於測試棋局的 32 個 teacher、上傳本隊資料集的子命令。
- 程式不寫死任何路徑，所有輸入輸出都由命令列參數指定；`regenerate.sh` 把它們放在 `$AICUP_GO_ROOT` 底下。所以除了上面註明的刪減外，沒有改任何程式碼。

## 指令（`regenerate.sh` 的內容，依序）

工作目錄 `W=$AICUP_GO_ROOT/ext/strength_predict_work`，權重放在 `M=$AICUP_GO_ROOT/ext/strength_predict-artifacts/models/`（和本隊資料集的 `models/` 同一個排法）。

```bash
export PYTHONPATH=$PWD/external/strength_predict          # 在 repo 根目錄
cd $AICUP_GO_ROOT; M=ext/strength_predict-artifacts/models
python -m strength_predict.prep --train-dir data/raw/training --test-dir data/tests --out $W/cache                            # CPU
python -m strength_predict.assets fetch --dest $M --only base35 extra10 se                                                    # 45 個網路 + se_go.pt
python -m strength_predict.annotate --cache $W/cache --models-dir $M --set base35 --out $W/annotations/base35 --device cuda:0  # GPU
python -m strength_predict.aggregate --ann $W/annotations/base35 --teachers-set f35 --out $W/features/v2_f35.parquet --procs 8
python external/strength_predict/opponent_cache.py $W/cache $W/cache_opp                                                        # 對手方
python -m strength_predict.annotate --cache $W/cache_opp --models-dir $M --set base35 --out $W/annotations/base35_opp --device cuda:0
python -m strength_predict.aggregate --ann $W/annotations/base35_opp --teachers-set f35 --out $W/features/v2_f35_opponent.parquet --procs 8
for r in D C B A 1D 2D 3D 4D 5D 6D; do n=34688; [ $r = D ] && n=34720                                                        # m45 snapshot
  python -m strength_predict.annotate --cache $W/cache --models-dir $M --set extra10 --precision fp16 --device cuda:0 \
         --games train --ranks $r --limit-games $n --out $W/annotations/extra10/$r; done
python -m strength_predict.annotate --cache $W/cache --models-dir $M --set extra10 --precision fp16 --device cuda:0 --games test --out $W/annotations/extra10/TEST
python -m strength_predict.aggregate --ann $W/annotations/base35 $W/annotations/extra10 --teachers-set m45 --out $W/features/v2_m45_snapshot.parquet --procs 8
python -m strength_predict.se_score --cache $W/cache --model $M/se/se_go.pt --out $W/se_allpos --device cuda:0                  # GPU, half
python -m strength_predict.se_features --se-dir $W/se_allpos --meta $W/cache/games_meta.parquet --out $W/features/se.parquet --procs 8
```

- 或者：`bash external/strength_predict/regenerate.sh [prep fetch ann agg oppann oppagg place ann10 agg45 se placep3]`。`place` 把 `games_meta`、`v2_f35`、`v2_f35_opponent` 複製到 `ext/lz/`（`TEAM_FEATURES=generate bash scripts/retrain.sh 3` 會自動跑到這裡）；`placep3` 把 Phase 3 的輸入照本隊資料集的排法放到 `$T2P3_BASE/hf/`（用法與限制見 [docs/reproduce.md b.5](../../docs/reproduce.md#b5-從官方資料重新產生本隊資料集的特徵不下載)）。
- m45 snapshot 的棋局：每個段位訓練棋局的前 34,720 盤（D）／34,688 盤（其他段位），加上全部 10,000 盤棋力測試棋局，共 356,912 盤；這個規則和 Phase 3 存下的 `has_m45.npy` 逐盤相同（見「驗證」）。`aggregate` 只保留兩個標注資料夾都有的棋局，所以輸出就是 snapshot。
- 標注可續跑（已寫出的 chunk 會跳過）；多張 GPU 時每張跑一個程序，加 `--shards N --shard i`（`ANN_ARGS` 環境變數）。
- 規模（原始執行的紀錄）：base35 每一方 31,568 個 chunk、約 45 GB；extra10 snapshot 約 5 GB；`v2_f35` 3.4 GB、`v2_m45_snapshot` 1.9 GB、SE 分數 445 MB、`se.parquet` 227 MB。原始執行分散在多張 GPU 上，GPU 時間沒有紀錄。

## 需要的第三方權重

| 權重 | 來源 | 核對 |
|---|---|---|
| 45 個 Leela Zero 網路（base35 + extra10）[LeelaZero] | `assets fetch` 從 zero.sjeng.org 下載；分組與名稱來自 GoAIRatings 排行榜 | sha256 在 `assets/teachers.json`（下表只列前幾碼）。權重**授權未核驗**，本 repo 不附權重 |
| `se_go.pt`（Strength Estimator）[Chen2025SE] | 論文專案頁 `https://rlg.iis.sinica.edu.tw/papers/strength-estimator/assets/models/go.tar.gz` 裡的 `se_go.pt`（`assets fetch --only se` 自動取出） | sha256 `95fc295137b1fd09a0ec4d5cc79ed888f8c12d0ba6a77fea58b24efc3f418126`、97,033,576 B。權重**授權未核驗**（下載頁沒有寫授權）；它是不是 [Kuboki2025] 用的 r∞ 版本：待查 |

| # | id（欄名） | 集合 | GoAIRatings 分組 | 名稱 | 網路 hash（zero.sjeng.org 檔名，前 16 碼） | `.gz` sha256（前 12 碼） | 推論精度 |
|---|---|---|---|---|---|---|---|
| 1 | `D/model1` | base35 | D | LZ 012 0.1k | `eebb910dc02d5043` | `5f4e3173eba8` | fp32 |
| 2 | `D/model2` | base35 | D | LZ 013 0.1k | `1607dbea9c6f8f8e` | `de7e96e87ca0` | fp32 |
| 3 | `D/model3` | base35 | D | LZ 014 0.1k | `96bf20e75aeb80ff` | `d3f1efc198cf` | fp32 |
| 4 | `D/model4` | base35 | D | LZ 015 0.1k | `a0d3531fc3b7bb91` | `a6807bff4a9e` | fp32 |
| 5 | `D/model5` | base35 | D | LZ 016 0.1k | `fe7a6c2885c22dd0` | `c975fffd8209` | fp32 |
| 6 | `C/model1` | base35 | C | LZ 017 0.1k | `5bcb392e58191563` | `eb3d1a137935` | fp32 |
| 7 | `C/model2` | base35 | C | LZ 018 0.1k | `4701bb9fe03a8bda` | `b1a531e4869d` | fp32 |
| 8 | `C/model3` | base35 | C | LZ 019 0.1k | `e671af6f29f0acce` | `3daaf7fda71c` | fp32 |
| 9 | `C/model4` | base35 | C | LZ 020 0.1k | `251b7ca85b3fae0e` | `f83de51f87ad` | fp32 |
| 10 | `C/model5` | base35 | C | LZ 021 0.1k | `d11131e343aa37b3` | `0d339511f683` | fp32 |
| 11 | `B/model2` | base35 | B | LZ 026 | `0eb8b23b53daba4b` | `21e1cfc9a9e9` | fp32 |
| 12 | `B/model3` | base35 | B | LZ 031 | `6140dc2e8327c509` | `d60821271a47` | fp32 |
| 13 | `B/model4` | base35 | B | LZ 033 | `aaa33e89d06aeeb2` | `2cc6327b5722` | fp32 |
| 14 | `A/model1` | base35 | A | LZ 036 | `c99f1ae0531adc89` | `ebbf1fcdc253` | fp32 |
| 15 | `A/model2` | base35 | A | LZ 038 | `0c09415114c40d4d` | `cbd7e4e67734` | fp32 |
| 16 | `A/model3` | base35 | A | LZ 039 | `509e52021b827fcd` | `80a608dd4e14` | fp32 |
| 17 | `A/model4` | base35 | A | LZ 041 | `097deeb9da7eece3` | `b6ba5a3ec899` | fp32 |
| 18 | `A/model5` | base35 | A | LZ17 043 0.1k | `7fcf3c160712c9b8` | `2a95a8166551` | fp32 |
| 19 | `1D/model1` | base35 | 1D | LZ17 045 0.1k | `40b94cfed4f5387c` | `426c71c18611` | fp32 |
| 20 | `1D/model2` | base35 | 1D | LZ17 046 0.1k | `58da61769a5fb12f` | `79e47f7c2986` | fp32 |
| 21 | `1D/model3` | base35 | 1D | LZ17 047 0.1k | `830158693c473f9a` | `c0c99567a0f7` | fp32 |
| 22 | `1D/model4` | base35 | 1D | LZ17 051 0.1k | `fca07541ac1c113d` | `afad5b954c0a` | fp32 |
| 23 | `1D/model5` | base35 | 1D | LZ17 058 0.1k | `ed002cf36a2e3335` | `a67369f66d24` | fp32 |
| 24 | `2D/model1` | base35 | 2D | LZ17 057 0.1k | `c83e1b6e0ffbf8e6` | `0d021b331ab6` | fp32 |
| 25 | `2D/model3` | base35 | 2D | LZ17 062 0.1k | `0f54f73a7178683f` | `dd33317c401c` | fp32 |
| 26 | `2D/model4` | base35 | 2D | LZ17 066 0.1k | `714a9e64174a70e8` | `c8c5ed553ef3` | fp32 |
| 27 | `3D/model3` | base35 | 3D | LZ17 091 0.1k | `b3b00c6d75b4e749` | `605d86180636` | fp32 |
| 28 | `4D/model1` | base35 | 4D | LZ 071 | `257aeeb863dc51bf` | `ae884765f9fd` | fp32 |
| 29 | `4D/model2` | base35 | 4D | LZ 076 | `cde9c8d49612bb1a` | `12a6d200c084` | fp32 |
| 30 | `5D/model1` | base35 | 5D | LZ 081 | `5e8f3a94dd83e11a` | `28f16c1770a8` | fp32 |
| 31 | `5D/model2` | base35 | 5D | LZ 084 | `566f5276a42c166d` | `10d189109ae7` | fp32 |
| 32 | `6D/model1` | base35 | 6D | LZ 092 | `ae205d8b957e560c` | `923c76d0e15c` | fp32 |
| 33 | `6D/model2` | base35 | 6D | LZ 095 | `5b90bd32ccc835d8` | `ae442f258ef9` | fp32 |
| 34 | `6D/model3` | base35 | 6D | LZ 117 0.1k | `ba748d402af1bdd1` | `ef6c96bf750e` | fp32 |
| 35 | `6D/model4` | base35 | 6D | LZ 157 0.025k | `d351f06e446ba106` | `5fd5801221cf` | fp32 |
| 36 | `LZ 098` | extra10 | 7D | LZ 098 | `75603ad273561227` | `3e0ac6d39de9` | fp16-autocast |
| 37 | `LZ 111` | extra10 | 8D | LZ 111 | `e9c2c70b9346f18d` | `abead73fec53` | fp16-autocast |
| 38 | `LZ 122` | extra10 | 9D | LZ 122 | `c0cb605b3dfb366e` | `182bc4ffd2e6` | fp16-autocast |
| 39 | `LZ 127` | extra10 | 10D | LZ 127 | `3f6c8dd85e888bec` | `21bee6962d13` | fp16-autocast |
| 40 | `LZ 143` | extra10 | 11D | LZ 143 | `057adf2c59b6f884` | `4d3cd7553c6e` | fp16-autocast |
| 41 | `LZ bjiyxo 15b-195-184k quantized` | extra10 | 12D | LZ bjiyxo 15b-195-184k quantized | `92297ff22dfa781b` | `ef4940b1cc1c` | fp16-autocast |
| 42 | `LZ ELF v0` | extra10 | 13D | LZ ELF v0 | `62b5417b64c46976` | `34c81280184a` | fp16-autocast |
| 43 | `LZ 206` | extra10 | 14D | LZ 206 | `2d46c3273204ba8e` | `732229be158b` | fp16-autocast |
| 44 | `LZ17 234` | extra10 | 15D | LZ17 234 | `ac9bcd63cbeb31e4` | `5df476aa328c` | fp16-autocast |
| 45 | `LZ17 263` | extra10 | 16D | LZ17 263 | `0a47677f8247c032` | `f60130957c28` | fp16-autocast |

## 驗證（2026-12-01）

| 項目 | 結果 |
|---|---|
| 原測試（未刪減的原程式與原測試，在暫存目錄） | `tests/test_features.py` 4／4 OK；`tests/test_pipeline.py` OK（2,330 盤合成資料，含訓練、評估、預測），CPU |
| 本資料夾的測試（repo 內，CPU） | `python tests/test_features.py` 4／4 OK；`python tests/test_pipeline.py` OK；`python tests/test_opponent_cache.py` OK |
| `prep` 對真實資料 | 每個段位 CSV 前 25 盤、兩個棋力測試 CSV 各前 5 題（共 390 盤）：`games_meta` 的 11 個欄位與每盤著手，和本隊資料集的 `games_meta.parquet`、`games_acts.npy` 逐盤完全相同 |
| 對手方的定義 | 本隊資料集的 `v2_f35_opponent.parquet`：1,010,000 盤的 `nply` 100% 等於「另一個顏色的手數」，欄名與 `v2_f35.parquet` 相同；`opponent_cache.py` 依此重建 |
| m45 snapshot 的棋局 | 上面的規則和 Phase 3 存下的 `has_m45.npy`（1,010,000 盤）逐盤相同，共 356,912 盤 |
| `annotate`／`aggregate`／`se_score` 對真實權重 | **沒有驗證**：備份裡沒有 Leela Zero 權重與 `se_go.pt`，這次也不能連網下載。原程式庫的紀錄（真實權重、真實資料小量比對）：`annotate --set base35` CPU FP32 與原實驗 GPU FP32 最大絕對差 7.1e-6；`aggregate` 在 160 盤（35 teacher）與 128 盤（45 teacher snapshot）真實標注上與實驗用特徵檔逐位元組相同；`se_score` CPU float 與原實驗 GPU half 最大絕對差 0.0195（相關 0.999998）；extra10 的 FP16 路徑在原程式庫也沒有和原 snapshot 比對過 |

## 第三方授權補充（2026-12）

`third_party/README.md` 是複製進來的原檔（sha256 釘在 `SHA256SUMS_original.txt`，保持逐位元組相同），下表補上它沒有寫或已過時的部分；兩者不一致時以本表為準。全 repo 的外部模型總表在 [docs/models.md](../../docs/models.md)。

| 元件 | 上游與版本 | 程式授權 | 權重／資料授權 | 本 repo 的實際使用 |
|---|---|---|---|---|
| Leela Zero（`leela-zero/leela-zero`，`src/Network.cpp`） | https://github.com/leela-zero/leela-zero | GPL-3.0-or-later（全文 `third_party/licenses/GPL-3.0-or-later.txt`） | — | `strength_predict/lz_policy.py` 以 PyTorch 重寫其權重檔格式與前向計算（沒有逐字複製上游檔案）。`lz_policy.py` 的 sha256 釘在 `SHA256SUMS_original.txt`，所以檔頭沒有加註，出處與授權記在這裡 |
| Leela Zero 網路 base35（35 個）＋ extra10（m45 另加的 10 個：`LZ 098`、`LZ 111`、`LZ 122`、`LZ 127`、`LZ 143`、`LZ bjiyxo 15b-195-184k quantized`、`LZ ELF v0`、`LZ 206`、`LZ17 234`、`LZ17 263`） | https://zero.sjeng.org/（網路 hash 與 `.gz` sha256 見 `assets/teachers.json`） | — | **授權未核驗** | 比賽的最終版只讀本隊資料集中算好的特徵（間接）；`regenerate.sh` 重新產生時直接執行 |
| GoAIRatings（`breakwa11/GoAIRatings`） | https://github.com/breakwa11/GoAIRatings | MIT | — | 只引用排行榜的分組與名稱（`assets/teachers.json`） |
| Strength Estimator `se_go.pt`（Chen, Shih & Wu, ICLR 2025） | https://rlg.iis.sinica.edu.tw/papers/strength-estimator/（`go.tar.gz`，sha256 見 `assets/assets.json`） | — | **授權未核驗** | 最終版只讀算好的 `se.parquet`（間接）；`se_score.py` 重新產生時直接執行 |

## 改動紀錄（相對於原檔；原檔 sha256 在 `SHA256SUMS_original.txt`）

| 檔案 | 改動 |
|---|---|
| `strength_predict/assets.py` | 刪掉 `artifacts-fetch`／`artifacts-check`／`artifacts-upload` 三個子命令與它們的輔助函式（`ARTIFACTS`、`_hf`、`_artifacts`、`cmd_artifacts_*`；本隊資料集的上傳下載，不是產生流程）；`--only` 的選項刪掉 `test_only`；docstring 的 GROUP 同步 |
| `assets/teachers.json` | 只留 `base35`、`extra10` 的 45 筆（內容與順序不變）與 `feature_sets.f35`、`m45`；`_doc` 末尾加註「Trimmed copy」 |
| `assets/assets.json` | 內容不變（`se_go.pt` ＋ 13 筆官方資料）；`_doc` 末尾加註 |
| `docs/features.md` | 刪掉 §4（`train` 的輸入維度）與開頭清單裡 `train.py` 一行；其餘文字不變 |
| `tests/test_pipeline.py` | 刪掉第 5 段（訓練／評估／預測）、`train`／`predict` 的錯誤路徑、因此不用的 import 與變數；docstring 加註；其餘不變 |
| 其他 `strength_predict/*.py`、`tests/test_features.py`、`tests/synthetic.py`、`third_party/*` | 未改（逐位元組相同） |
| `opponent_cache.py`、`regenerate.sh`、`tests/test_opponent_cache.py`、本 README | 我們新寫的 |

- 原檔的 docstring 與註解沒有個人資訊，所以沒有改。
- 原程式庫的 README、`AGENTS.md`、`docs/assets.md`、`docs/status.md` 等沒有複製（含本隊內部的取得方式說明）；需要的內容已寫在本 README。
