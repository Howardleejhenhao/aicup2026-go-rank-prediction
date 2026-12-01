#!/usr/bin/env bash
# Regenerate the team HumanSL shards humansl10_target/shard{0..3} (training games + the 10,000 rank-test games; input of step 10 and of
# Phase 3) from the official data, instead of downloading them from the private team dataset.  Same engine and settings as the team shards
# (their config.json): KataGo v1.18.2 + b18c384nbt-humanv0 (external/katago/download.sh), 10 profiles preaz_10k..preaz_9d, 1 visit, raw
# policy, japanese rules, komi 6.5, side-to-move winrate, vertically mirrored board; all moves of the SGF colour label of the labelled
# player, HD>=2 games included (annotate.py --side label).  Output = the file layout of the team dataset:
#   $AICUP_GO_ROOT/ext/strength_predict-artifacts/humansl10_target/shard<k>/part_<a>_<b>.npz  (32-game chunks of the team game ids,
#   shard = chunk % 4; rank-test game i has id 1,000,000 + i)
# after which `TEAM_FEATURES=generate bash scripts/retrain.sh 10` only builds the caches runs/HSL3/cache/shard<k>_{g,off,t,x}.npy.
# GPU.  Size: about 1.1e9 HumanSL evaluations (1,010,000 games x ~110 moves of one side x 10 profiles); our pool-2 annotation with the same
# code ran at about 1,580 evaluations/s on one Colab L4 (2 KataGo processes), i.e. roughly 190 L4-hours for all four shards (extrapolated).
# Resumable: finished annotate_shards outputs are skipped.
# usage: AICUP_GO_ROOT=/path/to/workdir bash external/humansl/regenerate_team_shards.sh [SHARD ...]      (default 0 1 2 3)
#   PROCS    KataGo processes sharing the GPU (default 2)
#   ANN_ARGS extra arguments for annotate.py (e.g. "--threads 48 --batch 64 --inflight 192", the defaults)
set -euo pipefail; source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/env.sh"; cd "$AICUP_GO_ROOT"
SHARDS="${*:-0 1 2 3}"; W=runs/HSL_regen; OUT=ext/strength_predict-artifacts/humansl10_target
bash "$REPO/external/katago/download.sh"
real_dir "$W"; real_dir "$OUT"
[ -f $W/games/ranktest_shard3.npy ] || $PY -m external.humansl.shard_games $W/games
for k in $SHARDS; do
  [ -f $OUT/shard$k/.complete ] && { log "shard$k already regenerated"; continue; }
  log "shard$k: annotate (training games, rank-test games)"
  $PY -m external.humansl.annotate_shards train $W/games/train_shard$k.npy $W/raw_train$k --shard 192 --procs ${PROCS:-2} -- --side label ${ANN_ARGS:-}
  $PY -m external.humansl.annotate_shards test $W/games/ranktest_shard$k.npy $W/raw_rank$k --shard 192 --procs ${PROCS:-2} -- --side label ${ANN_ARGS:-}
  log "shard$k: team layout"
  $PY -m external.humansl.to_shards $W/raw_train$k $OUT --src train --side label --team-layout --games $W/games/train_shard$k.npy
  $PY -m external.humansl.to_shards $W/raw_rank$k $OUT --src test --side label --team-layout --gidx-offset 1000000 --games $W/games/ranktest_shard$k.npy
  touch $OUT/shard$k/.complete
done
log "regenerated HumanSL shards: $SHARDS -> $OUT"
