#!/usr/bin/env bash
# Regenerate the per-game features of the team dataset that rank prediction reads, from the official data, instead of downloading them:
#   LZ35 (step 3, external/leelazero/build_lz_features.py):  ext/lz/{games_meta, v2_f35, v2_f35_opponent}.parquet
#   Phase 3 (step 4, train/rank_phase3/run_phase3.sh):       $T2P3_BASE/hf/cache/games_meta.parquet, hf/humansl10_target/cache/*,
#                                                            hf/features/{v2_f35, v2_f35_opponent, v2_m45_snapshot, se}.parquet
# with the strength_predict package of external/strength_predict (team code; README.md there):
#   prep     official CSVs -> work/cache/{games_acts.npy, games_off.npy, games_meta.parquet}                         CPU
#   fetch    45 Leela Zero networks (base35 + extra10, zero.sjeng.org) and se_go.pt (go.tar.gz of the SE project page), sha256 checked   network
#   (weights go to ext/strength_predict-artifacts/models/, the layout of the team dataset's models/ folder)
#   ann      annotate base35, labelled side (FP32, TF32 off) -> work/annotations/base35                                GPU
#   agg      aggregate f35 -> work/features/v2_f35.parquet                                                              CPU
#   oppann   opponent view of the cache (opponent_cache.py) + annotate base35 -> work/annotations/base35_opp               GPU
#   oppagg   aggregate f35 -> work/features/v2_f35_opponent.parquet                                                     CPU
#   ann10    annotate extra10 (CUDA FP16 autocast) on the snapshot games only: per rank the first 34,720 (D) / 34,688 (other
#            ranks) training games + all 10,000 rank-test games -> work/annotations/extra10/<rank>, extra10/TEST           GPU
#   agg45    aggregate base35 + extra10 with the m45 set -> work/features/v2_m45_snapshot.parquet (356,912 games)         CPU
#   se       se_score (se_go.pt, CUDA half, batch 4096) -> work/se_allpos; se_features -> work/features/se.parquet         GPU + CPU
#   place    copy games_meta / v2_f35 / v2_f35_opponent to ext/lz/
#   placep3  copy the Phase 3 inputs to the layout of the team dataset under $T2P3_BASE/hf/ (default $AICUP_GO_ROOT/t2p3_work/hf):
#            cache/games_meta.parquet, humansl10_target/cache/{games_acts.npy, games_off.npy, games_meta.parquet}, the four feature
#            parquets in features/, and the official test CSVs in data/test/
# Size of the original run (team notes): base35 annotations 31,568 chunks / 45 GB per side, extra10 snapshot about 5 GB, v2_f35 3.4 GB,
# v2_m45_snapshot 1.9 GB, SE scores 445 MB, se.parquet 227 MB; spread over several GPUs, GPU time not recorded.  Annotation is resumable
# (existing chunks are skipped) and can be split over GPUs with ANN_ARGS="--shards N --shard i" (one process per GPU, same --out).
# Phase 3 still needs the team runs runs/opponent_a1, runs/opponent_sel (their producer is not in our backups): docs/reproduce.md b.5.
# usage: AICUP_GO_ROOT=/path/to/workdir [DEVICE=cuda:0] [ANN_ARGS=...] [AGG_PROCS=8] [T2P3_BASE=...] bash external/strength_predict/regenerate.sh [STEP ...]
#        (default: all steps in the order above; the official CSVs are expected where scripts/retrain.sh step 1 puts them)
set -euo pipefail; source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/env.sh"; cd "$AICUP_GO_ROOT"
STEPS="${*:-prep fetch ann agg oppann oppagg place ann10 agg45 se placep3}"; on() { [[ " $STEPS " == *" $1 "* ]]; }
SP="$REPO/external/strength_predict"; export PYTHONPATH="$SP${PYTHONPATH:+:$PYTHONPATH}"
W=ext/strength_predict_work; M=ext/strength_predict-artifacts/models; DEV="${DEVICE:-cuda:0}"; AP=${AGG_PROCS:-8}; real_dir $W; real_dir ext/lz
on prep && { [ -f $W/cache/games_meta.parquet ] || $PY -m strength_predict.prep --train-dir data/raw/training --test-dir data/tests --out $W/cache; }
on fetch && $PY -m strength_predict.assets fetch --dest $M --only base35 extra10 se
on ann && $PY -m strength_predict.annotate --cache $W/cache --models-dir $M --set base35 --out $W/annotations/base35 --device $DEV ${ANN_ARGS:-}
on agg && { [ -f $W/features/v2_f35.parquet ] || $PY -m strength_predict.aggregate --ann $W/annotations/base35 --teachers-set f35 --out $W/features/v2_f35.parquet --procs $AP; }
if on oppann; then
  [ -f $W/cache_opp/games_meta.parquet ] || $PY "$SP/opponent_cache.py" $W/cache $W/cache_opp
  $PY -m strength_predict.annotate --cache $W/cache_opp --models-dir $M --set base35 --out $W/annotations/base35_opp --device $DEV ${ANN_ARGS:-}
fi
on oppagg && { [ -f $W/features/v2_f35_opponent.parquet ] || $PY -m strength_predict.aggregate --ann $W/annotations/base35_opp --teachers-set f35 --out $W/features/v2_f35_opponent.parquet --procs $AP; }
if on ann10; then
  X="--cache $W/cache --models-dir $M --set extra10 --precision fp16 --device $DEV"
  for r in D C B A 1D 2D 3D 4D 5D 6D; do
    n=34688; [ $r = D ] && n=34720
    $PY -m strength_predict.annotate $X --games train --ranks $r --limit-games $n --out $W/annotations/extra10/$r ${ANN_ARGS:-}
  done
  $PY -m strength_predict.annotate $X --games test --out $W/annotations/extra10/TEST ${ANN_ARGS:-}
fi
on agg45 && { [ -f $W/features/v2_m45_snapshot.parquet ] || $PY -m strength_predict.aggregate --ann $W/annotations/base35 $W/annotations/extra10 --teachers-set m45 --out $W/features/v2_m45_snapshot.parquet --procs $AP; }
if on se; then
  $PY -m strength_predict.se_score --cache $W/cache --model $M/se/se_go.pt --out $W/se_allpos --device $DEV
  [ -f $W/features/se.parquet ] || $PY -m strength_predict.se_features --se-dir $W/se_allpos --meta $W/cache/games_meta.parquet --out $W/features/se.parquet --procs $AP
fi
on place && { cp $W/cache/games_meta.parquet $W/features/v2_f35.parquet $W/features/v2_f35_opponent.parquet ext/lz/; ls -l ext/lz/; }
if on placep3; then
  B="${T2P3_BASE:-$AICUP_GO_ROOT/t2p3_work}/hf"; mkdir -p $B/cache $B/features $B/humansl10_target/cache $B/data/test
  cp $W/cache/games_meta.parquet $B/cache/
  cp $W/cache/games_acts.npy $W/cache/games_off.npy $W/cache/games_meta.parquet $B/humansl10_target/cache/
  cp $W/features/v2_f35.parquet $W/features/v2_f35_opponent.parquet $W/features/v2_m45_snapshot.parquet $W/features/se.parquet $B/features/
  cp data/tests/rank_prediction_test_public.csv data/tests/rank_prediction_test_private.csv data/tests/sample_submission_rank.csv $B/data/test/
  ls -l $B/features/
fi
log "strength_predict regenerate done: $STEPS"
