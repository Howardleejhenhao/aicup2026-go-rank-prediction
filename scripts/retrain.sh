#!/usr/bin/env bash
# Full retrain (rank prediction) in dependency order, one GPU, one job at a time.  GPU / multi-thread LightGBM runs are not
# bit-reproducible: the result is close to, not identical with, the uploaded file (docs/reproduce.md b.4).  Steps skip finished outputs.
#   1   official data -> data/proc (aicup_go.prepare: train_arrays, test_bundle, val_split)                   CPU
#   2   shape codes + move-only side caches nh_own / nh_opp / nht_opp                                         CPU
#   3   Leela Zero per-game vectors runs/HSL3/cache/lz* (team-restricted inputs, or regenerated; external/leelazero)  CPU
#   4   Phase 3 (train/rank_phase3/run_phase3.sh; team dataset access, ~6 h on a Colab L4)          GPU
#   5a  identifier families va vb vc vd ve vn vm vp (train.rank_identifier_votes.run_family)                 GPU
#   6   pseudo labels from vn + vm + vp (train.rank_identifier_votes.pseudo_labels)                          CPU
#   5b  identifier families vu vx vw (LZ35; vw uses the pseudo labels)                                       GPU
#   7   14 LightGBM stacks (configs/task2_stacks.json; train.rank_stack_lgbm.stack)                          CPU, 16 threads
#   8   TabICL input features vuwx / vnmp (train.rank_stack_lgbm.export_features)                            CPU
#   9   17 TabICL members (configs/task2_tabicl.json; train.rank_tabicl.member)                             GPU
#   10  twin prior: team HumanSL shard caches (TEAM-RESTRICTED download, or regenerated), trank cache, embeddings of the 3     GPU
#       player-identification HSL3 models m10_rw05 / m4_s3L224 / m13_s21 (scripts/download_weights.py --set task2_models), twin search
#   11  final assembly (inference.task2.tab_families + assemble_submission)                                 CPU
# TEAM_FEATURES=generate: steps 3 and 10 regenerate the team-dataset inputs from the official data instead of downloading them
#   (3: external/strength_predict/regenerate.sh, Leela Zero, GPU; 10: external/humansl/regenerate_team_shards.sh, KataGo HumanSL, GPU).
#   Phase 3 (step 4) is not switched: docs/reproduce.md b.5 lists how to feed it regenerated features.  Default: download.
# usage: AICUP_GO_ROOT=/path/to/workdir [GPU=0] bash scripts/retrain.sh [STEP ...]      (default: all; e.g. "7 8 9 11")
set -euo pipefail; source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; cd "$AICUP_GO_ROOT"
STEPS="${*:-1 2 3 4 5a 6 5b 7 8 9 10 11}"; on() { [[ " $STEPS " == *" $1 "* ]]; }; DEV=cuda:${GPU:-0}
mkdir -p runs/HSL3/cache runs/T2X/log runs/T2S runs/T2TAB
if on 1; then
  [ -f data/raw/training/train_6D.csv ] || tar -xJf data/raw/aicup2026_go_training_v1.1.tar.xz -C data/raw
  for z in id1 id2 rank; do [ -d data/tests_raw/x_$z ] || unzip -oq data/tests_raw/$z.zip -d data/tests_raw/x_$z; done
  mkdir -p data/tests; cp -n data/tests_raw/x_*/tests/*.csv data/tests/
  [ -f data/proc/meta.npz ] || $PY -m aicup_go.prepare.train_arrays --nproc $NPROC > runs/log_prep.txt 2>&1
  [ -f data/proc/test.pkl ] || $PY -m aicup_go.prepare.test_bundle > runs/log_test_bundle.txt 2>&1
  [ -f data/proc/val.pkl ] || $PY -m aicup_go.prepare.val_split > runs/log_val_split.txt 2>&1
fi
if on 2; then
  for s in train test; do [ -f runs/HSL3/extra_$s.npz ] || $PY -m aicup_go.prepare.shape_codes $s --nproc $NPROC; done
  for x in "train own nh_own" "train opp nh_opp" "test opp nht_opp"; do set -- $x; [ -f runs/HSL3/cache/$3_g.npy ] || $PY -m aicup_go.prepare.move_caches $1 $2 runs/HSL3/cache/$3; done
fi
GEN=$([ "${TEAM_FEATURES:-download}" = generate ] && echo 1 || echo 0)
if on 3 && [ $GEN = 1 ] && [ ! -f runs/HSL3/cache/lzt_opp.npy ] && [ ! -f ext/lz/v2_f35_opponent.parquet ]; then
  bash "$REPO/external/strength_predict/regenerate.sh" prep fetch ann agg oppann oppagg place | tee runs/HSL3/lz_regenerate.log
fi
on 3 && { [ -f runs/HSL3/cache/lzt_opp.npy ] || $PY -m external.leelazero.build_lz_features | tee runs/HSL3/lz_build.log; }
on 4 && bash "$REPO/train/rank_phase3/run_phase3.sh"
if on 5a; then for f in va vb vc vd ve vn vm vp; do $PY -m train.rank_identifier_votes.run_family $f --device $DEV; done; fi
on 6 && { [ -f runs/T2X/pseudo_nmp.npz ] || $PY -m train.rank_identifier_votes.pseudo_labels runs/T2X/pseudo_nmp.npz vn vm vp | tee runs/T2X/log/pseudo_nmp.log; }
if on 5b; then for f in vu vx vw; do $PY -m train.rank_identifier_votes.run_family $f --device $DEV; done; fi
if on 7; then for n in $(cfg task2_stacks.json '[s["name"] for s in d["stacks"]]'); do
  [ -f runs/T2S/$n/test_probs.npz ] && continue
  S="[s for s in d['stacks'] if s['name'] == '$n'][0]"
  nice -n 5 $PY -m train.rank_stack_lgbm.stack $n --families $(cfg task2_stacks.json "$S['families']") $(cfg task2_stacks.json "$S['options']") --jobs ${JOBS:-16} > runs/T2S/$n.log 2>&1
  log "$n $(tail -n 1 runs/T2S/$n.log)"
done; fi
if on 8; then for n in vuwx vnmp; do
  [ -f runs/T2TAB/feat_$n.npz ] || $PY -m train.rank_stack_lgbm.export_features $n --families $(cfg task2_tabicl.json "d['features']['$n']['families']") > runs/T2TAB/feat_$n.log 2>&1
done; fi
if on 9; then for n in $(cfg task2_tabicl.json '[m["name"] for m in d["members"]]'); do
  [ -f runs/T2S/$n/test_probs.npz ] && continue
  M="[m for m in d['members'] if m['name'] == '$n'][0]"
  nice -n 5 $PY -m train.rank_tabicl.member runs/T2TAB/feat_$(cfg task2_tabicl.json "$M['feat']").npz $n --ntrain $(cfg task2_tabicl.json "$M['ntrain']") \
     --seed $(cfg task2_tabicl.json "$M['seed']") $(cfg task2_tabicl.json "$M['extra']") --device $DEV > runs/T2TAB/$n.log 2>&1
  log "$n $(grep -h '^OOF' runs/T2TAB/$n.log)"
done; fi
if on 10; then
  MODELS="m10_rw05 m4_s3L224 m13_s21"; W=runs/T2X/twin; C=runs/HSL3/cache; mkdir -p $W
  mkdir -p runs/HSL3/log
  for s in shard0 shard1 shard2 shard3; do                      # the team HumanSL shard caches (training games + rank-test games)
    [ -f $C/${s}_x.npy ] && continue
    if [ $GEN = 1 ]; then bash "$REPO/external/humansl/regenerate_team_shards.sh" ${s#shard} > runs/HSL3/log/regenerate_$s.log 2>&1
    else $PY -m external.humansl.download_team_shards humansl10_target/$s/ > runs/HSL3/log/download_$s.log 2>&1; fi
    $PY -m external.humansl.build_cache ext/strength_predict-artifacts/humansl10_target/$s $C/$s --nproc $NPROC > runs/HSL3/log/build_$s.log 2>&1
    [ "${KEEP_PARTS:-0}" = 1 ] || [ $GEN = 1 ] || rm -rf ext/strength_predict-artifacts/humansl10_target/$s
  done
  [ -f $C/trank_x.npy ] || $PY -m train.twin_prior.trank_cache
  for n in $MODELS; do
    [ -f runs/HSL3/out/$n.pt ] || { echo "missing runs/HSL3/out/$n.pt (Task 1 model, scripts/download_weights.py)"; exit 1; }
    for s in 0 1 2 3; do [ -f $W/${n}_own_s$s.npz ] || $PY -m train.hsl3_identifier.embed runs/HSL3/out/$n.pt train $C/shard$s $W/${n}_own_s$s.npz --device $DEV; done
    [ -f $W/${n}_trank.npz ] || $PY -m train.hsl3_identifier.embed runs/HSL3/out/$n.pt test $C/trank $W/${n}_trank.npz --device $DEV
  done
  $PY -m train.twin_prior.twin_search $(cfg task2_final.json 'd["twin_file"]') $MODELS --device $DEV
fi
on 11 && { $PY -m inference.task2.tab_families; $PY -m inference.task2.assemble_submission --tag "$(cfg task2_final.json 'd["tag"]')_retrain"; }
log "retrain done: $STEPS"
