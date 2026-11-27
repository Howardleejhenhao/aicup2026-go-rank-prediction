#!/usr/bin/env bash
# Smoke test ("does every training step run") of the rank-prediction pipeline on a small subset of the real data.  NOT a retrain:
# 1-2 epochs, 30 trees, 2,000-row TabICL contexts; the printed scores mean nothing.  One GPU job at a time; every GPU process is capped at VRAM_GB.
#   identifier folds va f0/f1 (AdamW), vn f0 (Muon), vu f0 (Muon + LZ) with their vote files -> 3 stacks -> TabICL features,
#   2 TabICL members, family mean -> twin prior (trank cache, 3 player-identification HSL3 embedders, twin search)
# Root (read only; the test works in a symlink overlay $SMOKE_ROOT/t2):
#   SMOKE_T2_SUBSET   subset root made by tests/smoke/make_subset.py from a full AICUP_GO_ROOT
# TabICL loads tabicl-classifier-v2-20260212.ckpt through huggingface_hub: run once online, or point HF_HOME at a cache that
#   already holds models--jingang--TabICL (offline runs with HF_HUB_OFFLINE=1 fail with LocalEntryNotFoundError otherwise).
# usage: SMOKE_T2_SUBSET=... SMOKE_ROOT=/empty/dir [VRAM_GB=2.3] [THREADS=6] [CPUSET=0-5] bash scripts/smoke_test.sh
set -euo pipefail; source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
VRAM=${VRAM_GB:-2.3}; THR=${THREADS:-6}; CS=${CPUSET:-0-5}; SM=${SMOKE_ROOT:?set SMOKE_ROOT}; mkdir -p "$SM/logs"
LOG=$SM/logs; RES=$LOG/summary.tsv; fails=0; export OMP_NUM_THREADS=$THR MKL_NUM_THREADS=$THR PYTHONDONTWRITEBYTECODE=1
step() {  # step NAME CMD...   (log $LOG/NAME.log; one line per step in summary.tsv)
  local n=$1 t=$SECONDS rc=0; shift; echo "$(date -u +%T) >>> $n"
  taskset -c $CS "$@" > "$LOG/$n.log" 2>&1 || rc=$?
  printf "%s\t%s\t%ss\t%s\n" "$n" "$([ $rc = 0 ] && echo PASS || echo "FAIL rc=$rc")" $((SECONDS - t)) "$(tail -n 1 "$LOG/$n.log" | cut -c1-150)" | tee -a "$RES"
  [ $rc = 0 ] || fails=$((fails + 1)); return 0; }
M="$PY -m"

W=$SM/t2; [ -d $W ] || $PY "$REPO/tests/smoke/overlay.py" "${SMOKE_T2_SUBSET:?}" $W; export AICUP_GO_ROOT=$W; cd $W
rm -rf runs/T2X/id?_f* runs/T2X/v?_*_f*.npz runs/T2S/*smk* runs/T2TAB/feat_smk.npz runs/T2X/twin runs/HSL3/cache/trank_*
step t2_identifier_va $M train.rank_identifier_votes.run_family va --folds 0 1 --epochs 2 --vram $VRAM
step t2_identifier_vn $M train.rank_identifier_votes.run_family vn --folds 0 --epochs 2 --bs 64 --vram $VRAM --threads $THR
step t2_identifier_vu $M train.rank_identifier_votes.run_family vu --folds 0 --epochs 1 --bs 64 --vram $VRAM --threads $THR
for spec in "s3_smk -" "s5_smk --per-family" "s8_smk --rank-head"; do set -- $spec; x=""; [ "$2" = - ] || x=$2
  step t2_stack_$1 $M train.rank_stack_lgbm.stack $1 --families va $x --jobs $THR --trees 30; done
step t2_tab_features $M train.rank_stack_lgbm.export_features smk --families va
for s in 0 1; do step t2_tabicl_s$s $M train.rank_tabicl.member runs/T2TAB/feat_smk.npz tab_smk_s$s --ntrain 2000 --nest 2 --seed $s --chunk 1000 --frac 0.28 --device cuda:0; done
step t2_tab_family $M inference.task2.tab_families --name tabfam_smk --members tab_smk_s0 tab_smk_s1
step t2_trank_cache $M train.twin_prior.trank_cache
mkdir -p runs/T2X/twin
for n in m10_rw05 m4_s3L224 m13_s21; do
  for s in 0 1 2 3; do step t2_twin_embed_${n}_s$s $M train.hsl3_identifier.embed runs/HSL3/out/$n.pt train runs/HSL3/cache/shard$s runs/T2X/twin/${n}_own_s$s.npz --vram $VRAM; done
  step t2_twin_embed_${n}_trank $M train.hsl3_identifier.embed runs/HSL3/out/$n.pt test runs/HSL3/cache/trank runs/T2X/twin/${n}_trank.npz --vram $VRAM
done
step t2_twin_search $M train.twin_prior.twin_search runs/T2X/twin/twin_smk.npz m10_rw05 m4_s3L224 m13_s21
echo "--- summary ($RES)"; cat "$RES"
[ $fails = 0 ] && echo SMOKE_OK || { echo "SMOKE_FAILED ($fails step(s))"; exit 1; }
