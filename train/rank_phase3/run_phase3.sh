#!/usr/bin/env bash
# Task 2 step 4: Phase 3 of the Task 2 model (HumanSL10 408-d + LZ35 + SE + m45 + opponent_a1 features; set attention x 2, LightGBM,
# XGBoost, CatBoost, fusion).  Code in train/rank_phase3/phase3_humansl/ (= the team handover except the BASE path line) + the two resource-only patches
# in train/rank_phase3/patched/ (made by make_patch.py / make_patch_trees.py).  We re-ran it once on a Colab L4, 11/21 03:27-09:08 (Colab log clock):
# STEP1 568 s, KataGo gate 32 s + backfill 2256 s, cache 84 s, LightGBM 7630 s (CPU), set attention 1521 + 1422 s, XGBoost 3288 s,
# CatBoost 1641 s, fusion 368 s (pack/logs/*.log of t2p3_stack_pack.tar.gz).  Needs a CUDA GPU (KataGo backfill, set attention,
# GPU tree builders), about 41 GB of disk under T2P3_BASE (pack/INVENTORY.txt: hf 29 GB, cache 11 GB) and READ ACCESS TO THE PRIVATE TEAM DATASET (huggingface-cli login; the code reads
# the token file of huggingface_hub).
# Order = the Colab jobs a_setup.sh -> b_step1.sh -> c_katago_cache.sh -> l_trees_lgbm.sh -> d6_train_fuse.sh -> e2_pack.sh; the original GPU
# sharing / VRAM waiting logic of d6 (another job ran on the same L4) is left out, the steps and their arguments are unchanged.
# Outputs used later (copied at the end): runs/T2P3/deliverables/{oof_probs_v3.npz, test_probs_v3.npz, metrics_v3.json, sub_task2_v3_humansl.csv},
#   runs/T2P3/cache/{val_questions_200k.npz, test_questions.npz}.  sha256 of the files we used: configs/sha256/task2_intermediate.sha256.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/env.sh"; cd "$AICUP_GO_ROOT"
export T2P3_BASE="${T2P3_BASE:-$AICUP_GO_ROOT/t2p3_work}"; B=$T2P3_BASE
mkdir -p $B/katago132 $B/katago $B/logs runs/T2P3/deliverables runs/T2P3/cache
ln -sfn "$REPO/train/rank_phase3/phase3_humansl" $B/code            # the scripts import their siblings from $T2P3_BASE/code
step() { local name=$1; shift; log ">>> $name start"; local t=$(date +%s); "$@"; log "<<< $name done ($(( $(date +%s)-t ))s)"; }
# --- A: KataGo v1.18.2 (CUDA 13.2 build) + HumanSL model b18c384nbt-humanv0 (sha256 as in a_setup.sh)
cd $B/katago132
ZIP=katago-v1.18.2-cuda13.2-cudnn9.24.0-linux-x64.zip
[ -f "$ZIP" ] || curl -fsSL --retry 5 -o "$ZIP" "https://github.com/lightvector/KataGo/releases/download/v1.18.2/$ZIP"
echo "f75ad848543014c3ff8df6e9d378efc078c07d458c5e6def06bbb5df8accb169  $ZIP" | sha256sum -c -
[ -x squashfs-root/usr/bin/katago ] || { unzip -o -q "$ZIP"; chmod +x katago; ./katago --appimage-extract > /dev/null; }
MODEL=$B/katago/b18c384nbt-humanv0.bin.gz
[ -f "$MODEL" ] || curl -fsSL --retry 5 -o "$MODEL" "https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.bin.gz"
echo "637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5  $MODEL" | sha256sum -c -
cd "$REPO/train/rank_phase3/phase3_humansl"
# --- B: HF download + HumanSL 408-d aggregation; the move cache needed by the KataGo step
step STEP1 $PY -u p3_download_and_agg.py
hf download StrengthPredict/strength_predict-artifacts --repo-type dataset --include "humansl10_target/cache/*" --local-dir $B/hf > /dev/null
# --- C: KataGo parity gate -> backfill of the 2,496 test games without HumanSL rows -> distribution audit -> feature cache
step GATE     $PY -u p3_katago_test_backfill.py --mode gate
step BACKFILL $PY -u p3_katago_test_backfill.py --mode backfill
step AUDIT    $PY -u p3_audit_backfill_dist.py
step CACHE    $PY -u p3_build_cache.py
# --- L: family B (LightGBM, CPU), original script
step TREES-LGBM $PY -u p3_train_trees.py --family lgbm --use-backfill
# --- D6: family A (set attention, 2 seeds), families D (XGBoost) and C (CatBoost) with the low-VRAM patch, fusion with the OOF dump patch
step SETATTN-s0 $PY -u p3_train_set_attn.py --seed 2026 --tag v3_s0 --use-backfill
step SETATTN-s1 $PY -u p3_train_set_attn.py --seed 2027 --tag v3_s1 --use-backfill
step TREES-XGBOOST  $PY -u "$REPO/train/rank_phase3/patched/p3_train_trees_lowvram.py" --family xgboost --use-backfill
export CB_GPU_RAM_PART=${CB_GPU_RAM_PART:-0.52}      # original value when the GPU is not shared
step TREES-CATBOOST $PY -u "$REPO/train/rank_phase3/patched/p3_train_trees_lowvram.py" --family catboost --use-backfill
step FUSE $PY -u "$REPO/train/rank_phase3/patched/p3_fuse_v3_dump.py"
# --- E: the files the stacks read (the original went through t2p3_stack_pack.tar.gz)
cd "$AICUP_GO_ROOT"
cp $B/deliverables/oof_probs_v3.npz $B/deliverables/test_probs_v3.npz $B/deliverables/metrics_v3.json $B/deliverables/sub_task2_v3_humansl.csv runs/T2P3/deliverables/
cp $B/cache/val_questions_200k.npz $B/cache/test_questions.npz runs/T2P3/cache/
sha256sum runs/T2P3/deliverables/* runs/T2P3/cache/*
