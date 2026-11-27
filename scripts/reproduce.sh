#!/usr/bin/env bash
# Byte-exact reproduction of the Task 2 upload (submission_rank_bag14_tabfam2_half.csv) from the saved base predictions.  CPU, ~20 s, < 1 GB.
#   1. sha256 of the 67 inputs (configs/sha256/task2_reproduce_inputs.sha256; SKIP_INPUT_SHA=1 skips; without the Task 1 file
#      runs/HSL3/out/m9_nohsl.npz run `python -m inference.task2.val_players_file` first and set SKIP_INPUT_SHA=1)
#   2. inference/task2/tab_families.py (17 TabICL members -> 2 families), inference/task2/assemble_submission.py (28 bases, prior, twin)
#   3. sha256 of the 6 outputs (configs/sha256/task2_reproduce_outputs.sha256), the CSV = the uploaded file
# usage: AICUP_GO_ROOT=/path/to/workdir bash scripts/reproduce.sh
set -euo pipefail; source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; cd "$AICUP_GO_ROOT"
for n in $(cfg task2_final.json 'list(d["tab_families"])') $(cfg task2_final.json 'd["tag"]'); do real_dir runs/T2S/$n; done
if [ "${SKIP_INPUT_SHA:-0}" != 1 ]; then log "input sha256"; sha256sum --quiet -c "$REPO/configs/sha256/task2_reproduce_inputs.sha256"; log "inputs OK"; fi
t0=$(date +%s)
$PY -m inference.task2.tab_families
TAG=$(cfg task2_final.json 'd["tag"]')
$PY -m inference.task2.assemble_submission > runs/T2S/$TAG.log 2>&1; tail -n 1 runs/T2S/$TAG.log
log "elapsed $(( $(date +%s) - t0 )) s"
sha256sum -c "$REPO/configs/sha256/task2_reproduce_outputs.sha256"
echo "REPRO_TASK2_OK sha256 $(cfg task2_final.json 'd["expected"]["sha256"]')"
