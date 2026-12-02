#!/bin/bash
# Runs on the PACE login node (piped through ssh by push_and_submit.sh). Sets up the separate copy
# ~/scratch/cichlid-dt-updates (own .venv, own folds), picks the coc-gpu GPU option with the earliest estimated start,
# and submits two 7-task arrays: swap and combo, 4 run lengths each (10k, 20k, 30k, 50k updates). No holdout.
set -euo pipefail
cd ~/scratch/cichlid-dt-updates
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR="$HOME/scratch/.uv-cache" UV_PYTHON_INSTALL_DIR="$HOME/scratch/.uv-python"
# Pose tables of the 7 cross-validation videos, the same files the Modal runs used (pushed by push_and_submit.sh).
export DATA_DIR="$HOME/scratch/cichlid-dt-updates-data"
# The pose tables there are named by annotation id, so turn off DEFAULT_ALIASES (which map ids to raw file stems).
export ALIASES="0007_vid=0007_vid vid5-v07_d05=vid5-v07_d05 vid3-v13_d13=vid3-v13_d13 vid7-v02_d00=vid7-v02_d00 vid6-v18_d18=vid6-v18_d18"
mkdir -p outputs/generalizability
uv sync --frozen  # once, here: the array tasks share this .venv
uv run --frozen python -m evaluation.generalizability --list
models() { echo rl_dt_turns_live_"$1"_u10k rl_dt_turns_live_"$1"_u20k rl_dt_turns_live_"$1"_u30k rl_dt_turns_live_"$1"_u50k; }
uv run --frozen python -c "
import evaluation.generalizability as g
for name in '$(models swap) $(models combo)'.split():
    print(name, ' '.join(g.MODELS[name]['train'][-4:]))"

# Estimated start of one task for each GPU option on coc-gpu; the earliest wins (any CUDA 13 GPU is the fallback).
best_opt='--gres=gpu:1 -C cuda13'; best_start=''
for opt in '--gres=gpu:1 -C cuda13' '--gres=gpu:l40s:1' '--gres=gpu:a100:1' '--gres=gpu:h100:1' '--gres=gpu:h200:1' \
           '--gres=gpu:a40:1'; do
    # shellcheck disable=SC2086
    line=$(MODELS="$(models swap)" sbatch --test-only -p coc-gpu $opt -t 4:00:00 --array=0 \
           evaluation/generalizability.sbatch 2>&1 | tail -1 || true)
    start=$(sed -n 's/.* to start at \([0-9T:-]*\).*/\1/p' <<< "$line")
    echo "test-only [$opt]: ${start:-$line}"
    if [[ -n "$start" && ( -z "$best_start" || "$start" < "$best_start" ) ]]; then best_start=$start; best_opt=$opt; fi
done
echo "chosen: $best_opt (estimated start ${best_start:-unknown})"

# One array per augmentation, each with its own folds folder, so the two arrays never race on fold.json.
for aug in swap combo; do
    # shellcheck disable=SC2086
    MODELS="$(models $aug)" FOLDS_DIR="outputs/generalizability/dt_updates/$aug/folds" \
        sbatch --job-name="dt-$aug-updates" -p coc-gpu $best_opt -t 4:00:00 evaluation/generalizability.sbatch
done
squeue -u "$USER" -h -o '%i %j %T %P %r %S' | head -20
