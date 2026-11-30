#!/bin/bash
# Runs on the PACE login node (ssh gatech 'bash -s' < this file), after the code push in README.md.
# Run-length study of the live Decision Transformer: swap and combo augmentation at 10k, 20k, 30k and 50k updates.
# Two arrays of 7 LOVO folds on coc-gpu, one per augmentation, each in its own folds folder (no fold.json race with
# each other or with outputs/generalizability/folds). No holdout run.
set -euo pipefail
cd ~/scratch/cichlid-analysis
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR="$HOME/scratch/.uv-cache" UV_PYTHON_INSTALL_DIR="$HOME/scratch/.uv-python"
# Once on the login node, so the 14 array tasks do not rebuild the shared .venv at the same moment.
uv sync --frozen
uv run --frozen python -c "
import evaluation.generalizability as g
for name in g.RUN_LENGTH_MODELS:
    print('registered:', name, ' '.join(g.MODELS[name]['train'][-4:]))
"
uv run --frozen python -m evaluation.generalizability --list
echo '--- queue'; squeue -u "$USER" -h -o '%i %j %T %P'
if squeue -u "$USER" -h -o '%j' | grep -q cichlid-runlen; then echo 'ABORT: a cichlid-runlen job is already queued or running'; exit 3; fi
for AUG in swap combo; do
    MODELS="rl_dt_turns_live_${AUG}_len10k rl_dt_turns_live_${AUG}_len20k rl_dt_turns_live_${AUG}_len30k rl_dt_turns_live_${AUG}_len50k"
    FOLDS_DIR="outputs/generalizability/run_length/${AUG}/folds"
    ARGS=(-p coc-gpu --gres=gpu:1 -C cuda13 -t 8:00:00 --job-name "cichlid-runlen-${AUG}"
          --output "outputs/generalizability/run_length/slurm-${AUG}-%A_%a.out")
    mkdir -p "$FOLDS_DIR"
    MODELS="$MODELS" FOLDS_DIR="$FOLDS_DIR" sbatch --test-only "${ARGS[@]}" evaluation/generalizability.sbatch 2>&1 | tail -1
    MODELS="$MODELS" FOLDS_DIR="$FOLDS_DIR" sbatch "${ARGS[@]}" evaluation/generalizability.sbatch
done
squeue -u "$USER" -h -o '%i %j %T %P %r' | head -20
