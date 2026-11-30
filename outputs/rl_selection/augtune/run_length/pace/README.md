# Run-length study on PACE

Live Decision Transformer, 15-frame steps, swap or combo augmentation, 10k / 20k / 30k / 50k updates (each with
its own cosine learning-rate schedule). Full-video F1@50 and frame-F1 on each fold's test video every 2,500
updates (logged only: nothing is chosen with it). 7 leave-one-video-out folds, no holdout run.
Models: `evaluation/generalizability.py` RUN_LENGTH_MODELS (branch `dt-combo-folds`).

Each array task runs the 4 run lengths of one augmentation for one fold: 110k updates in total, about 30–45 min on
one A100/L40S-class GPU. The two arrays (swap, combo) run in parallel, in separate folds folders.

Run these from the worktree `.claude/worktrees/dt-combo` on your machine.

1. Push the code. Files that differ are copied (by checksum); the PACE files they replace go to
   `~/scratch/cichlid-analysis-code-backup-20261201/` first. Nothing under `outputs/` or `data/` is touched.

   ```
   rsync -av --checksum --files-from=outputs/rl_selection/augtune/run_length/pace/push_files.txt \
       --backup --backup-dir=../cichlid-analysis-code-backup-20261201 ./ gatech:scratch/cichlid-analysis/
   ```

2. Check the code and submit the two arrays (runs `uv sync --frozen` once on the login node first):

   ```
   ssh gatech 'bash -s' < outputs/rl_selection/augtune/run_length/pace/remote_submit.sh
   ```

3. When both arrays have finished, copy the results back:

   ```
   rsync -av gatech:scratch/cichlid-analysis/outputs/generalizability/run_length/ \
       /Users/ding/omscs-rs/cichlid-analysis/outputs/generalizability/run_length/
   ```

Each fold folder has `fold.json`, `run.log`, the predictions, and `<model>/training_curve.csv` (columns
`heldout_f1@50` and `heldout_frame_f1` every 2,500 updates).
