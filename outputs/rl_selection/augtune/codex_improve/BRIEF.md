You are investigating how to improve a live (real-time, causal, about 4 s latency) circling detector for pairs of
cichlid fish. The model is the Decision Transformer (DT) in `models/rl_deep/dt.py` of this repository (worktree
`/Users/ding/omscs-rs/cichlid-analysis/.claude/worktrees/dt-combo`, branch `dt-combo-folds`). This is an
INVESTIGATION ONLY: read code and data, run small local CPU checks if useful (Python:
`/Users/ding/omscs-rs/cichlid-analysis/.venv/bin/python` with `PYTHONPATH=.`; each check under about 5 minutes,
`RL_DEVICE=cpu`). Do not edit or commit anything. Your final message is the report.

## The user's direct question
Is the model size too large currently? Answer this first, with numbers.

## Facts so far (all on the 7 leave-one-video-out folds; held-out video 0028_vid is the final test)
- Score: F1@50 (span-level F1 at IoU >= 0.5) is the main metric; frame-F1 second.
- Bar to beat: `xgboost_turns_live` (causal XGBoost, same features) 7-fold F1@50 0.805 (SD 0.083), frame-F1 0.915,
  frame recall 0.910, precision 0.925. Holdout 0028_vid: 0.757.
- DT variants, 7-fold F1@50: `rl_dt_turns_live_swap` 0.725 (recall 0.761); `rl_dt_turns_live_combo` 0.701
  (SD 0.102, recall 0.715, precision 0.911); combo holdout 0028_vid 0.762. Per fold combo / xgboost_turns_live:
  0007 0.719/0.746, 0031 0.586/0.746, 0037 0.568/0.892, vid3 0.730/0.878, vid5 0.867/0.900, vid6 0.684/0.774,
  vid7 0.753/0.697. The DT's main gap is recall (missed spans), not precision.
- On the 6-video proxy (fold-1 OOF, `outputs/rl_selection/codex_loop/bench.py`), swap and combo augmentation both
  scored about 0.80, but on 7 folds they score 0.70-0.73: the proxy over-predicts.
- Default DT: token width 128, 3 blocks, 4 heads, context 64 steps, window 8 steps, dropout 0.1, weight decay
  1e-4, lr 3e-4 cosine to 0.1x, 10k updates of 128 windows, 16 label variants per video. 720,898 parameters;
  1.31M training steps x 16 variants = 21M targets (with augmentation). Training on an L40S: about 60 s.
- Loss curves (`outputs/generalizability/modal/dt-combo/folds/*/*/rl_dt_turns_live_combo/training_curve.csv`, and
  `.../holdout/...`): the loss on the fold's test video is lowest at 1,250-2,250 updates in 5 of 7 folds, then
  rises; training loss keeps falling. BUT that held-out loss does not track F1@50: on 0031_vid, 30k updates
  (cosine stretched) gave F1@50 0.757 vs 0.586 at 10k while the held-out loss rose 43%.
- Double-descent test on 0031_vid (`outputs/rl_selection/augtune/double_descent/FINDINGS.md`, curves in
  `outputs/generalizability/modal/dt-double-descent/folds/*/0031_vid/*/training_curve.csv` with columns
  heldout_f1@50 every 10k): no regularisation, 200k updates, base (0.72M) and large (4.99M, width 256, 6 blocks).
  No second descent; held-out F1@50 noisy 0.62-0.76; the large model is not better.
- Earlier searches: `outputs/rl_selection/augtune/LEDGER.md` (augmentation screen; 8 random hyperparameter
  settings, several much worse, best hp06 width 192 / hp01 width 128 4 blocks, none beat untuned swap) and
  `outputs/rl_selection/codex_loop/LEDGER.md` (10 earlier Codex iterations on the DT). Read both before
  proposing anything, so you do not repeat what failed.
- Boosted FQI (`models/rl_fqi`, XGBoost-based offline RL) with turns features: 7-fold 0.792 (non-live features).

## What to deliver (a concise report, plain language, define any term you use)
1. Model size: is 0.72M parameters too large, too small, or not the limiting factor? Use the evidence above (large
   model not better; hp search widths 96/128/192; parameter count vs data; how fast the held-out loss turns up;
   variance across folds and seeds) and anything you can check cheaply. If you think smaller could help, say how
   small and why, and what the risk is.
2. The most likely reasons the DT trails XGBoost on recall (check the code: the bout-open margin, the decoder /
   rollout, return conditioning, label variants, context length, input features, normalisation, the loss weights).
   Look at the fold predictions vs ground truth if useful (predictions under
   `outputs/generalizability/modal/dt-combo/folds/rl_dt_turns_live_combo/<video>/predictions/`, ground truth via
   `evaluation/evaluate.py` read_ground_truth).
3. A ranked list of at most 6 concrete experiments to improve 7-fold F1@50, each with: the change (flags or code),
   why it should help, expected effect, cost on one L40S GPU (one 7-fold run of the default takes about 10 min of
   GPU), and how to choose any setting WITHOUT using the folds' test videos (for example a validation video taken
   out of each fold's training videos). Prefer experiments that measure F1@50, not the loss.
4. Anything in the evaluation set-up that makes the comparison with XGBoost unfair or noisy.
