# Live Decision Transformer: run length, reward, opening threshold and missed bouts (2026-12-01 to 12-02)

All scores are F1@50 (and frame metrics) on the fold test video, mean of the 7 leave-one-video-out folds, unless
the row says holdout (`0028_vid`, trained on all 7 cross-validation videos). Reference: `xgboost_turns_live` 0.805
on the 7 folds, 0.757 on the holdout. "Missed bout": an annotated bout with no predicted frame. Folder per step
below; the scripts are in `experiments/run_length/`.

| step | folder | 7-fold F1@50 | missed bouts (of 575) |
|---|---|---|---|
| combo augmentation, 10k / 20k / 30k / 50k updates (PACE) | `dt_updates/` | 0.701 / 0.753 / 0.766 / 0.770 | 159 → 85 |
| swap augmentation, same lengths (PACE) | `dt_updates/` | 0.721 / 0.741 / 0.745 / 0.760 | 145 → 94 |
| combo 50k, opening threshold −0.5 … 1.0 (no retraining) | `open_margin_combo50k/` | 0.782 … 0.767 | 73 … 93 |
| combo 50k + missed-bout reward penalty 50 (Modal) | `miss_cost/` | 0.748 | 98 |
| combo 50k, background margin 60 s instead of 290 s | `margin60/` | 0.771 | 88 |
| combo 50k, positive-label reward, penalty 50, discount 0.99 | `posreward/` | 0.779 | 84 |
| the same, opening threshold 0 | `posreward_open0/` | 0.781 | 80 |
| + recovery training (`--recovery-variants 4 --recovery-miss-prob 0.5`) | `recover/` | 0.744 | 25 |
| + opening loss weight 3 (**selected**) | `recover/` | 0.739 | 23 |
| selected, spans under 3 s removed | `recover/` | **0.812** | 23 |

Holdout `0028_vid`: selected as trained 0.737; with spans under 3 s removed **0.841** (83 bouts, 81 spans; frame
precision 0.932, recall 0.810). Earlier live DT (`rl_dt_turns_live_combo`) 0.762, `xgboost_turns_live` 0.757.

## What we learned

- **Longer training helps up to about 20–30k updates**, then levels off (`dt_updates/f1_vs_run_length.png`).
- **The misses were not caused by the model's own label history** (`feedback_diagnostic/`): with the annotation as
  history, only 2 of 88 missed bouts would open; inside them the circling logit advantage peaked at a median of −4.8.
  Reward terms (missed-bout penalty, positive-label reward) and the opening threshold moved little, because the
  reward reaches the DT only through its return token.
- **The DT had never been trained to open a bout late.** Its history input is "circling" inside every annotated bout
  except at the first step, so after a missed start the training data said "stay off". Recovery variants whose
  history leaves bouts out, with the annotation as targets, fixed this: missed bouts 80 → 23, on `0037_vid` 35 → 1
  (XGBoost: 43 and 2), frame recall 0.857 → 0.925 at unchanged precision.
- **The cost is short spans**: 111 spans under 3 s (none before), from bouts split by brief dips and short false
  alarms. The annotation protocol counts a bout only if it lasts at least 3 s
  (`ground_truth_annotations/README.md`, rule 6), so dropping shorter spans removes no correct detection up to 3 s
  (`recover/`, threshold table in the PR) and gives 0.812 on the folds and 0.841 on the holdout.

## Caveats

- **Latency.** The DT looks 4 s ahead (`--window-steps 8`). Reporting a span only once it has lasted 3 s adds up to
  3 s, about 7 s in total, beyond the 4 s live budget that `xgboost_turns_live` meets. A matched-latency version
  (1 s look-ahead + 3 s minimum) needs a retrain.
- **Single seeds.** Run-to-run variation of the 7-fold mean has been about ±0.015.
- The combo 50k baseline ran on PACE; the later arms on Modal (L40S). Earlier the two gave identical results on 5 of
  6 folds.
