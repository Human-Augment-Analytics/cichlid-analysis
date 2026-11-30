# Why the 30k-update run shows no double descent (fold 0031_vid)

Model: `rl_dt_turns_live_combo` (live Decision Transformer, combined augmentation). Runs: Modal batches `dt-combo`
(10,000 updates) and `dt-combo-30k` (30,000 updates), 2026-11-30.

## Terms

- **Update**: one optimizer step on 128 windows of 64 steps (8,192 targets).
- **Step**: 15 frames (0.5 s).
- **Variant**: one of 16 label copies of each video. Variant 0 is the annotation. Variants 1–15 have more and more
  random label errors, and a "return" number that tells the model how bad the copy is.
- **Held-out loss**: weighted cross-entropy on 512 fixed windows of the test video, every 250 updates, dropout off.
- **Pass**: one time through all training targets.
- **Double descent**: held-out error falls, rises, then falls again. It is reported mainly when a model can just fit
  every noisy training target exactly.

## Results

| | 10k updates | 30k updates |
|---|---|---|
| Lowest held-out loss (update) | 0.0328 (1,250) | 0.0328 (1,250) |
| Held-out loss at the end | 0.0412 | 0.0468 |
| Training loss at the end | 0.0156 | 0.0113 |
| F1@50 | 0.586 | 0.757 |
| Recall / precision | 0.673 / 0.841 | 0.816 / 0.855 |
| Predicted spans (64 annotated) | 35 | 47 |

## Finding 1: the conditions for double descent are not present

- **The model is too small to memorise the data.** It has 720,898 parameters. The training data is 1,313,786 steps
  × 16 variants = 21.0M targets. Training loss is 0.011 at 30k updates (not near 0), and accuracy is 0.9946.
- **There are few passes.** 30k updates = 11.7 passes, 10k = 3.9, and the loss minimum (update 1,250) = 0.5.
  Double descent over training time is usually reported after hundreds to thousands of passes.
- **Regularisation is on.** Weight decay 1e-4, dropout 0.1, gradient clipping at norm 1, a mirrored copy and 2
  transformed copies of every video, and a cosine learning rate that falls to 0.1× its peak.
- **Label noise is small.** 1.5% of targets differ from the annotation (2.9% in the noisiest variant). Only 0.28% of
  targets differ from the label before them, and the model gets that earlier label as an input.

## Finding 2: the held-out loss does not track F1@50

- The loss scores all 16 variants, including random label errors that no model can predict. Prediction uses only
  variant 0 (return token 0).
- From update 1,250 to 30,000 the loss rose 43% while recall, F1@50 and the number of predicted spans all improved.
  This fits a model that becomes over-confident on the unpredictable label changes while its decisions get better.
  This was not measured directly: the trained models stayed on Modal.
- The holdout run (all 7 cross-validation videos for training) has its lowest loss at update 7,000 and no clear
  rise after it. With more training data, the rise goes away.

## Finding 3: the 30k run has a different schedule, not the same schedule run for longer

The cosine schedule spans the whole run, so the learning rate at a given update depends on the run length:

| Update | 10k run | 30k run |
|---|---|---|
| 1,250 | 0.97× peak | 1.00× peak |
| 5,000 | 0.55× | 0.94× |
| 10,000 | 0.10× | 0.78× |

The extra updates at a high learning rate can explain the higher F1@50 on their own.

## Finding 4: how to test for double descent properly

On one fold:

1. Use a constant learning rate, no weight decay, no dropout, and the mirror copy only.
2. Use fewer targets (2 training videos, or 4 variants), or a larger model (token width 256, 6 blocks, about 5M
   parameters).
3. Train for 200k updates and save a checkpoint every 10k updates.
4. At each checkpoint, measure rollout F1@50 and the variant-0 held-out loss.

Cost on one L40S: about 20 min of training plus 10–20 min of scoring at the current size. The larger model takes
about 80 min, so both together take about 2 hours of GPU time.

## Consequence for choosing a run length

Do not choose the run length from this held-out loss: it rose while F1@50 also rose. Use the variant-0 loss or
rollout F1@50 instead. Measure it on a validation video taken out of the training videos, not on the fold's test
video.
