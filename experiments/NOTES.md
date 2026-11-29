### Iteration 1 — DT recovery from noisy action histories

Iteration 0 scored 0.7505 F1@50 and 0.8844 frame F1, with more predicted than annotated spans on five of six videos.
Five of 16 DT variants now pair corrupted histories with expert targets at return zero, the return used in live rollout.
The other variants retain their usual targets, and this run keeps the iteration 0 look-ahead and augmentation settings.
A causal proxy score at or below 0.7505 would refute the proposed improvement, and the benchmark bar is above 0.793.

### Iteration 2 — Higher DT threshold for opening a bout

Iteration 1 added spans on all six videos and dropped to 0.7101 F1@50 despite higher frame F1, so this run uses iteration 0 training settings.
The live policy opens a bout above a 0.7 logit advantage and continues above zero, targeting false starts and weak restarts within the 4 s look-ahead.
A causal proxy score at or below 0.7505 refutes the improvement hypothesis. The target remains above 0.793.

### Iteration 3 — DT loss weighting for short pauses

Iteration 2 scored 0.7526 F1@50. The seven-fold error analysis identified merges across pauses of about 2 s or less.
The DT gives five times the loss weight to background targets in annotated gaps of one to four steps, using iteration 2's look-ahead, opening margin, and augmentation.
A causal proxy score at or below 0.7526 at the reported precision refutes the improvement hypothesis. The benchmark bar is above 0.793.
