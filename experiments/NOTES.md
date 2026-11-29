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

### Iteration 4 — More quiet background in DT training

Short-pause weighting scored 0.7491 F1@50, so iteration 4 uses iteration 2 as its control.
Widen the event margin from 30 to 290 s to expose the DT to more of the background it sees live.
The retained circling share falls from 27.8–31.6% to 12.3–14.1%, and all three folds retain the 64-step training context.
A causal proxy score at or below 0.7526 refutes the predicted F1@50 gain. Beating the benchmark requires a score above 0.793.

### Iteration 5 — DT inference on original and mirrored observations

Iteration 4 raised mean F1@50 to 0.7617, while frame recall fell to 0.831 overall and 0.707 on 0037_vid.
Average the DT logits from both orientations to reduce direction-dependent misses and false starts. Both views share one action history and the same eight-step window, with iteration 4's training and opening threshold.
A causal proxy score at or below 0.7617 refutes the predicted gain. The benchmark bar is above 0.793.

### Iteration 6 — DT loss weighting at bout starts

Iteration 5 reached 0.7679 F1@50 with frame precision of 0.920 and recall of 0.809, and predicted fewer bouts than annotated on four of six videos.
Give four times the training weight to opening actions at annotated bout starts so rare opening decisions have more influence on the loss. Keep iteration 5's augmentation, eight-step window, mirrored inference and opening threshold.
A causal proxy score at or below 0.7679 refutes the predicted gain. The benchmark bar is above 0.793.

### Iteration 7 — DT opening on consecutive positive scores

Iteration 6 raised frame recall to 0.845 and lowered F1@50 to 0.7579, so iteration 5 is the control for this run.
Keep the 0.7 immediate opening margin and allow two consecutive positive logit advantages to open on the second step.
The previous advantage is already available within the 4 s limit. Repeated weak evidence can recover a bout while an isolated weak score leaves it closed.
A causal mean F1@50 at or below 0.7679 refutes the predicted gain. The benchmark bar is above 0.793.

### Iteration 8 — DT action history dropout

Iteration 7 added at most one predicted bout per video and fell to 0.7654 F1@50, so iteration 5 is the control.
During training, independently mask the previous-action embedding of each token with probability 0.5. Inference uses the full action history and iteration 5's settings.
The mask gives the observation and return tokens more influence on training, which could help the DT recover missed bouts and separate bouts across short pauses.
A causal mean F1@50 at or below 0.7679 refutes the predicted gain. The benchmark bar is above 0.793.

### Iteration 9 — DT context sampling by track count

Iteration 8 fell to 0.7478 F1@50. The partial rerun of iteration 5 found all 40 false spans where at least two fish were tracked.
In the ordinary sampler, weight each window by the average of its step weights. Give unreviewed background below 1.5 tracked fish weight 0.2 and all other steps weight 1.
This directs more training toward distinguishing bouts from two-fish background while keeping iteration 5's event-focused sampling, augmentation, and live decoder.
A causal mean F1@50 at or below 0.7679 refutes the predicted gain. The benchmark bar is above 0.793.

### Iteration 10 — DT loss weighting by bout length

Iteration 9 scored 0.7575 F1@50, so iteration 5 at 0.7679 is the control.
Weight circling targets in annotated bouts by inverse bout length with a four-step floor and normalize the weights across the training fold.
Each bout of at least two seconds contributes the same total annotated circling weight, giving shorter bouts more influence while keeping the live decoder and augmentation from iteration 5.
A causal mean F1@50 at or below 0.7679 refutes the predicted gain. The benchmark bar is above 0.793.
