# Reinforcement-learning circling agent (Boosted Fitted Q-Iteration)

The frame models score each frame and then use fixed rules (threshold, minimum length, gap
joining) to make spans. This agent learns those span decisions. It moves through a video one
step at a time and labels each step as circling or not, so its output is spans directly.

## Terms

- **Step**: 15 consecutive frames (0.5 s). The agent makes one decision for each step.
- **Step observation**: the mean of the shared frame features (default `pairmotion`, the same
  columns as `xgboost_pairmotion`) over the frames of one step.
- **Observation**: a 2 s look-ahead window. It is the step observations of the current step and
  the next 3 steps, concatenated (60 frames, 4 × 132 values). Past the end of the video, the
  values are missing (NaN). Use `--window-steps` to change the window.
- **Mode**: the label the agent gave to the previous step (1 circling, 0 not).
- **Duration**: the number of steps that the current mode has lasted. The rewards use it (a
  closed span's IoU needs its start), but the agent does not see it.
- **State** (the agent's input): observation + mode, 529 values with `pairmotion`. Whether a span
  is open is the only memory of the agent's earlier labels. **Action**: the label for the current step.
- **Q(state, action)**: the expected discounted reward of the action, if the agent acts greedily
  after it. The policy takes the action with the larger Q.

## Rewards

| Event | Reward |
|---|---:|
| Step label matches the annotation | `+1` (`--step-reward`) |
| Step label does not match | `-1` |
| Span change: opened or closed | `-2` (`--switch-cost`) |
| Span closed (or open at the end) with IoU < 0.5 to every annotated span | `0` for FQI, `-10` for PPO/DDPG (`--mismatch-cost`) |
| Span closed with IoU ≥ 0.5 | `0` (`--match-bonus`) |

The step reward is symmetric: both labels earn +1 when right and -1 when wrong. A step that is only
partly circling (share `y` of its frames) earns `2y - 1` if labelled circling and `1 - 2y` if labelled
background.

### Mismatch-penalty ablation

On fold 1's 6 training videos, a video-level out-of-fold check (3 splits, 2 held-out videos each,
symmetric step reward) compared the mismatch penalty at 10 and 0:

| Agent | Mismatch penalty | Frame F1 | F1@50 | Edit score | (Frame F1 + F1@50) / 2 |
|---|---:|---:|---:|---:|---:|
| FQI | 10 | 0.764 | 0.624 | 77.7 | 0.694 |
| FQI | 0 | 0.893 | 0.695 | 82.1 | **0.794** |
| DDPG | 10 | 0.879 | 0.678 | 82.5 | **0.778** |
| DDPG | 0 | 0.884 | 0.610 | 63.8 | 0.747 |

The penalty hurts FQI (with it, FQI missed most of vid5-v07_d05: frame F1 0.227 against 0.899
without it). It helps DDPG, mainly F1@50 and the edit score. Thus the FQI default is 0 and the
PPO/DDPG default is 10. PPO was not part of the ablation.

The penalties stand in for segmental F1@50. A span costs two changes, so short false spans and
split spans cost more than they earn. Thus the penalties replace the minimum-length and
gap-joining rules. A positive match bonus is 0 by default. With
discounting, a bonus is worth more when it is paid sooner. Thus the agent learns to close each
span when it covers half of the annotated span, and then reopen it.

## Algorithm

1. **Counterfactual transitions.** The fish's motion does not depend on the agent's labels, and the
   mode and duration change by a fixed rule. Thus every annotated step gives the exact reward and
   next state for both actions in any mode and duration. Each kept step is replayed in its
   annotation-following state and in 2 random states. No exploration or simulator is necessary.
2. **Subsampling.** All steps within 60 s of circling and all steps that overlap a reviewed hard
   negative (`ground_truth_annotations/hard_negatives/`) are kept. 20% of the other steps are kept,
   with weight 5.
3. **Boosted Fitted Q-Iteration** (Ernst et al. 2005; Tosatto et al. 2017). Each iteration
   computes the target `r + 0.95 * max_a' Q(s', a')`. Then it adds 25 XGBoost trees per action
   that fit the difference between the target and the current Q. The default is 50 iterations.
4. **Policy-state round.** The greedy policy is run on the training videos. The states that it
   visits are added to the data, and 20 more iterations refine Q (like DAgger).

Prediction calculates Q for every step and both modes, and then runs the greedy
policy from the start of the video. The `score` of a span is the logistic of the mean
`Q(circling) - Q(background)` over its steps.

The agent trains on complete videos, not on the 128-row segment sample of the frame models,
because each decision depends on the earlier labels.

## Usage

```sh
uv run python -m models.rl_fqi.train            # writes outputs/rl_fqi_pairmotion/
uv run python -m models.rl_fqi.predict          # writes outputs/predictions/rl_fqi_pairmotion/
uv run python -m evaluation.generalizability --models rl_fqi_pairmotion   # leave-one-video-out folds
```

`train` first runs a video-level out-of-fold check (each fold holds out whole videos). This
check is a diagnostic only, and does not select settings. Use `--skip-oof` to skip it. The
generalizability folds skip it, because the fold's test video does the same job.
`outputs/rl_fqi_pairmotion/report.md` and `metrics.json` contain the per-video scores, the
settings and the Bellman residual of each iteration. Every reward and learner setting is a
CLI flag (`--help`).

Inputs are the same as `xgboost_pairmotion`. You must run
`python -m models.mstcn_dlc2action.train --prepare-only --features pairmotion` first. Step
observations are cached in `outputs/rl_fqi_steps/`.
