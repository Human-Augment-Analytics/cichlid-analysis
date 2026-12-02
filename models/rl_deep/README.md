# Deep reinforcement-learning circling agents (PPO, DDPG, Decision Transformer)

These agents use the decision process of [models/rl_fqi](../rl_fqi/README.md): 15-frame steps,
a 2 s look-ahead observation window, the mode (open or closed span), and the same rewards. The
only reward difference is the IoU mismatch penalty: 10 here, 0 for FQI. That default comes from an
ablation (see the FQI README). They
use the same videos, step observations, reviewed hard negatives, outputs and prediction. Only
the learning algorithm differs. FQI learns offline from counterfactual transitions. These
agents learn from episodes that they play in a replay environment.

## Terms

- **Replay environment**: the annotated training videos, played back one step at a time. The
  reward of each action is calculated from the annotation (`env.py`).
- **Episode**: 512 consecutive steps (about 4 min) of one video. Half of the episodes start at
  most 60 s before an annotated span or a reviewed hard negative. The other half start at a
  random step. Each episode starts in mode 0 (not circling).
- **Network input**: the standardized look-ahead window (4 × 132 values, missing values set to
  0) and the mode (529 values), as for FQI. The duration is used only for the rewards.
- **Network** (`--network`, `networks.py`): `mlp` (the default: 2 hidden layers of 256,
  LayerNorm, tanh) or `transformer`. The transformer makes one token from each of the 4 window
  steps (a linear projection of its 132 values) and one summary token from the mode (for the
  DDPG critic, also the action). Learned position embeddings are added. Then come 2 pre-LayerNorm
  blocks (`--blocks`) of 4-head self-attention (`--heads`) with token width 128
  (`--token-width`). The output head reads the summary token.

## PPO (`ppo.py`)

Proximal Policy Optimization (Schulman et al., 2017). It has a policy network and a value
network. Each update collects 128 steps from each of 128 parallel episodes, calculates GAE advantages (γ = 0.95, λ = 0.95), and makes 4 clipped
(0.2) passes with minibatches of 4096. The default budget is 4 M environment steps. When an
episode is cut, the reward of its last step adds the discounted value of the next state.

## DDPG (`ddpg.py`)

Deep Deterministic Policy Gradient (Lillicrap et al., 2016), with an actor, a critic and target
networks (τ = 0.005). The circling label is binary, so the actor outputs `a` in [-1, 1]. In
training, the label is circling with probability `sigmoid(4a)`. Thus the expected reward is
smooth in `a`, and the critic gradient has a direction. Prediction labels circling when `a > 0`.

- Exploration adds Ornstein-Uhlenbeck noise, so exploratory labels come in runs. With
  independent noise, the label flips at most steps and the switch cost hides all other rewards.
- The actor loss adds `0.1 × mean(pre_tanh²)`. Without this term, on the real videos the actor
  saturated at +1 (circling at 99% of steps). The tanh was flat there, so the critic could not
  move it.
- The replay buffer keeps only indices (video, step, mode, duration, action, reward). The
  network inputs are rebuilt from the cached step observations, so 1 M transitions need about
  50 MB.

The default budget is 1 M environment steps from 64 parallel episodes, with one update of
1024 transitions per step.

## Decision Transformer (`dt.py`)

Decision Transformer (Chen et al., 2021) treats offline RL as sequence modelling. It has no value
function and no replay environment. A causal transformer (3 pre-LayerNorm blocks, 4 heads, token
width 128, dropout 0.1) reads the last 64 steps (32 s) of a trajectory and predicts the label of
each step from the steps up to it. Each step is one token: the sum of a projection of the
observation (the same 2 s look-ahead window), an embedding of the previous label (the mode), a
projection of the return token, and a learned position embedding.

- **Trajectories**: each training video has 16 full-length label sequences. Sequence 0 follows the
  annotation (the expert). The others add errors at noise levels from 0 to 0.5: missed spans,
  moved boundaries, split spans, and false spans (half of them in reviewed hard negatives).
  The rewards are those of the other agents (`mdp.rewards`, mismatch penalty 10).
- **Return token**: the discounted return (γ = 0.95) from the step on, minus that of the
  expert, divided by 10. It is 0 for expert play and negative for worse play. Prediction
  conditions on 0 at every step. A raw return-to-go would hold the future annotation (a span
  ahead costs switch penalties), and at test time the rewards cannot be observed to update it.
  `--return-conditioning none` removes the token and trains on the expert only (behaviour cloning
  with a causal transformer).
- **Training**: 10 000 AdamW updates of 128 windows, cross-entropy on every position. Half of the
  windows contain a step near an annotated span or a reviewed hard negative.
- **Prediction** is the greedy rollout from the start of the video. It is exact and blockwise: the
  agent guesses that the label stays the same for the next 256 steps and predicts them in one
  batch. Because attention is causal, the predictions up to the first wrong guess (and that one)
  equal those of a step-by-step rollout. The span `score` is the logistic of the mean logit
  difference.

## Usage

```sh
uv run python -m models.rl_deep.train --algorithm ppo     # outputs/rl_ppo_pairmotion/
uv run python -m models.rl_deep.predict --algorithm ppo   # outputs/predictions/rl_ppo_pairmotion/
uv run python -m models.rl_deep.train --algorithm ddpg --oof-only   # compare learners without a final model
uv run python -m models.rl_deep.train --algorithm dt --features pairturns   # outputs/rl_dt_turns/
uv run python -m evaluation.generalizability --models rl_ppo_pairmotion rl_ddpg_pairmotion rl_dt_turns
```

`--help` (with `--algorithm`) lists every setting. The agents use a CUDA GPU if one is present,
otherwise the CPU (`--threads`).

On macOS, PyTorch and XGBoost load different OpenMP runtimes, and XGBoost crashes when both are
in one process. The pipelines are safe, because every model runs in its own process.
`tests/test_rl_deep.py` trains the agents in child processes for this reason.
