"""Boosted Fitted Q-Iteration with counterfactual transitions.

Algorithm
---------
Fitted Q-Iteration (Ernst, Geurts and Wehenkel, 2005) is offline (batch) reinforcement
learning: it repeats ``Q_{k+1} <- regress(r + gamma * max_a' Q_k(s', a'))`` on a fixed set of
transitions. Boosted FQI (Tosatto et al., 2017) fits only the Bellman residual
``r + gamma * max_a' Q_k(s', a') - Q_k(s, a)`` at each iteration and adds the fitted trees to
the ensemble, so each iteration is a few trees, not a new model. Here one XGBoost ensemble
per action holds ``Q(s, a)``. Its input is the look-ahead window and the mode; the duration
only determines the rewards.

Sample efficiency comes from three choices:

1. Counterfactual transitions. The fish's motion does not depend on the agent's labels, and the
   label part of the state changes deterministically (see ``mdp``). So every annotated step is
   replayed in several (mode, duration) states and under both actions, each with its exact
   reward and next state. No environment interaction and no exploration are needed.
2. Off-policy subsampling. FQI does not need contiguous trajectories, so steps far from any
   annotated span are subsampled and reweighted by the inverse keep probability. Steps that
   overlap a reviewed hard-negative interval are always kept.
3. Policy-state rounds. After the first fit, the greedy policy is replayed on the training videos
   and the (mode, duration) states it visits are added, then the ensemble is refined. This puts
   training data where the learned policy actually goes, like DAgger, at the cost of one
   prediction pass and no extra annotation.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from models.rl_fqi.mdp import (STEP, Reward, action_spans, expert_states, greedy_rollout, jitter_spans,
                               merged_spans, rewards, step_labels, transition)

XGB_PARAMS = dict(tree_method='hist', max_depth=6, eta=0.2, min_child_weight=20, subsample=0.8,
                  colsample_bytree=0.8, reg_lambda=5.0, base_score=0.0, objective='reg:squarederror',
                  max_bin=128, nthread=-1, seed=42)


@dataclass
class Config:
    gamma: float = 0.95
    iterations: int = 50
    rounds: int = 2
    refine_iterations: int = 20
    trees_per_iteration: int = 25
    random_states: int = 2
    max_random_duration: int = 384
    window_steps: int = 4
    near_steps: int = 120
    background_keep: float = 0.2
    # Augmentation: standard deviation (frames) of the random move of each annotated span start and
    # end, at most mdp.JITTER_LIMIT (60) frames. Each state set (expert, random and greedy-policy states)
    # of a video gets its own draw. 0: the annotation as is.
    jitter_frames: int = 0
    seed: int = 42
    xgb: dict = field(default_factory=lambda: dict(XGB_PARAMS))

    def as_dict(self):
        return asdict(self)


@dataclass
class Video:
    """One annotated video in step units."""
    name: str
    obs: np.ndarray
    frame_count: int
    spans: np.ndarray
    labels: np.ndarray
    reviewed: np.ndarray | None = None

    @classmethod
    def from_spans(cls, name, obs, frame_count, spans, negatives=()):
        """``negatives``: reviewed hard-negative frame intervals; their steps are always kept."""
        from models.common.annotated_negatives import annotated_negative_mask

        spans = merged_spans(spans)
        labels = step_labels(spans, frame_count)
        if len(labels) != len(obs):
            raise ValueError(f'{name}: {len(obs)} observation steps, expected {len(labels)}')
        reviewed = None
        if len(negatives):
            mask = annotated_negative_mask(frame_count, negatives, [tuple(s) for s in spans.tolist()])
            mask = np.pad(mask, (0, len(labels) * STEP - frame_count))
            reviewed = mask.reshape(-1, STEP).any(axis=1)
        return cls(name, np.asarray(obs, dtype=np.float32), int(frame_count), spans, labels, reviewed)

    def jittered(self, sigma, rng):
        """This video with randomly moved span boundaries (``mdp.jitter_spans``); the same video if 0."""
        if sigma <= 0:
            return self
        spans = jitter_spans(self.spans, self.frame_count, sigma, rng)
        return replace(self, spans=spans, labels=step_labels(spans, self.frame_count))


def kept_steps(labels, config, rng, reviewed=None):
    """Steps within ``near_steps`` of circling or in a reviewed negative, plus a weighted share of the rest."""
    positive = np.r_[0, np.cumsum(labels > 0)]
    t = np.arange(len(labels))
    lo, hi = np.maximum(t - config.near_steps, 0), np.minimum(t + config.near_steps + 1, len(labels))
    near = positive[hi] - positive[lo] > 0
    if reviewed is not None:
        near |= reviewed
    keep = near | (rng.random(len(labels)) < config.background_keep)
    keep[-1] = True
    weight = np.where(near, 1.0, 1.0 / config.background_keep)
    index = np.flatnonzero(keep)
    return index, weight[index]


def random_states(t, config, rng):
    mode = rng.integers(0, 2, len(t)).astype(np.int8)
    duration = np.rint(np.exp(rng.uniform(0, np.log(config.max_random_duration), len(t)))).astype(np.int64)
    mode[t == 0] = 0
    # A circling span cannot start before step 0; a background run includes the initial state.
    duration = np.clip(duration, 1, np.where(mode == 1, np.maximum(t, 1), t + 1))
    return mode, duration


def look_ahead(obs, t, window_steps):
    """Observation window of steps ``t`` to ``t + window_steps - 1``, concatenated; NaN past the end."""
    index = np.asarray(t)[:, None] + np.arange(window_steps)
    out = obs[np.minimum(index, len(obs) - 1)]
    out[index >= len(obs)] = np.nan
    return out.reshape(len(index), -1)


def window_columns(columns, window_steps):
    return [f'{c}@+{j * STEP}' for j in range(window_steps) for c in columns]


def transitions(video, t, mode, duration, weight, reward, window_steps):
    """Q-function inputs, rewards and next-state inputs for both actions of each state."""
    steps = len(video.labels)
    x = state_inputs(look_ahead(video.obs, t, window_steps), mode, duration)
    following = look_ahead(video.obs, np.minimum(t + 1, steps - 1), window_steps)
    r = np.empty((len(t), 2))
    xn = []
    for a in (0, 1):
        r[:, a] = rewards(t, mode, duration, a, video.labels, video.spans, video.frame_count, reward)
        m2, d2 = transition(mode, duration, a)
        xn.append(state_inputs(following, m2, d2))
    return {'x': x, 'xn0': xn[0], 'xn1': xn[1], 'r': r, 'done': (t == steps - 1).astype(np.float64),
            'w': weight.astype(np.float64)}


def state_inputs(obs, mode, duration):
    """Q-function input: the look-ahead window and the mode. ``duration`` is for the rewards only."""
    return np.column_stack([obs, mode]).astype(np.float32)


def table_spans(table, frame_count):
    """Greedy rollout of ``table[t, mode, action]`` (any action preference), as scored frame spans.

    The score of a span is the logistic of the mean preference difference over its steps.
    """
    actions, modes, durations, advantage = greedy_rollout(table)
    spans = []
    for start, end, first, last in action_spans(actions, frame_count):
        score = 1 / (1 + np.exp(-float(np.mean(advantage[first:last + 1]))))
        spans.append((start, end, score))
    return spans, {'action': actions, 'mode': modes, 'duration': durations, 'advantage': advantage}


def concat(batches):
    return {key: np.concatenate([b[key] for b in batches]) for key in batches[0]}


class FittedQIteration:
    """The FQI training rounds (counterfactual states, then greedy-policy states), for any Q-function.

    Subclasses define ``fit_batch(batch, iterations, label)``, which runs ``iterations`` FQI
    iterations on a fixed transition batch, and ``input_table(obs)``, the ``Q[t, mode, action]``
    table of a training video's observations as ``training_inputs`` returns them. The default
    ``training_inputs`` uses the videos as they are; a neural Q-function standardizes them first
    (models/rl_deep/nfqi.py).
    """

    def training_inputs(self, videos):
        return videos

    def input_table(self, obs):
        return self.q_table(obs)

    def fit(self, videos):
        cfg, rng = self.config, np.random.default_rng(self.config.seed)
        jitter = np.random.default_rng(cfg.seed + 1)  # separate, so jitter_frames=0 trains as before
        videos = self.training_inputs(videos)
        kept, batches = {}, []
        for video in videos:
            t, weight = kept_steps(video.labels, cfg, rng, video.reviewed)
            kept[video.name] = (t, weight)
            sets = [video.jittered(cfg.jitter_frames, jitter) for _ in range(1 + cfg.random_states)]
            mode, duration = expert_states(sets[0].labels)
            states = [(mode[t], duration[t])] + [random_states(t, cfg, rng) for _ in range(cfg.random_states)]
            for labelled, (m, d) in zip(sets, states):
                batches.append(transitions(labelled, t, m, d, weight, self.reward, cfg.window_steps))
        batch = concat(batches)
        print(f'Round 1: {len(batch["r"]):,} counterfactual states from {sum(len(t) for t, _ in kept.values()):,} '
              f'steps of {len(videos)} video(s)', flush=True)
        self.fit_batch(batch, cfg.iterations, 'round 1')
        for round_index in range(2, cfg.rounds + 1):
            added = []
            for video in videos:
                t, weight = kept[video.name]
                _, modes, durations, _ = greedy_rollout(self.input_table(video.obs))
                added.append(transitions(video.jittered(cfg.jitter_frames, jitter), t, modes[t], durations[t],
                                         weight, self.reward, cfg.window_steps))
            batch = concat([batch, *added])
            print(f'Round {round_index}: added {sum(len(b["r"]) for b in added):,} greedy-policy states, '
                  f'{len(batch["r"]):,} in total', flush=True)
            self.fit_batch(batch, cfg.refine_iterations, f'round {round_index}')
        return self


class BoostedFQI(FittedQIteration):
    def __init__(self, config=None, reward=None, columns=None):
        self.config = config or Config()
        self.reward = reward or Reward()
        self.columns = list(columns or [])
        self.boosters = {0: [], 1: []}
        self.history = []

    # ----- prediction -------------------------------------------------------------------------
    def predict(self, x):
        """Q-values (n, 2) of Q-function inputs ``x`` (no copy into an XGBoost matrix)."""
        out = np.zeros((len(x), 2))
        for a in (0, 1):
            for booster in self.boosters[a]:
                out[:, a] += booster.inplace_predict(x, predict_type='margin')
        return out

    def q_table(self, obs, chunk=8192):
        """``Q[t, mode, action]`` for every step and both modes."""
        obs = np.asarray(obs, dtype=np.float32)
        out = np.empty((len(obs), 2, 2), dtype=np.float32)
        for first in range(0, len(obs), chunk):
            part = look_ahead(obs, np.arange(first, min(first + chunk, len(obs))), self.config.window_steps)
            x = np.empty((len(part) * 2, part.shape[1] + 1), dtype=np.float32)
            x[:, :-1] = np.repeat(part, 2, axis=0)
            x[:, -1] = np.tile([0, 1], len(part))
            out[first:first + chunk] = self.predict(x).reshape(len(part), 2, 2)
        return out

    def act(self, obs):
        return greedy_rollout(self.q_table(obs))

    def predict_spans(self, obs, frame_count):
        return table_spans(self.q_table(obs), frame_count)

    # ----- training ---------------------------------------------------------------------------
    def fit_batch(self, batch, iterations, label):
        import xgboost as xgb

        cfg = self.config
        # The quantized training matrix stores one byte per value; predictions read the arrays in place.
        matrix = xgb.QuantileDMatrix(batch['x'], weight=batch['w'], max_bin=cfg.xgb['max_bin'])
        nexts = [batch['xn0'], batch['xn1']]
        q = self.predict(batch['x'])
        qn = [self.predict(n) for n in nexts]
        w = batch['w'] / batch['w'].sum()
        for k in range(iterations):
            started = time.time()
            future = np.column_stack([qn[0].max(axis=1), qn[1].max(axis=1)])
            target = batch['r'] + cfg.gamma * (1 - batch['done'])[:, None] * future
            residual = float((w[:, None] * np.abs(target - q)).sum() / 2)
            for a in (0, 1):
                matrix.set_label(target[:, a])
                matrix.set_base_margin(q[:, a])
                params = {**cfg.xgb, 'seed': cfg.seed + len(self.boosters[a])}
                booster = xgb.train(params, matrix, num_boost_round=cfg.trees_per_iteration)
                self.boosters[a].append(booster)
                q[:, a] += booster.inplace_predict(batch['x'], predict_type='margin')
                for j in (0, 1):
                    qn[j][:, a] += booster.inplace_predict(nexts[j], predict_type='margin')
            self.history.append({'stage': label, 'iteration': k + 1, 'bellman_residual': residual,
                                 'mean_q': float((w[:, None] * q).sum() / 2), 'seconds': time.time() - started})
            if k == 0 or (k + 1) % 10 == 0 or k + 1 == iterations:
                print(f'  {label} iteration {k + 1}/{iterations}: weighted |Bellman residual| {residual:.4f}',
                      flush=True)

    # ----- persistence ------------------------------------------------------------------------
    def state(self):
        return {'config': self.config.as_dict(), 'reward': self.reward.as_dict(), 'columns': self.columns,
                'step': STEP, 'history': self.history,
                'boosters': {a: [bytes(b.save_raw('ubj')) for b in self.boosters[a]] for a in (0, 1)}}

    @classmethod
    def from_state(cls, state):
        import xgboost as xgb

        if state['step'] != STEP:
            raise ValueError(f'model uses {state["step"]}-frame steps, this code {STEP}')
        agent = cls(Config(**state['config']), Reward(**state['reward']), state['columns'])
        agent.history = state['history']
        for a in (0, 1):
            for raw in state['boosters'][a]:
                booster = xgb.Booster()
                booster.load_model(bytearray(raw))
                agent.boosters[a].append(booster)
        return agent
