"""Decision Transformer (Chen et al., 2021): offline RL as return-conditioned sequence modelling.

The agent uses the decision process of models/rl_fqi (15-frame steps, the 2 s look-ahead
observation, the same rewards). It does not learn a value function. A causal transformer reads
the last ``context_steps`` steps of a trajectory and predicts the action of each step from the
steps up to it. Each step is one token: the sum of a projection of its observation, an
embedding of the previous action (the mode), a projection of the return token and a learned
position embedding. The original paper uses three tokens per step; one token per step gives
the same information to each prediction at a third of the sequence length.
With ``action_history_dropout > 0``, training independently hides the previous-action embedding
of each token with that probability. The observation and return stay available, and rollout uses
the full action history.

Terms
-----
expert trajectory
    The actions that follow the annotation of a video: circling where at least half the step's
    frames are annotated circling.
behaviour trajectory
    The expert trajectory with errors added at noise level ``e`` (``corrupted_actions``): each span
    is missed with probability ``0.3 e``, its boundaries move by normal steps with sd ``8 e``, it is
    split by a short gap with probability ``0.3 e``, and on average ``e`` times the number of spans
    false spans are added (half of them inside reviewed hard negatives, if the video has any).
    The ``variants`` trajectories of a video have noise levels spread evenly from 0 to ``max_noise``.
    With ``recovery_variants > 0``, some noisy variants keep the behaviour history as input and
    use the expert labels as targets at return zero. This trains the rollout to recover when its
    own previous labels disagree with the annotation. With ``recovery_miss_prob > 0``, each
    annotated span is also left out of a recovery variant's history with that probability, so the
    history is background through the whole bout while every target there is circling: the rollout
    learns to open a bout late when it missed the start.
reference annotation
    The annotation that a trajectory's rewards and its expert come from: with ``jitter_frames > 0``,
    each variant has its own copy with moved span boundaries (``mdp.jitter_spans``), as for the
    other agents.
return token
    ``return_conditioning='relative'`` (the default): the discounted return from the step on,
    minus that of the expert trajectory of the same reference, divided by ``return_scale``. It is
    0 for expert play and negative for worse play. Prediction conditions on ``target_return`` (0)
    at every step. A raw return-to-go would carry the future annotation (a span ahead costs switch
    penalties), and at test time the reward cannot be observed to update it. With 'none', there is
    no return token and only the noise-free variants are used: a causal transformer that imitates
    the annotation (behaviour cloning).

Inputs
------
``input_normalization='train'`` standardizes each step column with the mean and standard deviation of the
training videos (as the other agents). 'video' subtracts each video's own median instead of the training mean (no
labels needed, so the test video can do the same) and keeps the training standard deviation: offsets that differ
between videos cancel. It does not rescale per video: many columns are zero except near interactions, so a
per-video IQR or standard deviation depends on how often the fish interact, and rescaling by it moved circling
steps of different videos far apart (a per-video median/IQR version scored frame F1 0.29 on held-out videos). With 'dino_' columns (feature sets ending in 'flowdino', models/rl_fqi/features.py), they are
replaced by their first ``embedding_pcs`` principal components, whitened. The components are fitted on the
training videos only and saved with the model.

With ``low_track_context_weight < 1``, ordinary training windows are sampled in proportion to their mean step
weight. Background steps outside reviewed intervals receive the lower weight when their track count is below 1.5.
With ``bout_length_loss_power > 0``, circling targets inside annotated bouts are weighted by inverse bout
length to that power. The weights are normalized across the training annotations to keep their mean at one.

Prediction (``rollout``) is exact and blockwise. It guesses that the action stays the same for the
next ``rollout_block`` steps and predicts all of them in one batch. Because attention is causal,
the predictions up to the first wrong guess, and that one too, equal those of a step-by-step
rollout. The next block starts after it. A circling logit advantage above ``bout_open_margin``
opens a bout immediately. With ``bout_open_on_two_positive=1``, two consecutive positive advantages
can also open a bout on the second step. Continuing an open bout requires a positive advantage.
With ``mirror_inference=1``, the original and mirrored observations share one previous-action
history, and the policy averages their logits before choosing each action.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import numpy as np

from models.rl_deep.base import DeepAgent, device
from models.rl_deep.env import normalized
from models.rl_fqi.augment import mirror_map, swap_copy_features, swap_copy_plan, symmetric_features, symmetric_plan
from models.rl_fqi.mdp import STEP, STEP_SCALE, Reward, action_spans, rewards


@dataclass
class DTConfig:
    gamma: float = 0.95
    context_steps: int = 64  # 32 s: most annotated spans fit in one context
    window_steps: int = 4
    token_width: int = 128
    heads: int = 4
    blocks: int = 3
    dropout: float = 0.1
    updates: int = 10_000
    batch: int = 128
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    warmup_updates: int = 500
    max_grad_norm: float = 1.0
    variants: int = 16
    max_noise: float = 0.5
    return_conditioning: str = 'relative'  # or 'none' (see above)
    return_scale: float = 10.0
    target_return: float = 0.0
    near_steps: int = 120
    near_start_prob: float = 0.5
    # Augmentation as for the other agents: sd (frames) of the span-boundary moves of each variant's reference.
    jitter_frames: int = 0
    rollout_block: int = 256
    input_normalization: str = 'train'  # or 'video' (see Inputs above)
    embedding_pcs: int = 16
    seed: int = 42
    recovery_variants: int = 0
    recovery_miss_prob: float = 0.0  # Share of annotated spans left out of each recovery variant's history.
    open_loss_weight: float = 1.0  # Loss multiplier for circling targets whose previous label is background.
    bout_open_margin: float = 0.0
    pause_loss_weight: float = 1.0  # Loss multiplier for background targets in short annotated inter-bout gaps.
    mirror_inference: int = 0  # 1 averages the logits of the original and mirrored observations.
    bout_start_loss_weight: float = 1.0  # Loss multiplier for opening actions at annotated starts.
    bout_open_on_two_positive: int = 0
    action_history_dropout: float = 0.0
    low_track_context_weight: float = 1.0
    bout_length_loss_power: float = 0.0  # 1 gives each annotated bout at least 2 s long equal total weight.
    symmetric_features: int = 0  # 1 appends the swap-invariant pair features (augment.symmetric_plan) to the inputs.
    swap_copy_features: int = 0  # 1 appends the fish-swapped values that are not already columns (augment.swap_copy_plan).
    lr_schedule: str = 'cosine'  # 'cosine': decay to 0.1x over all updates; 'constant': warmup, then the peak rate.
    eval_every: int = 0  # > 0: full-video F1@50 on the monitored videos every this many updates (logged only).
    # > 0: early stopping. The loss on the validation videos (fit's ``validation``) is checked every 250 updates;
    # training stops after this many checks without a new lowest value and keeps the weights of the lowest one.
    early_stop_patience: int = 0


def moments(arrays):
    """Per-column mean and standard deviation over all rows, ignoring missing values (env.normalization)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        stacked = np.concatenate(arrays)
        mean, std = np.nanmean(stacked, axis=0), np.nanstd(stacked, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0)
    return mean.astype(np.float32), std.astype(np.float32)


def video_centred(obs, std):
    """Each column minus the video's own median, divided by the training ``std``; NaN -> 0."""
    obs = np.asarray(obs, dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        median = np.nanmedian(obs, axis=0)
    median = np.where(np.isfinite(median), median, 0.0)
    return normalized(obs, median.astype(np.float32), std)


def runs(actions):
    """Inclusive (first, last) steps of the runs of 1s."""
    change = np.diff(np.r_[0, np.asarray(actions, dtype=np.int8), 0])
    return np.flatnonzero(change == 1), np.flatnonzero(change == -1) - 1


def short_pause_mask(labels):
    """Steps in annotated background runs of at most two seconds between bouts."""
    first, last = runs(labels >= 0.5)
    mask = np.zeros(len(labels), dtype=bool)
    for start, stop in zip(last[:-1] + 1, first[1:]):
        if stop - start <= 4 * STEP_SCALE:  # 2 s.
            mask[start:stop] = True
    return mask


def bout_start_mask(labels):
    """First circling step of each annotated bout."""
    first, _ = runs(labels >= 0.5)
    mask = np.zeros(len(labels), dtype=bool)
    mask[first] = True
    return mask


def bout_length_weights(labels_by_video, power):
    """Fold-normalized weights for annotated circling steps, with unit weight in background."""
    weights_by_video = []
    circling_count, circling_weight = 0, 0.0
    for labels in labels_by_video:
        weights = np.zeros(len(labels), dtype=np.float32)
        first, last = runs(labels >= 0.5)
        for start, end in zip(first, last):
            length = int(end - start + 1)
            # Keep bouts of one or two borderline steps from dominating a training batch.
            weight = max(length, 4 * STEP_SCALE) ** -power  # 2 s
            weights[start:end + 1] = weight
            circling_count += length
            circling_weight += length * weight
        weights_by_video.append(weights)

    scale = circling_count / circling_weight if circling_count else 1.0
    return [np.where(weights > 0, weights * scale, 1.0) for weights in weights_by_video]


def action_loss(logits, target, previous, config, pauses=None, bout_starts=None, bout_weights=None):
    import torch
    from torch.nn.functional import cross_entropy

    if pauses is None and bout_starts is None and bout_weights is None and config.open_loss_weight == 1:
        return cross_entropy(logits.reshape(-1, 2), target.reshape(-1))

    step_loss = cross_entropy(logits.reshape(-1, 2), target.reshape(-1), reduction='none').reshape_as(target)
    weights = 1.0
    if pauses is not None:
        # Noisy trajectories sometimes label an annotated pause as circling.
        weights = weights + (config.pause_loss_weight - 1) * (pauses & (target == 0))
    if bout_starts is not None:
        # A noisy trajectory may miss an annotated start or already have the bout open.
        opening = bout_starts & (previous == 0) & (target == 1)
        weights = weights + (config.bout_start_loss_weight - 1) * opening
    if config.open_loss_weight != 1:
        # Circling while the history is background: opening a bout on time, or late after missing its start.
        weights = weights + (config.open_loss_weight - 1) * ((previous == 0) & (target == 1))
    if bout_weights is not None:
        weights = weights * torch.where(target == 1, bout_weights, 1.0)
    return (step_loss * weights).sum() / weights.sum()


def corrupted_actions(expert, noise, rng, reviewed=None):
    """A behaviour trajectory: ``expert`` actions with errors at noise level ``noise`` (module docstring)."""
    expert = np.asarray(expert, dtype=np.int8)
    if noise <= 0:
        return expert.copy()
    steps = len(expert)
    out = np.zeros(steps, dtype=np.int8)
    first, last = runs(expert)
    lengths = last - first + 1
    for s, e in zip(first, last):
        if rng.random() < 0.3 * noise:
            continue  # missed span
        # Step counts below are in 0.5 s steps, times STEP_SCALE for shorter steps.
        s2, e2 = np.rint([s, e] + rng.normal(0, 8 * STEP_SCALE * noise, 2)).astype(int)
        s2, e2 = max(0, s2), min(steps - 1, e2)
        if e2 < s2:
            continue
        out[s2:e2 + 1] = 1
        if e2 - s2 >= 5 * STEP_SCALE and rng.random() < 0.3 * noise:
            gap = int(rng.integers(1, min(4 * STEP_SCALE, (e2 - s2) // 3) + 1))
            at = int(rng.integers(s2 + 1, e2 - gap + 1))
            out[at:at + gap] = 0
    candidates = np.flatnonzero(reviewed) if reviewed is not None else np.empty(0, dtype=np.int64)
    for _ in range(rng.poisson(noise * max(len(first), 1))):
        length = (max(1, int(rng.choice(lengths) * rng.uniform(0.2, 1.0))) if len(lengths)
                  else int(rng.integers(5 * STEP_SCALE, 40 * STEP_SCALE)))
        start = int(rng.choice(candidates)) if len(candidates) and rng.random() < 0.5 else int(rng.integers(steps))
        out[start:min(steps, start + length)] = 1
    return out


def trajectory_states(actions):
    """(mode, duration) at each step of an action sequence that starts in mode 0."""
    modes = np.zeros(len(actions), dtype=np.int8)
    durations = np.ones(len(actions), dtype=np.int64)
    m, d = np.int8(0), 1
    for t, a in enumerate(actions):
        modes[t], durations[t] = m, d
        d = d + 1 if a == m else 1
        m = a
    return modes, durations


def discounted_returns(r, gamma):
    """``G_t = r_t + gamma * G_{t+1}``; the episode ends at the last step."""
    from scipy.signal import lfilter

    return lfilter([1.0], [1.0, -gamma], np.asarray(r, dtype=np.float64)[::-1])[::-1]


def trajectory_returns(video, actions, reward, gamma):
    """Discounted return from every step of ``actions`` on ``video`` (its labels give the rewards)."""
    modes, durations = trajectory_states(actions)
    r = rewards(np.arange(len(actions)), modes, durations, actions, video.labels, video.spans, video.frame_count,
                reward)
    return discounted_returns(r, gamma)


def near_steps(video, steps):
    """Steps from ``steps`` before an annotated span or reviewed hard negative up to its end."""
    interest = video.labels > 0
    if video.reviewed is not None:
        interest = interest | video.reviewed
    first, last = runs(interest)
    near = np.zeros(len(video.labels), dtype=bool)
    for s, e in zip(first, last):
        near[max(0, s - steps):e + 1] = True
    return np.flatnonzero(near)


def context_start_cdf(video, context, track_index, low_track_weight):
    """Cumulative sampling weights for all full context windows in one training piece."""
    tracks = video.obs[:, track_index]
    # The step feature is an average track count, with 1.5 the midpoint between one and two fish.
    low_track_background = np.isfinite(tracks) & (tracks < 1.5) & (video.labels == 0)
    if video.reviewed is not None:
        low_track_background &= ~video.reviewed
    count = np.r_[0, np.cumsum(low_track_background)]
    low_track_count = count[context:] - count[:-context]
    weights = (context - low_track_count + low_track_weight * low_track_count) / context
    return np.cumsum(weights)


def network(features, config):
    import torch
    import torch.nn as nn

    if not 0 <= config.action_history_dropout <= 1:
        raise ValueError('action_history_dropout must be between 0 and 1')

    class DecisionTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            width, context = config.token_width, config.context_steps
            self.state_in = nn.Linear(features * config.window_steps, width)
            self.action_in = nn.Embedding(2, width)
            self.return_in = nn.Linear(1, width) if config.return_conditioning == 'relative' else None
            self.position = nn.Parameter(torch.zeros(context, width))
            nn.init.normal_(self.position, std=0.02)
            self.drop = nn.Dropout(config.dropout)
            layer = nn.TransformerEncoderLayer(width, config.heads, 4 * width, config.dropout, activation='gelu',
                                               batch_first=True, norm_first=True)
            self.blocks = nn.TransformerEncoder(layer, config.blocks, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))
            self.register_buffer('mask', torch.triu(torch.full((context, context), float('-inf')), 1),
                                 persistent=False)

        def forward(self, states, previous, returns):
            n = states.shape[1]
            action = self.action_in(previous)
            if self.training and config.action_history_dropout:
                hidden = torch.rand(previous.shape, device=previous.device) < config.action_history_dropout
                action = action.masked_fill(hidden.unsqueeze(-1), 0)
            h = self.state_in(states) + action + self.position[:n]
            if self.return_in is not None:
                h = h + self.return_in(returns.unsqueeze(-1))
            return self.head(self.blocks(self.drop(h), mask=self.mask[:n, :n], is_causal=True))

    if config.return_conditioning not in ('relative', 'none'):
        raise ValueError(f'unknown return_conditioning {config.return_conditioning!r} (relative or none)')
    return DecisionTransformer()


class DecisionTransformerAgent(DeepAgent):
    config_class = DTConfig
    algorithm = 'dt'

    projection = None

    def networks(self):
        return {'dt': network(self.input_width(), self.config).to(device())}

    # ----- inputs -------------------------------------------------------------------------------
    def embedding_index(self):
        return [i for i, c in enumerate(self.columns) if c.startswith('dino_')]

    def symmetric(self):
        return symmetric_plan(self.columns) if self.config.symmetric_features else []

    def swap_copies(self):
        return swap_copy_plan(self.columns) if self.config.swap_copy_features else []

    def input_width(self):
        extra = len(self.symmetric()) + len(self.swap_copies())
        if self.projection is None:
            return len(self.columns) + extra
        return len(self.columns) - len(self.projection['index']) + len(self.projection['components']) + extra

    def fit_projection(self, raws, sample=200_000):
        """Whitened principal components of the training videos' embedding rows that have a crop."""
        index, k = self.embedding_index(), self.config.embedding_pcs
        self.projection = None
        if not index or k <= 0:
            return
        rows = np.concatenate([r[:, index] for r in raws]).astype(np.float64)
        rows = rows[np.isfinite(rows).all(axis=1)]
        rng = np.random.default_rng(self.config.seed)
        if len(rows) > sample:
            rows = rows[rng.choice(len(rows), sample, replace=False)]
        mean = rows.mean(axis=0)
        _, values, vectors = np.linalg.svd(rows - mean, full_matrices=False)
        self.projection = {'index': index, 'mean': mean.astype(np.float32),
                           'components': vectors[:k].astype(np.float32),
                           'scale': (values[:k] / np.sqrt(len(rows))).astype(np.float32) + 1e-6}

    def projected(self, raw):
        """Raw step observations with the embedding columns replaced by their components (NaN stays NaN), then the
        swap-invariant features if ``symmetric_features`` is 1."""
        raw = np.asarray(raw, dtype=np.float32)
        out = raw
        if self.projection is not None:
            p = self.projection
            pcs = (raw[:, p['index']] - p['mean']) @ p['components'].T / p['scale']
            out = np.hstack([np.delete(raw, p['index'], axis=1), pcs]).astype(np.float32)
        plan = self.symmetric()
        if plan:
            out = np.hstack([out, symmetric_features(raw, self.columns, plan)])
        copies = self.swap_copies()
        if copies:
            out = np.hstack([out, swap_copy_features(raw, copies)])
        return out

    def standardized(self, x):
        mode = self.config.input_normalization
        if mode == 'train':
            return normalized(x, self.mean, self.std)
        if mode == 'video':
            return video_centred(x, self.std)
        raise ValueError(f'unknown input_normalization {mode!r} (train or video)')

    def inputs(self, obs):
        """Network-ready step observations of one video."""
        return self.standardized(self.projected(obs))

    def prepare(self, videos):
        import torch

        torch.manual_seed(self.config.seed)
        self.fit_projection([v.obs for v in videos])
        raws = [self.projected(v.obs) for v in videos]
        self.mean, self.std = moments(raws)
        self.nets = self.networks()
        return [self.standardized(r) for r in raws]

    def state(self):
        return {**super().state(), 'projection': self.projection}

    @classmethod
    def from_state(cls, state):
        import io

        import torch

        if state['step'] != STEP:
            raise ValueError(f'model uses {state["step"]}-frame steps, this code {STEP}')
        agent = cls(cls.config_class(**state['config']), Reward(**state['reward']), state['columns'])
        agent.history, agent.mean, agent.std = state['history'], state['mean'], state['std']
        agent.projection = state.get('projection')
        agent.nets = agent.networks()
        for key, raw in state['nets'].items():
            agent.nets[key].load_state_dict(torch.load(io.BytesIO(raw), map_location=device()))
            agent.nets[key].eval()
        return agent

    # ----- training data ----------------------------------------------------------------------
    def trajectories(self, videos, rng):
        """Per video: target actions (variants, T), previous behaviour actions and return tokens."""
        cfg = self.config
        jitter = np.random.default_rng(cfg.seed + 1)
        conditioned = cfg.return_conditioning == 'relative'
        if not 0 <= cfg.recovery_variants < cfg.variants:
            raise ValueError('recovery_variants must be between 0 and variants - 1')
        if cfg.recovery_variants and not conditioned:
            raise ValueError('recovery_variants requires relative return conditioning')
        if not 0 <= cfg.recovery_miss_prob <= 1 or (cfg.recovery_miss_prob and not cfg.recovery_variants):
            raise ValueError('recovery_miss_prob must be in [0, 1] and requires recovery_variants > 0')
        recovery = set(np.linspace(0, cfg.variants, cfg.recovery_variants + 2, dtype=int)[1:-1])
        noise = (np.linspace(0, cfg.max_noise, cfg.variants) if conditioned and cfg.variants > 1
                 else np.zeros(cfg.variants))
        out = []
        for video in videos:
            actions = np.empty((cfg.variants, len(video.labels)), dtype=np.int8)
            previous = np.zeros_like(actions)
            returns = np.zeros((cfg.variants, len(video.labels)), dtype=np.float32)
            for k, level in enumerate(noise):
                reference = video.jittered(cfg.jitter_frames, jitter)
                expert = (reference.labels >= 0.5).astype(np.int8)
                behaviour = corrupted_actions(expert, level, rng, video.reviewed)
                if k in recovery and cfg.recovery_miss_prob > 0:
                    for s, e in zip(*runs(expert)):  # a missed bout in the history; the targets stay expert
                        if rng.random() < cfg.recovery_miss_prob:
                            behaviour[s:e + 1] = 0
                previous[k, 1:] = behaviour[:-1]
                actions[k] = expert if k in recovery else behaviour
                if conditioned and level > 0 and k not in recovery:
                    returns[k] = (trajectory_returns(reference, behaviour, self.reward, cfg.gamma)
                                  - trajectory_returns(reference, expert, self.reward, cfg.gamma)) / cfg.return_scale
            out.append((actions, previous, returns))
        return out

    def fit(self, videos, monitor=None, validation=None):
        """Train on ``videos``. ``monitor``: held-out videos whose loss is logged next to the training loss (both on
        fixed windows in eval mode, every 250 updates). It is never used to select or stop anything.
        ``validation``: videos (not in ``videos``) whose loss stops training when ``early_stop_patience`` > 0."""
        import torch

        cfg, dev = self.config, device()
        if not np.isfinite(cfg.pause_loss_weight) or cfg.pause_loss_weight < 1:
            raise ValueError('pause_loss_weight must be finite and at least 1')
        if not np.isfinite(cfg.bout_start_loss_weight) or cfg.bout_start_loss_weight < 1:
            raise ValueError('bout_start_loss_weight must be finite and at least 1')
        if not np.isfinite(cfg.open_loss_weight) or cfg.open_loss_weight < 1:
            raise ValueError('open_loss_weight must be finite and at least 1')
        if not 0 < cfg.low_track_context_weight <= 1:
            raise ValueError('low_track_context_weight must be greater than 0 and at most 1')
        if not 0 <= cfg.bout_length_loss_power <= 1:
            raise ValueError('bout_length_loss_power must be between 0 and 1')
        track_index = None
        if cfg.low_track_context_weight < 1:
            if 'track_count_trailing30' not in self.columns:
                raise ValueError('low_track_context_weight requires track_count_trailing30')
            track_index = self.columns.index('track_count_trailing30')
        obs = self.prepare(videos)
        net = self.nets['dt']
        rng = np.random.default_rng(cfg.seed)
        train_set = self.window_set(videos, obs, self.trajectories(videos, rng))
        context = min(cfg.context_steps, int(train_set['lengths'].min()))
        if track_index is not None:
            train_set['start_cdfs'] = [context_start_cdf(v, context, track_index, cfg.low_track_context_weight)
                                       for v in videos]
        steps = torch.arange(context, device=dev)
        look = torch.arange(cfg.window_steps, device=dev)

        def batch_loss(data, vid, start, variant):
            rows = torch.from_numpy(data['offsets'][vid] + start).to(dev)[:, None] + steps
            variant = torch.from_numpy(variant).to(dev)[:, None]
            states = data['table'][rows[..., None] + look].reshape(len(vid), context, -1)
            target = data['actions'][variant, rows]
            history = data['previous'][variant, rows]
            logits = net(states, history, data['returns'][variant, rows])
            loss = action_loss(logits, target, history, cfg,
                               pauses=None if data['pauses'] is None else data['pauses'][rows],
                               bout_starts=None if data['bout_starts'] is None else data['bout_starts'][rows],
                               bout_weights=None if data['bout_weights'] is None else data['bout_weights'][rows])
            return loss, logits, target

        # Fixed check windows, drawn with the training sampler from their own generator (so the training draws
        # do not change), for the training videos and for the monitored videos.
        checks = {}
        count = 4 * cfg.batch

        def held_out(key, held, seed):
            data = self.window_set(held, [self.inputs(v.obs) for v in held],
                                   self.trajectories(held, np.random.default_rng(seed)))
            if int(data['lengths'].min()) < context:
                raise ValueError(f'{[v.name for v in held]} are shorter than the {context}-step context')
            checks[key] = (data, self.sample_windows(data, count, context, np.random.default_rng(seed + 1)))

        if monitor or validation:
            check_rng = np.random.default_rng(cfg.seed + 7)
            checks['train_eval_loss'] = (train_set, self.sample_windows(train_set, count, context, check_rng))
        if monitor:
            monitor_set = self.window_set(monitor, [self.inputs(v.obs) for v in monitor],
                                          self.trajectories(monitor, np.random.default_rng(cfg.seed + 11)))
            if int(monitor_set['lengths'].min()) < context:
                raise ValueError(f'monitored videos are shorter than the {context}-step context')
            checks['heldout_loss'] = (monitor_set, self.sample_windows(monitor_set, count, context, check_rng))
        stopping = bool(validation) and cfg.early_stop_patience > 0
        if stopping:
            held_out('validation_loss', validation, cfg.seed + 13)

        def check_losses():
            """Loss on the check windows: their sampled label variants, and the annotation alone (variant 0, the
            variant prediction conditions on)."""
            net.eval()
            out = {}
            with torch.no_grad():
                for key, (data, (vid, start, variant)) in checks.items():
                    for name, variants in ((key, variant), (key.replace('_loss', '_clean_loss'), 0 * variant)):
                        total = 0.0
                        for first in range(0, len(vid), cfg.batch):
                            part = slice(first, first + cfg.batch)
                            loss, _, _ = batch_loss(data, vid[part], start[part], variants[part])
                            total += float(loss) * len(vid[part])
                        out[name] = total / len(vid)
            net.train()
            return out

        def check_rollouts():
            """Full-video F1@50 and frame-F1 of the greedy policy on each monitored video (mean over them)."""
            from models.rl_fqi.train import evaluate

            net.eval()
            rows = [evaluate(self, video) for video in monitor]
            net.train()
            return {'heldout_f1@50': float(np.mean([r['f1@50'] for r in rows])),
                    'heldout_frame_f1': float(np.mean([r['frame_f1'] for r in rows]))}

        if cfg.lr_schedule not in ('cosine', 'constant'):
            raise ValueError(f'unknown lr_schedule {cfg.lr_schedule!r} (cosine or constant)')
        optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda u: min(1.0, (u + 1) / cfg.warmup_updates) * (
            1.0 if cfg.lr_schedule == 'constant' else 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * min(1.0, u / cfg.updates)))))
        print(f'Decision Transformer: {cfg.updates} updates of {cfg.batch} x {context} steps, '
              f'{cfg.variants} trajectories per video ({cfg.return_conditioning} returns)', flush=True)
        if monitor:
            print(f'  loss curve: training videos vs held-out {[v.name for v in monitor]}, '
                  f'{4 * cfg.batch} fixed windows each (logged only)', flush=True)
        if checks:
            self.history.append({'update': 0, 'loss': None, 'accuracy': None, 'seconds': 0.0, **check_losses()})
        best = None
        if stopping:
            print(f'  early stopping on validation {[v.name for v in validation]}: stop after '
                  f'{cfg.early_stop_patience} checks (of 250 updates) without a new lowest validation loss', flush=True)
            best = {'update': 0, 'loss': self.history[-1]['validation_loss'],
                    'state': {k: v.detach().clone() for k, v in net.state_dict().items()}}
        net.train()
        started, losses, hits = time.time(), [], []
        for update in range(cfg.updates):
            vid, start, variant = self.sample_windows(train_set, cfg.batch, context, rng)
            loss, logits, target = batch_loss(train_set, vid, start, variant)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
            optimizer.step()
            schedule.step()
            losses.append(float(loss.detach()))
            hits.append(float((logits.detach().argmax(-1) == target).float().mean()))
            if (update + 1) % 250 == 0 or update + 1 == cfg.updates:
                row = {'update': update + 1, 'loss': float(np.mean(losses)), 'accuracy': float(np.mean(hits)),
                       'seconds': time.time() - started, **(check_losses() if checks else {})}
                if monitor and cfg.eval_every and ((update + 1) % cfg.eval_every == 0 or update + 1 == cfg.updates):
                    row.update(check_rollouts())
                    print(f'  update {update + 1}: held-out F1@50 {row["heldout_f1@50"]:.3f}, frame-F1 '
                          f'{row["heldout_frame_f1"]:.3f}', flush=True)
                self.history.append(row)
                stop = False
                if best is not None:
                    if row['validation_loss'] < best['loss']:
                        best = {'update': update + 1, 'loss': row['validation_loss'],
                                'state': {k: v.detach().clone() for k, v in net.state_dict().items()}}
                    stop = update + 1 - best['update'] >= 250 * cfg.early_stop_patience
                if stop or (update + 1) % 1000 == 0 or update + 1 == cfg.updates:
                    curve = ''.join(f', {key.replace("_", " ")} {row[key]:.4f}' for key in row
                                    if key.endswith('_loss'))
                    print(f'  update {update + 1}/{cfg.updates}: loss {row["loss"]:.4f}{curve}, accuracy '
                          f'{row["accuracy"]:.4f} ({row["seconds"]:.0f} s)', flush=True)
                losses, hits = [], []
                if stop:
                    break
        if best is not None:
            net.load_state_dict(best['state'])
            self.early_stop = {'best_update': best['update'], 'best_validation_loss': best['loss'],
                               'last_update': self.history[-1]['update'],
                               'validation_videos': [v.name for v in validation]}
            print(f'  kept the weights of update {best["update"]} (validation loss {best["loss"]:.4f}); '
                  f'trained {self.history[-1]["update"]} updates', flush=True)
        net.eval()
        return self

    def window_set(self, videos, obs, data):
        """Device tensors to draw training windows from ``videos`` (standardized ``obs``, ``trajectories`` output)."""
        import torch

        cfg, dev = self.config, device()
        # One table for all videos: each video's rows are followed by window_steps - 1 rows of zeros (the
        # training mean), so a look-ahead past its end reads missing values as the other agents do.
        pad = cfg.window_steps - 1
        width = obs[0].shape[1]
        table = torch.from_numpy(np.concatenate([np.vstack([o, np.zeros((pad, width), np.float32)])
                                                 for o in obs])).to(dev)

        def stacked(index):
            parts = [np.concatenate([np.pad(d[index][k], (0, pad)) for d in data]) for k in range(cfg.variants)]
            return torch.from_numpy(np.stack(parts)).to(dev)

        def padded(rows, value=0):
            return torch.from_numpy(np.concatenate([np.pad(row, (0, pad), constant_values=value)
                                                    for row in rows])).to(dev)

        lengths = np.array([len(o) for o in obs])
        out = {'table': table, 'offsets': np.cumsum([0] + [len(o) + pad for o in obs])[:-1], 'lengths': lengths,
               'video_p': lengths / lengths.sum(), 'near': [near_steps(v, cfg.near_steps) for v in videos],
               'start_cdfs': None, 'actions': stacked(0).long(), 'previous': stacked(1).long(),
               'returns': stacked(2), 'pauses': None, 'bout_starts': None, 'bout_weights': None}
        if cfg.pause_loss_weight > 1:
            out['pauses'] = padded([short_pause_mask(video.labels) for video in videos])
        if cfg.bout_start_loss_weight > 1:
            out['bout_starts'] = padded([bout_start_mask(video.labels) for video in videos])
        if cfg.bout_length_loss_power:
            out['bout_weights'] = padded(bout_length_weights([video.labels for video in videos],
                                                             cfg.bout_length_loss_power), 1.0)
        return out

    def sample_windows(self, data, count, context, rng):
        """(video, start step, trajectory variant) arrays for ``count`` windows, drawn as in training."""
        cfg = self.config
        vid = rng.choice(len(data['lengths']), size=count, p=data['video_p'])
        start = np.empty(count, dtype=np.int64)
        for i, v in enumerate(vid):
            near = data['near'][v]
            if rng.random() < cfg.near_start_prob and len(near):
                start[i] = near[rng.integers(len(near))] - rng.integers(context)
            elif data['start_cdfs'] is not None:
                cdf = data['start_cdfs'][v]
                start[i] = np.searchsorted(cdf, rng.random() * cdf[-1], side='right')
            else:
                start[i] = rng.integers(data['lengths'][v] - context + 1)
        start = np.clip(start, 0, data['lengths'][vid] - context)
        return vid, start, rng.integers(cfg.variants, size=count)

    # ----- prediction -------------------------------------------------------------------------
    def rollout(self, obs, block=None):
        """Greedy actions and logit differences (circling - background) over a whole video (exact)."""
        import torch

        cfg, dev, net = self.config, device(), self.nets['dt']
        net.eval()
        if cfg.mirror_inference not in (0, 1):
            raise ValueError('mirror_inference must be 0 or 1')
        if cfg.bout_open_on_two_positive not in (0, 1):
            raise ValueError('bout_open_on_two_positive must be 0 or 1')
        obs = np.asarray(obs, dtype=np.float32)
        total = len(obs)
        views = [obs]
        if cfg.mirror_inference:
            source, sign = mirror_map(self.columns)
            views.append(obs[:, source] * sign)
        tables = []
        for view in views:
            x = self.inputs(view)
            padded = np.pad(x, ((0, cfg.window_steps - 1), (0, 0)))
            tables.append(torch.from_numpy(padded).to(dev))
        context = min(cfg.context_steps, total)
        block = block or cfg.rollout_block
        offsets = torch.arange(context, device=dev)
        look = torch.arange(cfg.window_steps, device=dev)
        actions = np.zeros(total, dtype=np.int8)
        advantage = np.zeros(total, dtype=np.float32)
        t = 0
        with torch.no_grad():
            while t < total:
                n = min(block, total - t)
                guess = actions[t - 1] if t else 0
                sequence = actions.copy()
                sequence[t:t + n] = guess
                previous = torch.from_numpy(np.r_[0, sequence[:-1]].astype(np.int64)).to(dev)
                j = np.arange(t, t + n)
                first = np.maximum(0, j - context + 1)  # causal: a step before the context end reads window 0
                rows = torch.from_numpy(first).to(dev)[:, None] + offsets
                window_rows = rows[..., None] + look
                previous_actions = previous[rows]
                returns = torch.full((n, context), cfg.target_return / cfg.return_scale, device=dev)
                batch_rows = torch.arange(n, device=dev)
                last = torch.from_numpy(j - first).to(dev)
                view_logits = []
                for table in tables:
                    states = table[window_rows].reshape(n, context, -1)
                    view_logits.append(net(states, previous_actions, returns)[batch_rows, last])
                logits = view_logits[0] if len(view_logits) == 1 else (view_logits[0] + view_logits[1]) * 0.5
                logits = logits.cpu().numpy()
                difference = logits[:, 1] - logits[:, 0]
                threshold = 0.0 if guess else cfg.bout_open_margin
                predicted = difference > threshold
                if not guess and cfg.bout_open_on_two_positive:
                    # A block's first prediction uses the last committed advantage. Within the block,
                    # guesses and their advantages are exact up to the first action change.
                    positive = difference > 0
                    preceding_positive = np.r_[t > 0 and advantage[t - 1] > 0, positive[:-1]]
                    predicted |= preceding_positive & positive
                wrong = np.flatnonzero(predicted != guess)
                keep = int(wrong[0]) + 1 if len(wrong) else n
                actions[t:t + keep], advantage[t:t + keep] = predicted[:keep], difference[:keep]
                t += keep
        return actions, advantage

    def predict_spans(self, obs, frame_count):
        actions, advantage = self.rollout(obs)
        modes, durations = trajectory_states(actions)
        spans = [(start, end, 1 / (1 + np.exp(-float(np.mean(advantage[a:b + 1])))))
                 for start, end, a, b in action_spans(actions, frame_count)]
        return spans, {'action': actions, 'mode': modes, 'duration': durations, 'advantage': advantage}

    def preferences(self, x):
        raise NotImplementedError('the Decision Transformer acts on trajectories; use rollout or predict_spans')

