"""Replay environment and state encoding shared by the PPO and DDPG agents.

The environment replays the annotated training videos. It uses the same decision process as
the FQI agent (models/rl_fqi/mdp.py): 15-frame steps, the mode and duration state, the
2 s look-ahead observation window and the same rewards. Thus the three agents differ only in the
learning algorithm.

Terms
-----
episode
    ``episode_steps`` consecutive steps of one video, from a start step to the episode end. The
    agent starts each episode in mode 0. At the last step of a video the episode ends (terminal).
    Otherwise it is cut after ``episode_steps`` (truncated), and the learner bootstraps from the
    value of the next state.
start step
    With probability ``near_start_prob``, a random step from ``near_steps`` before an annotated span
    (or a reviewed hard negative) up to its end. Otherwise a uniformly random step. Episodes therefore
    see circling much more often than its 2-3% share of the frames, without a change to the rewards.
label variant
    With ``jitter_frames > 0`` (augmentation), each video has ``jitter_variants`` copies of its
    annotation with randomly moved span boundaries (``mdp.jitter_spans``). Each episode draws one
    copy and earns its rewards from it.
"""
from __future__ import annotations

import numpy as np

from models.rl_fqi.fqi import look_ahead
from models.rl_fqi.mdp import rewards, transition

EXTRA_INPUTS = 1  # the mode; the duration only determines the rewards, as for FQI


def normalization(videos):
    """Per-column mean and standard deviation of the step observations of all training steps."""
    stacked = np.concatenate([v.obs for v in videos])
    mean = np.nanmean(stacked, axis=0)
    std = np.nanstd(stacked, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0)
    return mean.astype(np.float32), std.astype(np.float32)


def normalized(obs, mean, std):
    """Standardized step observations; missing values become 0 (the training mean)."""
    return np.nan_to_num((np.asarray(obs, dtype=np.float32) - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)


def encode(window, mode):
    """Network input: normalized look-ahead window and mode."""
    out = np.empty((len(window), window.shape[1] + EXTRA_INPUTS), dtype=np.float32)
    out[:, :window.shape[1]] = np.nan_to_num(window, nan=0.0)
    out[:, window.shape[1]] = mode
    return out


def table_inputs(obs_normalized, first, last, window_steps):
    """Inputs for steps ``first..last-1`` in both modes, row order (t, mode)."""
    window = look_ahead(obs_normalized, np.arange(first, last), window_steps)
    return encode(np.repeat(window, 2, axis=0), np.tile([0, 1], last - first))


class ReplayEnv:
    """``n_envs`` parallel episodes over the training videos."""

    def __init__(self, videos, obs_normalized, reward, window_steps, n_envs, episode_steps, near_steps,
                 near_start_prob, rng, jitter_frames=0, jitter_variants=1, jitter_seed=0):
        self.videos, self.obs, self.reward = videos, obs_normalized, reward
        # A separate generator: the episodes (start steps and videos) are the same with and without jitter.
        jitter = np.random.default_rng(jitter_seed) if jitter_frames > 0 else None
        self.variants = [[v.jittered(jitter_frames, jitter) for _ in range(jitter_variants)] if jitter is not None
                         else [v] for v in videos]
        self.window_steps, self.n, self.episode_steps = window_steps, n_envs, episode_steps
        self.near_start_prob, self.rng = near_start_prob, rng
        self.lengths = np.array([len(v.labels) for v in videos])
        self.video_p = self.lengths / self.lengths.sum()
        self.near = []
        for video in videos:
            interest = video.labels > 0
            if video.reviewed is not None:
                interest = interest | video.reviewed
            change = np.diff(np.r_[0, interest.astype(np.int8), 0])
            starts, ends = np.flatnonzero(change == 1), np.flatnonzero(change == -1)
            near = np.zeros(len(video.labels), dtype=bool)
            for s, e in zip(starts, ends):
                near[max(0, s - near_steps):e] = True
            self.near.append(np.flatnonzero(near))
        self.vid = np.zeros(n_envs, dtype=np.int64)
        self.variant = np.zeros(n_envs, dtype=np.int64)
        self.variant_rng = jitter
        self.t = np.zeros(n_envs, dtype=np.int64)
        self.mode = np.zeros(n_envs, dtype=np.int8)
        self.duration = np.ones(n_envs, dtype=np.int64)
        self.left = np.zeros(n_envs, dtype=np.int64)
        self.reset(np.arange(n_envs))

    def reset(self, index):
        index = np.asarray(index)
        if not len(index):
            return
        vid = self.rng.choice(len(self.videos), size=len(index), p=self.video_p)
        t = np.empty(len(index), dtype=np.int64)
        near = self.rng.random(len(index)) < self.near_start_prob
        for i, (v, close) in enumerate(zip(vid, near)):
            pool = self.near[v]
            t[i] = pool[self.rng.integers(len(pool))] if close and len(pool) else self.rng.integers(self.lengths[v])
        self.vid[index], self.t[index] = vid, t
        if self.variant_rng is not None:
            self.variant[index] = self.variant_rng.integers(len(self.variants[0]), size=len(index))
        self.mode[index], self.duration[index] = 0, 1
        self.left[index] = self.episode_steps

    def inputs(self, vid=None, t=None, mode=None):
        vid = self.vid if vid is None else vid
        t = self.t if t is None else t
        mode = self.mode if mode is None else mode
        window = np.empty((len(t), self.obs[0].shape[1] * self.window_steps), dtype=np.float32)
        for v in np.unique(vid):
            sel = vid == v
            window[sel] = look_ahead(self.obs[v], t[sel], self.window_steps)
        return encode(window, mode)

    def step(self, action):
        """Apply ``action`` (0/1 per env). Returns a dict with the transition, before any reset."""
        action = np.asarray(action, dtype=np.int8)
        r = np.empty(self.n)
        for v, k in {(int(v), int(k)) for v, k in zip(self.vid, self.variant)}:
            sel = (self.vid == v) & (self.variant == k)
            video = self.variants[v][k]
            r[sel] = rewards(self.t[sel], self.mode[sel], self.duration[sel], action[sel], video.labels,
                             video.spans, video.frame_count, self.reward)
        terminal = self.t == self.lengths[self.vid] - 1
        mode, duration = transition(self.mode, self.duration, action)
        out = {'vid': self.vid.copy(), 't': self.t.copy(), 'mode': self.mode.copy(),
               'duration': self.duration.copy(), 'action': action, 'reward': r, 'terminal': terminal,
               'next_t': np.minimum(self.t + 1, self.lengths[self.vid] - 1), 'next_mode': mode,
               'next_duration': duration}
        self.t, self.mode, self.duration = out['next_t'].copy(), mode.copy(), duration.copy()
        self.left -= 1
        out['truncated'] = ~terminal & (self.left <= 0)
        self.reset(np.flatnonzero(terminal | out['truncated']))
        return out
