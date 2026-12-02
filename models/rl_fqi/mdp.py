"""The circling-segmentation decision process the agent learns to act in.

Terms
-----
step
    A block of ``STEP`` consecutive frames (15 frames, 0.5 s at 30 fps). The agent makes one
    decision per step. Step ``t`` covers frames ``t * STEP`` to ``(t + 1) * STEP - 1``.
mode ``m``
    The label the agent gave to the previous step: 1 if it was inside a predicted circling span,
    0 if not. Mode 0 at the first step.
duration ``d``
    The number of consecutive steps, up to and including the previous step, that have the
    current mode. The open predicted span therefore covers steps ``t - d`` to ``t - 1`` when ``m = 1``.
    The rewards use ``d`` (a closed span's IoU needs its start). The agent does not see it.
action ``a``
    The label for step ``t``: 1 circling, 0 not circling.
step observation
    The mean of the shared frame features over the frames of one step.
observation ``o_t``
    The look-ahead window: the step observations of steps ``t`` to ``t + 3``, concatenated. It covers
    the 60 frames (2 s) that start at step ``t`` (``Config.window_steps`` in fqi.py).
agent input
    The observation and the mode: whether a predicted span is open. The duration is not an input,
    so for the mismatch penalty the process is partially observed: the agent must infer from the
    observation whether an open span would match an annotated span.

Dynamics
--------
The observations come from the video and do not depend on the agent's actions (they are
exogenous). The mode and duration change deterministically: ``m' = a``, ``d' = d + 1`` if
``a == m``, otherwise ``d' = 1``. The rewards depend only on the state, the action and the
annotated spans. Thus one annotated step gives the exact transition and reward for every
action and every (mode, duration), which is what makes the learner sample efficient.

Rewards (in units of one correctly labelled step)
--------------------------------------------------
* The label of step ``t`` earns ``step_reward`` if it matches the annotation and ``-step_reward`` if
  not, the same for both labels. ``y_t`` is the annotated circling fraction of the step's frames, so
  labelling it circling earns ``step_reward * (2 y_t - 1)`` and background ``step_reward * (1 - 2 y_t)``.
  ``background_reward`` (1 by default) scales the reward for correctly labelled background: background earns
  ``step_reward * (background_reward * (1 - y_t) - y_t)``. With 0, a correct background step earns nothing while a
  missed circling step still costs ``step_reward`` and a false circling step still costs ``step_reward``: compared
  with the annotation's own labelling, a missed circling step then loses 2 units and a false one only 1.
* Each span change, opening (``m = 0``, ``a = 1``) or closing (``m = 1``, ``a = 0``), costs
  ``switch_cost``.
* Closing a span (``m = 1``, ``a = 0``), or leaving one open at the last step, costs
  ``mismatch_cost`` if its frame IoU with every annotated span is below ``match_iou``, and earns
  ``match_bonus`` otherwise. This approximates segmental F1@50 and replaces the minimum-length and
  gap-joining rules that the frame models need.
* ``mismatch_rule='no_overlap'`` changes the penalty: only a closed span that overlaps no annotated
  span (IoU 0) costs ``mismatch_cost``. A span with 0 < IoU < ``match_iou`` earns nothing, and one with
  IoU >= ``match_iou`` earns ``match_bonus``. The default, ``'below_match'``, is the rule above.

* ``no_overlap_cost`` (0 by default): a further ``-no_overlap_cost`` when a closed span (or one open at the
  last step) overlaps no annotated span at all (IoU 0), on top of ``mismatch_cost``: a false alarm costs more
  than a span that found a bout but missed the IoU threshold.
* ``miss_cost`` (0 by default): at the last step of each annotated span, a further ``-miss_cost`` if no
  step that covers the span's frames was labelled circling (the span is missed completely, so no predicted
  frame overlaps it). The state tells: at that step the action is background and, unless the span has one
  step, the mode has been background since before the span's first step (``duration >= t - first``; the
  durations must not be capped, as in the Decision Transformer's trajectories). The step rewards already
  cost a missed span about one unit per step; without this term a missed span costs less than a false span
  of the same length, which also pays ``switch_cost`` twice and ``mismatch_cost``.

``match_bonus`` is 0 by default. With discounting, a positive bonus is worth more the sooner it is
paid, so the agent learns to close a span as soon as it covers half of an annotated span, then
reopen it: every span is split in two. The penalties alone do not reward an early close.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass

import numpy as np

STEP = int(os.environ.get('CIRCLING_RL_STEP') or 15)
if STEP < 1 or 15 % STEP:
    raise SystemExit(f'CIRCLING_RL_STEP must divide 15 (1, 3, 5 or 15), not {STEP}')
# Steps in 0.5 s (15 frames). Rules written in 0.5 s steps multiply their step counts by it, so they keep their
# duration when CIRCLING_RL_STEP sets shorter steps.
STEP_SCALE = 15 // STEP


@dataclass(frozen=True)
class Reward:
    step_reward: float = 1.0
    switch_cost: float = 2.0
    match_bonus: float = 0.0
    mismatch_cost: float = 10.0
    match_iou: float = 0.5
    mismatch_rule: str = 'below_match'  # or 'no_overlap' (see the module docstring)
    miss_cost: float = 0.0  # cost of an annotated span with no step labelled circling (module docstring)
    background_reward: float = 1.0  # reward for a correctly labelled background step (0: positive labels only)
    no_overlap_cost: float = 0.0  # extra cost of a closed span that overlaps no annotated span (module docstring)

    def as_dict(self):
        return asdict(self)


def n_steps(frame_count, step=STEP):
    return -(-int(frame_count) // step)


def step_frames(start_step, end_step, frame_count, step=STEP):
    """Inclusive frame range of the inclusive step range."""
    return start_step * step, np.minimum((end_step + 1) * step, frame_count) - 1


def step_labels(spans, frame_count, step=STEP):
    """Annotated circling fraction of every step, from inclusive frame spans."""
    mask = np.zeros(n_steps(frame_count, step) * step, dtype=np.float32)
    for start, end in spans:
        mask[start:end + 1] = 1
    counts = np.full(len(mask) // step, step, dtype=np.float32)
    counts[-1] = frame_count - (len(counts) - 1) * step
    return mask.reshape(-1, step).sum(axis=1) / counts


def expert_states(labels):
    """(mode, duration) at every step when following the rounded annotation."""
    y = (np.asarray(labels) >= 0.5).astype(np.int8)
    mode = np.r_[0, y[:-1]].astype(np.int8)
    duration = np.ones(len(y), dtype=np.int64)
    for t in range(1, len(y)):
        duration[t] = duration[t - 1] + 1 if t >= 2 and y[t - 1] == y[t - 2] else 1
    return mode, duration


def best_iou(start, end, spans):
    """Largest inclusive-frame IoU of each predicted (start, end) with merged, sorted spans."""
    start, end = np.asarray(start, dtype=np.int64), np.asarray(end, dtype=np.int64)
    best = np.zeros(len(start))
    if not len(spans) or not len(start):
        return best
    spans = np.asarray(spans, dtype=np.int64)
    lo = np.searchsorted(spans[:, 1], start, side='left')
    hi = np.searchsorted(spans[:, 0], end, side='right')
    length = end - start + 1
    for k in range(int(np.max(hi - lo, initial=0))):
        index = lo + k
        valid = index < hi
        i = np.minimum(index, len(spans) - 1)
        inter = np.minimum(spans[i, 1], end) - np.maximum(spans[i, 0], start) + 1
        union = length + spans[i, 1] - spans[i, 0] + 1 - inter
        best = np.where(valid & (inter > 0), np.maximum(best, inter / union), best)
    return best


def merged_spans(spans):
    out = []
    for start, end in sorted(spans):
        if out and start <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return np.asarray(out, dtype=np.int64).reshape(-1, 2)


JITTER_LIMIT = 60  # frames (2 s): the largest move of a jittered span boundary


def jitter_spans(spans, frame_count, sigma, rng, limit=JITTER_LIMIT):
    """Training augmentation: move each span start and end by its own random number of frames.

    Each shift is normal with mean 0 and standard deviation ``sigma`` frames, truncated (redrawn) to
    ``[-k, k]`` with ``k = min(limit, span length // 4)``, then rounded. So no boundary moves more than
    ``limit`` frames and a span keeps at least half its length. The result is clipped to the video
    and merged again.
    """
    spans = np.asarray(spans, dtype=np.int64).reshape(-1, 2)
    if sigma <= 0 or not len(spans):
        return spans
    bound = np.broadcast_to(np.minimum(limit, (spans[:, 1] - spans[:, 0] + 1) // 4)[:, None], spans.shape)
    shift = np.where(bound > 0, rng.normal(0, sigma, spans.shape), 0.0)  # spans under 4 frames stay put
    outside = np.abs(shift) > bound
    while outside.any():
        shift[outside] = rng.normal(0, sigma, int(outside.sum()))
        outside = np.abs(shift) > bound
    shift = np.rint(shift).astype(np.int64)
    moved = np.clip(spans + shift, 0, frame_count - 1)
    return merged_spans(moved.tolist())


def transition(mode, duration, action):
    mode, duration = np.asarray(mode), np.asarray(duration)
    action = np.broadcast_to(np.asarray(action, dtype=np.int8), mode.shape)
    return action.copy(), np.where(action == mode, duration + 1, 1)


def rewards(t, mode, duration, action, labels, spans, frame_count, reward, step=STEP):
    """Reward of taking ``action`` in state (step ``t``, ``mode``, ``duration``); vectorized.

    ``spans`` are the merged inclusive annotated frame spans of the video.
    """
    t, mode, duration = np.asarray(t), np.asarray(mode), np.asarray(duration)
    action = np.broadcast_to(np.asarray(action), t.shape)
    y = labels[t]
    # Symmetric: +step_reward per frame-share whose label matches the annotation, -step_reward otherwise.
    # With background_reward b (1 by default): background earns b * (1 - y) - y, so b = 0 rewards positive labels only.
    out = reward.step_reward * np.where(action == 1, 2 * y - 1, reward.background_reward * (1 - y) - y)
    out -= np.where(action != mode, reward.switch_cost, 0.0)
    last = len(labels) - 1
    close = (mode == 1) & (action == 0)
    open_at_end = (t == last) & (action == 1)
    ends = close | open_at_end
    if ends.any():
        first_step = np.where(mode == 1, t - duration, t)[ends]
        last_step = np.where(close, t - 1, t)[ends]
        start, end = step_frames(first_step, last_step, frame_count, step)
        iou = best_iou(start, end, spans)
        if reward.mismatch_rule == 'below_match':
            missed = iou < reward.match_iou
        elif reward.mismatch_rule == 'no_overlap':
            missed = iou <= 0
        else:
            raise ValueError(f'unknown mismatch_rule {reward.mismatch_rule!r} (below_match or no_overlap)')
        out[ends] += np.where(iou >= reward.match_iou, reward.match_bonus, 0.0) - np.where(missed, reward.mismatch_cost, 0.0)
        out[ends] -= np.where(iou <= 0, reward.no_overlap_cost, 0.0)
    if reward.miss_cost:
        out -= reward.miss_cost * missed_span_end(t, mode, duration, action, spans, step)
    return out


def missed_span_end(t, mode, duration, action, spans, step=STEP):
    """True where step ``t`` is the last step of an annotated span and no step of the span was labelled circling.

    The steps that cover span frames [s, e] are ``s // step`` to ``e // step``. ``mode`` and ``duration`` are the
    previous action and the number of steps it has lasted (``trajectory_states``), so background since before the
    span's first step ``f`` means ``mode == 0`` and ``duration >= t - f``.
    """
    spans = np.asarray(spans, dtype=np.int64).reshape(-1, 2)
    first_of = {}
    for s, e in spans:  # merged spans; two short spans can end in the same step: the earlier first step counts
        last = int(e // step)
        first_of[last] = min(first_of.get(last, last), int(s // step))
    if not first_of:
        return np.zeros(np.shape(t), dtype=bool)
    lasts = np.fromiter(first_of, dtype=np.int64)
    firsts = np.fromiter(first_of.values(), dtype=np.int64)
    order = np.argsort(lasts)
    lasts, firsts = lasts[order], firsts[order]
    index = np.clip(np.searchsorted(lasts, t), 0, len(lasts) - 1)
    at_end = lasts[index] == t
    first = firsts[index]
    background_before = (t == first) | ((mode == 0) & (duration >= t - first))
    return at_end & (action == 0) & background_before


def greedy_rollout(q_table):
    """Act greedily on ``q_table[t, mode, action]``; return actions, modes, durations and advantages."""
    steps = len(q_table)
    actions = np.zeros(steps, dtype=np.int8)
    modes = np.zeros(steps, dtype=np.int8)
    durations = np.ones(steps, dtype=np.int64)
    advantage = np.zeros(steps)
    m, d = 0, 1
    for t in range(steps):
        q = q_table[t, m]
        a = int(q[1] > q[0])
        modes[t], durations[t], actions[t], advantage[t] = m, d, a, q[1] - q[0]
        d = d + 1 if a == m else 1
        m = a
    return actions, modes, durations, advantage


def action_spans(actions, frame_count, step=STEP):
    """Inclusive frame spans of the runs of circling actions, with their step ranges."""
    a = np.r_[0, np.asarray(actions, dtype=np.int8), 0]
    change = np.diff(a)
    first, last = np.flatnonzero(change == 1), np.flatnonzero(change == -1) - 1
    start, end = step_frames(first, last, frame_count, step)
    return [(int(s), int(e), int(f), int(l)) for s, e, f, l in zip(start, end, first, last)]
