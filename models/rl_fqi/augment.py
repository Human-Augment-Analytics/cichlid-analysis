"""Training-set preparation for the RL agents: drop long empty stretches, and add a mirrored copy of each video.

Both apply to the training videos only; held-out and test videos are always scored whole and unchanged.

Terms
-----
event step
    A step with annotated circling or one that overlaps a reviewed hard-negative interval.
empty stretch
    Steps more than ``margin`` seconds from every event step. ``filter_empty`` keeps the steps within the margin
    and a random ``background_share`` of the empty steps, in contiguous ``chunk`` -second pieces (so the agents still
    see long quiet periods, as on a live stream). Each kept run of steps becomes its own training video ("piece"),
    whose last step ends its episodes. With a 30 s margin, circling is about a third of the kept steps instead of 5%.
mirrored copy
    The same video seen upside down (image y -> -y). Every angle becomes its negative, so a clockwise bout becomes
    an anticlockwise one with the same label: sines of angles and angular rates change sign, cosines, distances,
    speeds and unsigned values do not. An aggregated signed value maps as mean -> -mean, min -> -max, max -> -min.
    Adding one mirrored copy of every training video makes clockwise and anticlockwise circling exactly equal.
augmented copy
    ``copies`` extra copies of every training video (and of its mirror image), each with random transforms:
    swap   - with probability ``swap``, fish 1 and fish 2 of every pair change roles (exact: the step values are
             means over frames of per-frame means/minima/maxima over all pairs);
    zoom   - pixel distances times exp(U(-zoom, zoom)) (another camera height; the rule_close flags are kept, so
             this is approximate near the closeness threshold);
    speed  - the video played exp(U(-speed, speed)) times as fast: steps resampled (nearest), angular rates and
             trailing turn counts times the factor, keypoint motion log1p(f * expm1(x)), spans rescaled;
    track dropout - short gaps (1-6 steps, a share ``dropout`` of the paired steps) in which the second fish is
             lost: pair columns missing, pair_count 0, at most one track;
    noise  - Gaussian noise of ``noise`` times each column's standard deviation (counts and 0/1 flags unchanged).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from models.rl_fqi.mdp import STEP, step_labels

FPS = 30


def signed(name):
    """True for a column whose value changes sign in the mirror image."""
    return '_sin' in name or '_rad_s' in name or name == 'rule_orbit_rate'


def mirror_map(columns):
    """(source index, sign) per column: mirrored[:, i] = sign[i] * obs[:, source[i]]."""
    index = {c: i for i, c in enumerate(columns)}
    source, sign = np.arange(len(columns)), np.ones(len(columns), dtype=np.float32)
    for i, name in enumerate(columns):
        if name.startswith('dino_'):
            raise ValueError('image embeddings cannot be mirrored from the features; recompute them on flipped crops')
        if not signed(name):
            continue
        sign[i] = -1.0
        for a, b in (('_min', '_max'), ('_max', '_min')):
            if name.endswith(a):
                partner = name[:-len(a)] + b
                if partner not in index:
                    raise ValueError(f'{name}: signed {a[1:]} without its {b[1:]} column cannot be mirrored')
                source[i] = index[partner]
    return source, sign


def mirrored(video, columns):
    source, sign = mirror_map(columns)
    return replace(video, name=f'{video.name}~mirror', obs=(video.obs[:, source] * sign).astype(np.float32))


def piece(video, first, last):
    """Steps first .. last - 1 of a video as a video of their own (spans clipped and shifted)."""
    start = first * STEP
    frames = min(last * STEP, video.frame_count) - start
    spans = [(max(s, start) - start, min(e, start + frames - 1) - start) for s, e in video.spans
             if e >= start and s < start + frames]
    spans = np.asarray(spans, dtype=np.int64).reshape(-1, 2)
    labels = step_labels(spans, frames)
    return replace(video, name=f'{video.name}@{first}', obs=video.obs[first:last], frame_count=int(frames),
                   spans=spans, labels=labels,
                   reviewed=None if video.reviewed is None else video.reviewed[first:last])


def filter_empty(video, margin_s=30.0, background_share=0.05, chunk_s=60.0, rng=None):
    """The video's steps within ``margin_s`` of an event plus some empty chunks, as a list of pieces."""
    rng = rng or np.random.default_rng(0)
    events = video.labels > 0
    if video.reviewed is not None:
        events = events | video.reviewed
    margin, chunk = int(margin_s * FPS / STEP), max(1, int(chunk_s * FPS / STEP))
    count = np.r_[0, np.cumsum(events)]
    t = np.arange(len(events))
    keep = (count[np.minimum(t + margin + 1, len(t))] - count[np.maximum(t - margin, 0)]) > 0
    empty = np.flatnonzero(~keep)
    if background_share > 0 and len(empty):
        starts = empty[::chunk]  # chunk-length blocks of empty steps; a share of them is kept whole
        for s in starts[rng.random(len(starts)) < background_share]:
            keep[s:s + chunk] = True
    change = np.diff(np.r_[0, keep.astype(np.int8), 0])
    return [piece(video, a, b) for a, b in zip(np.flatnonzero(change == 1), np.flatnonzero(change == -1))]


KEYPOINTS = ('Nose', 'LeftEye', 'RightEye', 'Head', 'Spine1', 'Spine2', 'Spine3', 'Spine4', 'Peduncle', 'TailTip')
FLAGS = ('track_count', 'pair_count', 'rule_close', 'rule_start', 'rule_keep', 'rule_floor_known')
SWAPS = (('_1_', '_2_'), ('nose1_tailtip2', 'nose2_tailtip1'), ('nose1_spine4of2', 'nose2_spine4of1'))


def _partner(name, negated):
    """Column that holds ``name``'s value after negation: min <-> max when the value changes sign."""
    if negated:
        for a, b in (('_min', '_max'), ('_max', '_min')):
            if name.endswith(a):
                return name[:-len(a)] + b
    return name


def swap_map(columns):
    """(source index, sign) for exchanging the roles of fish 1 and fish 2 in every pair.

    bearing_1 <-> bearing_2, d_heading_1 <-> d_heading_2, nose1-tail2 <-> nose2-tail1 and so on; the relative heading
    (fish 2 minus fish 1) changes sign (sin negated, cos kept); the orbital angle (direction from fish 1 to fish 2)
    turns by pi (sin and cos negated); its rate, the distances between the centroids and the noses do not change.
    """
    index = {c: i for i, c in enumerate(columns)}
    source, sign = np.arange(len(columns)), np.ones(len(columns), dtype=np.float32)
    for i, name in enumerate(columns):
        other = name
        for a, b in SWAPS:
            if a in name:
                other = name.replace(a, b)
            elif b in name:
                other = name.replace(b, a)
        negated = name.startswith('rel_heading_rad_sin') or name.startswith('orbital_rad_')
        other = _partner(other, negated)
        if other not in index:
            raise ValueError(f'{name}: no column {other} to swap with')
        source[i], sign[i] = index[other], -1.0 if negated else 1.0
    return source, sign


def swap_copy_plan(columns):
    """Names and (source, sign) of the swapped value of every column whose swapped value is not already a column.

    Only the columns that change sign under the fish swap qualify: rel_heading_rad_sin_mean -> its negation,
    rel_heading_rad_sin_min -> minus rel_heading_rad_sin_max, and the same for the orbital sine and cosine. A column that
    only exchanges places (bearing_1_* <-> bearing_2_*, nose1-tail2 <-> nose2-tail1) already has its swapped value in
    the other column of the pair, so it gets no copy.
    """
    source, sign = swap_map(columns)
    return [(f'swap_{name}', int(source[i]), float(sign[i])) for i, name in enumerate(columns) if sign[i] < 0]


def swap_copy_features(obs, plan):
    obs = np.asarray(obs, dtype=np.float32)
    if not plan:
        return np.zeros((len(obs), 0), dtype=np.float32)
    return (obs[:, [j for _, j, _ in plan]] * np.array([s for *_, s in plan], dtype=np.float32)).astype(np.float32)


def symmetric_plan(columns):
    """Swap-invariant features of the pair columns: names and (kind, i, j) for ``symmetric_features``.

    For each pair of columns that exchange under ``swap_map`` (bearing_1 / bearing_2, nose1-tail2 / nose2-tail1, ...):
    their mean and half their absolute difference. For each column that changes sign (relative-heading sine, orbital
    sine and cosine): the absolute value of the step mean, and the largest absolute value of its min and max.
    Columns that do not change under the swap are already invariant and get nothing.
    """
    source, sign = swap_map(columns)
    plan = []
    for i, name in enumerate(columns):
        j = int(source[i])
        if sign[i] > 0 and j > i:
            plan += [(f'sym_mean_{name}', 'mean', i, j), (f'sym_absdiff_{name}', 'absdiff', i, j)]
        elif sign[i] < 0 and j == i:
            plan.append((f'sym_abs_{name}', 'abs', i, i))
        elif sign[i] < 0 and j > i:
            plan.append((f'sym_absmax_{name.rsplit("_", 1)[0]}', 'absmax', i, j))
    return plan


def symmetric_features(obs, columns, plan=None):
    """(steps, features) array of the ``symmetric_plan`` features of step observations; NaN stays NaN."""
    obs = np.asarray(obs, dtype=np.float32)
    out = []
    for _, kind, i, j in plan if plan is not None else symmetric_plan(columns):
        a, b = obs[:, i], obs[:, j]
        out.append({'mean': (a + b) / 2, 'absdiff': np.abs(a - b) / 2, 'abs': np.abs(a),
                    'absmax': np.maximum(np.abs(a), np.abs(b))}[kind])
    return np.stack(out, axis=1).astype(np.float32) if out else np.zeros((len(obs), 0), dtype=np.float32)


def swapped(video, columns):
    source, sign = swap_map(columns)
    return replace(video, name=f'{video.name}~swap', obs=(video.obs[:, source] * sign).astype(np.float32))


def _is(kind, name):
    base = name.removesuffix('_trailing30')
    if kind == 'px':
        return '_px' in name
    if kind == 'rate':
        return ('_rad_s_' in name or name.endswith('_rad_s') or name == 'rule_orbit_rate' or name.startswith('rule_turns_')
                or base in ('turn_mean', 'turn_max'))
    if kind == 'motion':
        return base.rsplit('_', 1)[0] in KEYPOINTS
    if kind == 'flag':
        return base in FLAGS
    if kind == 'pair':
        return (name.startswith(('centroid_distance', 'dist_', 'd_heading', 'd_orbital', 'orbital_', 'rel_heading',
                                 'bearing_')) or name in ('rule_closest_dist_px', 'rule_orbit_rate'))
    raise ValueError(kind)


def zoomed(video, columns, factor):
    obs = video.obs.copy()
    cols = [i for i, c in enumerate(columns) if _is('px', c)]
    obs[:, cols] *= factor
    return replace(video, name=f'{video.name}~zoom{factor:.2f}', obs=obs)


def time_scaled(video, columns, factor):
    """The video ``factor`` times as fast (factor > 1: shorter, quicker turns)."""
    n = len(video.obs)
    m = max(1, int(round(n / factor)))
    src = np.minimum(np.rint(np.arange(m) * factor).astype(int), n - 1)
    obs = video.obs[src].copy()
    rate = [i for i, c in enumerate(columns) if _is('rate', c)]
    motion = [i for i, c in enumerate(columns) if _is('motion', c)]
    obs[:, rate] *= factor
    obs[:, motion] = np.log1p(factor * np.expm1(obs[:, motion]))
    frames = m * STEP
    spans = [(int(s / factor), min(int(e / factor), frames - 1)) for s, e in video.spans if int(s / factor) < frames]
    spans = np.asarray([(s, e) for s, e in spans if e >= s], dtype=np.int64).reshape(-1, 2)
    return replace(video, name=f'{video.name}~speed{factor:.2f}', obs=obs.astype(np.float32), frame_count=frames,
                   spans=spans, labels=step_labels(spans, frames),
                   reviewed=None if video.reviewed is None else video.reviewed[src])


def track_dropout(video, columns, share, rng, longest=6):
    """Gaps of 1..longest steps in which only one fish is tracked, starting at ``share`` of the paired steps."""
    obs = video.obs.copy()
    index = {c: i for i, c in enumerate(columns)}
    pair = [i for i, c in enumerate(columns) if _is('pair', c)]
    paired = np.flatnonzero(np.nan_to_num(obs[:, index['pair_count']]) > 0)
    for s in paired[rng.random(len(paired)) < share / ((longest + 1) / 2)]:
        e = s + int(rng.integers(1, longest + 1))
        obs[s:e, pair] = np.nan
        obs[s:e, index['pair_count']] = 0
        obs[s:e, index['track_count']] = np.minimum(obs[s:e, index['track_count']], 1)
        if 'rule_close' in index:
            obs[s:e, index['rule_close']] = 0
    return replace(video, name=f'{video.name}~drop', obs=obs)


def noisy(video, columns, sd, rng):
    obs = video.obs.copy()
    cols = [i for i, c in enumerate(columns) if not _is('flag', c)]
    with np.errstate(invalid='ignore'):
        std = np.nan_to_num(np.nanstd(obs[:, cols], axis=0))
    obs[:, cols] += (rng.normal(size=(len(obs), len(cols))) * sd * std).astype(np.float32)
    return replace(video, name=f'{video.name}~noise', obs=obs)


def augmented(video, columns, rng, swap=0.0, zoom=0.0, speed=0.0, dropout=0.0, noise=0.0):
    """One randomly transformed copy of a training video (see the module docstring)."""
    out = video
    if swap and rng.random() < swap:
        out = swapped(out, columns)
    if zoom:
        out = zoomed(out, columns, float(np.exp(rng.uniform(-zoom, zoom))))
    if speed:
        out = time_scaled(out, columns, float(np.exp(rng.uniform(-speed, speed))))
    if dropout:
        out = track_dropout(out, columns, dropout, rng)
    if noise:
        out = noisy(out, columns, noise, rng)
    return replace(out, name=f'{out.name}#{rng.integers(1 << 30)}')


def training_set(videos, columns, mirror=True, margin_s=30.0, background_share=0.05, chunk_s=60.0, seed=0,
                 copies=0, swap=0.0, zoom=0.0, speed=0.0, dropout=0.0, noise=0.0):
    """Training videos -> (mirrored copies added) -> (augmented copies added) -> (empty stretches dropped, if
    margin_s > 0) pieces."""
    rng = np.random.default_rng(seed)
    out = list(videos) + ([mirrored(v, columns) for v in videos] if mirror else [])
    out += [augmented(v, columns, rng, swap, zoom, speed, dropout, noise) for _ in range(copies) for v in list(out)]
    if margin_s and margin_s > 0:
        out = [p for v in out for p in filter_empty(v, margin_s, background_share, chunk_s, rng)]
    return out


def describe(videos, pieces):
    steps = lambda vs: sum(len(v.labels) for v in vs)  # noqa: E731
    circling = lambda vs: sum(int((v.labels >= 0.5).sum()) for v in vs)  # noqa: E731
    return (f'{len(pieces)} training pieces, {steps(pieces):,} steps ({circling(pieces) / max(1, steps(pieces)):.1%} '
            f'circling) from {len(videos)} videos, {steps(videos):,} steps ({circling(videos) / steps(videos):.1%})')
