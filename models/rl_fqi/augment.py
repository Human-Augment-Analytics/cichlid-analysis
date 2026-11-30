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


def training_set(videos, columns, mirror=True, margin_s=30.0, background_share=0.05, chunk_s=60.0, seed=0):
    """Training videos -> (mirrored copies added) -> (empty stretches dropped, if margin_s > 0) pieces."""
    rng = np.random.default_rng(seed)
    out = list(videos) + ([mirrored(v, columns) for v in videos] if mirror else [])
    if margin_s and margin_s > 0:
        out = [p for v in out for p in filter_empty(v, margin_s, background_share, chunk_s, rng)]
    return out


def describe(videos, pieces):
    steps = lambda vs: sum(len(v.labels) for v in vs)  # noqa: E731
    circling = lambda vs: sum(int((v.labels >= 0.5).sum()) for v in vs)  # noqa: E731
    return (f'{len(pieces)} training pieces, {steps(pieces):,} steps ({circling(pieces) / max(1, steps(pieces)):.1%} '
            f'circling) from {len(videos)} videos, {steps(videos):,} steps ({circling(videos) / steps(videos):.1%})')
