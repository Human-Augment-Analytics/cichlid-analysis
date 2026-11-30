"""Step-level observations: the mean of the shared frame features over each 15-frame step.

A feature set that ends in 'flow' or 'flowdino' (for example 'pairmotionflow') is its base set plus the
computer-vision step columns of ``<data dir>/<video>_cvsteps.npz`` (models/common/cv_steps.py): the optical-flow
columns, and with 'flowdino' also the DINOv2 embedding of the pair crop.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from models.common.config import DATA_DIR, OUTPUTS
from models.common.frame_model import base_feature_columns, extra_tables, feature_table
from models.logistic_regression.features import FEATURE_SOURCE
from models.rl_fqi.mdp import STEP, n_steps

CACHE_DIR = OUTPUTS / 'rl_fqi_steps'
CHUNK = STEP * 12_000


def _signature(video, feature, frame_count, data_dir):
    inputs = [Path(data_dir) / f'{video}.parquet', Path(data_dir) / f'{video}_pairs.parquet']
    return {'frames': int(frame_count), 'feature': feature, 'step': STEP, 'feature_source': FEATURE_SOURCE,
            'inputs': {p.name: p.stat().st_size for p in inputs if p.exists()}}


CV_SUFFIXES = ('flowdino', 'flow')


def split_cv(feature):
    """(base feature set, CV column groups): 'pairmotionflowdino' -> ('pairmotion', ('flow', 'dino'))."""
    for suffix in CV_SUFFIXES:
        if feature.endswith(suffix) and feature != suffix:
            return feature[:-len(suffix)], ('flow', 'dino') if suffix == 'flowdino' else ('flow',)
    return feature, ()


def describe(feature):
    from models.common.frame_model import DESCRIPTIONS

    base, groups = split_cv(feature)
    extra = {'flow': 'optical-flow rotation and motion of the closest fish pair and of the whole frame',
             'dino': 'the DINOv2 embedding of the pair crop'}
    return DESCRIPTIONS[base] + ''.join(f', plus {extra[g]}' for g in groups)


# Signed rotation columns (+ = clockwise on screen) enter as magnitudes: circling goes both ways, and a signed input
# would let a model learn the direction preference of its training videos.
SIGNED = ('flow_omega_mid', 'flow_omega_act', 'flow_sign_mid', 'flow_sign_act', 'frame_omega', 'frame_sign')


def cv_steps(video, groups, steps, data_dir=DATA_DIR):
    """CV step columns of ``groups``; a short file is padded with missing values to ``steps`` rows.

    The signed rotation columns become their absolute values, renamed '<name>_abs' (duplicates are dropped).
    """
    path = Path(data_dir) / f'{video}_cvsteps.npz'
    if not path.exists():
        raise FileNotFoundError(f'{path} not found: run python -m models.common.cv_steps for {video}')
    saved = np.load(path, allow_pickle=False)
    blocks, columns = [], []
    for group in groups:
        values = saved[group].astype(np.float32)
        if abs(len(values) - steps) > 1:
            raise ValueError(f'{path}: {len(values)} steps, expected {steps}')
        out = np.full((steps, values.shape[1]), np.nan, np.float32)
        out[:min(steps, len(values))] = values[:steps]
        names = saved[f'{group}_columns'].tolist()
        if group == 'flow':
            keep = [i for i, n in enumerate(names) if n != 'flow_abs_sign_mid']  # = |flow_sign_mid|
            out, names = out[:, keep], [names[i] for i in keep]
            for i, n in enumerate(names):
                if n in SIGNED:
                    out[:, i], names[i] = np.abs(out[:, i]), f'{n}_abs'
        blocks.append(out)
        columns += names
    return np.hstack(blocks), columns


def step_observations(workdir, video, feature, meta, frame_count, data_dir=DATA_DIR):
    """(observations [steps, features], column names), cached in outputs/rl_fqi_steps/."""
    base, groups = split_cv(feature)
    if groups:
        obs, columns = step_observations(workdir, video, base, meta, frame_count, data_dir)
        extra, names = cv_steps(video, groups, len(obs), data_dir)
        return np.hstack([obs, extra]), columns + names
    signature = _signature(video, feature, frame_count, data_dir)
    path = CACHE_DIR / f'{video}_{feature}{"" if STEP == 15 else f"_step{STEP}"}.npz'
    info = path.with_suffix('.json')
    if path.exists() and info.exists() and json.loads(info.read_text()) == signature:
        saved = np.load(path, allow_pickle=False)
        return saved['obs'], saved['columns'].tolist()
    print(f'Building {STEP}-frame step observations: {video} ({feature})', flush=True)
    table = pl.scan_parquet(feature_table(video, frame_count))
    extras = extra_tables(workdir, video, feature, meta, frame_count)
    parts, columns = [], None
    for start in range(0, frame_count, CHUNK):
        chunk = base_feature_columns(table.slice(start, CHUNK).collect(), feature)
        for extra in extras:
            chunk = chunk.join(extra.slice(start, CHUNK), on='FrameNum', how='left')
        names = [c for c in chunk.columns if c != 'FrameNum']
        if columns is None:
            columns = names
        elif names != columns:
            raise ValueError(f'{video}: inconsistent feature columns between chunks')
        parts.append(chunk.group_by((pl.col('FrameNum') // STEP).alias('_step'), maintain_order=True)
                     .agg([pl.col(c).cast(pl.Float64).fill_nan(None).mean() for c in columns]))
    steps = pl.concat(parts).sort('_step')
    expected = n_steps(frame_count)
    if steps.height != expected or not np.array_equal(steps['_step'].to_numpy(), np.arange(expected)):
        raise ValueError(f'{video}: feature rows cover {steps.height} of {expected} steps')
    obs = steps.select(columns).to_numpy().astype(np.float32)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(path, obs=obs, columns=np.asarray(columns))
    info.write_text(json.dumps(signature, indent=2) + '\n')
    return obs, columns
