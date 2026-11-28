"""Step-level observations: the mean of the shared frame features over each 15-frame step."""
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


def step_observations(workdir, video, feature, meta, frame_count, data_dir=DATA_DIR):
    """(observations [steps, features], column names), cached in outputs/rl_fqi_steps/."""
    signature = _signature(video, feature, frame_count, data_dir)
    path = CACHE_DIR / f'{video}_{feature}.npz'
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
