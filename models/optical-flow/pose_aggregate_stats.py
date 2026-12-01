"""Aggregate per-video, turn-stratified (<3, 3-6, >6), and overall MAE / RMSE /
direction stats from the consolidated Method B predictions CSV.

Usage (from the repository root)
--------------------------------
    python models/optical-flow/pose_aggregate_stats.py \
        [outputs/optical-flow/num-turns/all_videos_num_turns.csv]

Reads the consolidated predictions CSV and writes `summary.txt` in the same
directory.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_PRED_CSV = Path('outputs/optical-flow/num-turns/all_videos_num_turns.csv')


def _bucket_stats(df: pd.DataFrame) -> dict:
    gt = df['No. of turns/circles'].astype(float)
    pred = df['pred_num_turns'].astype(float)
    err = pred - gt
    return dict(
        n=int(len(df)),
        dir_correct=int((df['pred_direction'] == df['Rotation direction']).sum()),
        dir_pct=float(100 * (df['pred_direction'] == df['Rotation direction']).mean()),
        exact_pct=float(100 * (pred == gt).mean()),
        w05_pct=float(100 * (np.abs(err) <= 0.5).mean()),
        w1_pct=float(100 * (np.abs(err) <= 1.0).mean()),
        w2_pct=float(100 * (np.abs(err) <= 2.0).mean()),
        mae=float(np.mean(np.abs(err))),
        rmse=float(np.sqrt(np.mean(err ** 2))),
    )


def _mae_or_nan(df: pd.DataFrame) -> float:
    if df.empty:
        return float('nan')
    return float(np.mean(np.abs(
        df['pred_num_turns'].astype(float) - df['No. of turns/circles'].astype(float)
    )))


def main():
    if len(sys.argv) >= 2 and sys.argv[1] in ('-h', '--help'):
        print(__doc__)
        sys.exit(0)

    arg_path = Path(sys.argv[1]) if len(sys.argv) >= 2 else DEFAULT_PRED_CSV
    pred_csv = arg_path / 'all_videos_num_turns.csv' if arg_path.is_dir() else arg_path
    if not pred_csv.exists():
        print(f'error: predictions CSV does not exist: {pred_csv}')
        sys.exit(2)

    df = pd.read_csv(pred_csv)
    scored = df.dropna(subset=['pred_num_turns', 'No. of turns/circles']).copy()
    scored['gt_turns'] = scored['No. of turns/circles'].astype(float)

    summary_lines = []

    def _emit(line=''):
        print(line)
        summary_lines.append(line)

    header = (f'{"video_id":<16}{"n":>5}{"dir%":>7}{"exact%":>8}{"<=0.5%":>8}'
              f'{"<=1%":>7}{"<=2%":>7}{"MAE":>8}{"MAE<3":>8}{"MAE3-6":>8}'
              f'{"MAE>6":>8}{"RMSE":>8}')
    _emit(header)
    _emit('-' * len(header))

    fmt = lambda x: f'{x:>8.2f}' if not np.isnan(x) else f'{"n/a":>8}'
    for vid_id, g in scored.groupby('video_id', sort=False):
        st = _bucket_stats(g)
        mae_lt3 = _mae_or_nan(g[g['gt_turns'] < 3])
        mae_3to6 = _mae_or_nan(g[(g['gt_turns'] >= 3) & (g['gt_turns'] <= 6)])
        mae_gt6 = _mae_or_nan(g[g['gt_turns'] > 6])
        _emit(f'{vid_id:<16}{st["n"]:>5}'
              f'{st["dir_pct"]:>6.1f}%{st["exact_pct"]:>7.1f}%{st["w05_pct"]:>7.1f}%'
              f'{st["w1_pct"]:>6.1f}%{st["w2_pct"]:>6.1f}%'
              f'{st["mae"]:>8.2f}{fmt(mae_lt3)}{fmt(mae_3to6)}{fmt(mae_gt6)}'
              f'{st["rmse"]:>8.2f}')

    _emit('\n=== OVERALL (all 8 videos combined) ===')
    overall = _bucket_stats(scored)
    _emit(f'events scored:  {overall["n"]}')
    _emit(f'direction:      {overall["dir_correct"]}/{overall["n"]} = {overall["dir_pct"]:.1f}%')
    _emit(f'exact match:    {overall["exact_pct"]:.1f}%')
    _emit(f'within 0.5:     {overall["w05_pct"]:.1f}%')
    _emit(f'within 1:       {overall["w1_pct"]:.1f}%')
    _emit(f'within 2:       {overall["w2_pct"]:.1f}%')
    _emit(f'MAE:            {overall["mae"]:.3f} turns')
    _emit(f'RMSE:           {overall["rmse"]:.3f} turns')

    _emit('\n=== BY GT TURN COUNT (< 3, 3-6, > 6 turns) ===')
    for label, sub in [('< 3 turns', scored[scored['gt_turns'] < 3]),
                       ('3-6 turns', scored[(scored['gt_turns'] >= 3) & (scored['gt_turns'] <= 6)]),
                       ('> 6 turns', scored[scored['gt_turns'] > 6])]:
        bs = _bucket_stats(sub)
        _emit(f'[{label:<9s}]  n={bs["n"]:>3d} ({100 * bs["n"] / overall["n"]:4.1f}%)  '
              f'dir={bs["dir_correct"]}/{bs["n"]} ({bs["dir_pct"]:.1f}%)  '
              f'exact={bs["exact_pct"]:.1f}%  <=0.5={bs["w05_pct"]:.1f}%  '
              f'<=1={bs["w1_pct"]:.1f}%  <=2={bs["w2_pct"]:.1f}%  '
              f'MAE={bs["mae"]:.3f}  RMSE={bs["rmse"]:.3f}')

    err = scored['pred_num_turns'].astype(float) - scored['gt_turns']
    _emit('\nerror distribution (pred_num_turns - gt_turns):')
    for v in sorted(err.round(1).unique()):
        c = int((err.round(1) == v).sum())
        p = 100 * c / len(err)
        if c > 0:
            _emit(f'  err={v:+5.1f}: {c:>4d} ({p:5.1f}%)')

    summary_path = pred_csv.parent / 'summary.txt'
    summary_path.write_text('\n'.join(summary_lines) + '\n')
    print(f'\nwrote {summary_path}')


if __name__ == '__main__':
    main()
