"""Why does the live Decision Transformer miss whole bouts? Its own labels (feedback) or the bout itself?

The DT reads its own previous labels as input. Once it misses a bout, its history shows a long background run, which
may keep it off for the next bout too. This script scores every annotated bout of a fold's test video twice with the
saved fold model (no retraining):

  free             the normal rollout: the history is the model's own labels (as in the fold predictions);
  correct history  the history is the annotation (steps labelled circling where at least half the frames are
                   annotated) up to the bout, and background inside the bout. Only the history before the bout
                   differs from the free rollout of a missed bout, so a missed bout that would open here is missed
                   because of the earlier labels.

For each bout: the largest circling logit advantage over the bout's steps in each case (a bout opens when it is
above the opening threshold, 0.7 for the live models). Bout steps: frame s to e covers steps s // 15 to e // 15.

    # on PACE, one fold per array task (CPU):
    python experiments/run_length/feedback_diagnostic.py run --folds outputs/generalizability/dt_updates/combo/folds \
        --model rl_dt_turns_live_combo_u50k --fold-index $SLURM_ARRAY_TASK_ID
    # locally, after copying <fold>/feedback_diagnostic/ back:
    python experiments/run_length/feedback_diagnostic.py plot --folds outputs/generalizability/dt_updates/combo/folds \
        --model rl_dt_turns_live_combo_u50k --out outputs/rl_selection/augtune/run_length/feedback_diagnostic

`run` writes <fold>/feedback_diagnostic/<model>/<test video>.parquet (one row per bout step). `plot` writes
bout_scores.csv, summary.csv and feedback_diagnostic.png.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def fold_folders(folds):
    return sorted(path.parent for path in Path(folds).glob('*/fold.json'))


def run(args):
    """Parent: start the child with the fold's environment (as run_fold's prediction step)."""
    fold = fold_folders(args.folds)[args.fold_index]
    video = json.loads((fold / 'fold.json').read_text())['test_video']
    env = {**os.environ, 'PYTHONPATH': str(ROOT), 'PYTHONUNBUFFERED': '1', 'CIRCLING_OUTPUTS': str(fold.resolve()),
           'CIRCLING_DATA_DIR': str(ROOT / 'outputs/generalizability/data'),
           'CIRCLING_GROUND_TRUTH': str((fold / 'finalized_spans.csv').resolve()),
           'CIRCLING_LABELS': 'ground_truth', 'CIRCLING_HARD_NEGATIVES': '0', 'CIRCLING_VIDEOS': video}
    subprocess.run([sys.executable, __file__, 'child', '--model', args.model], env=env, check=True)


def forced_advantage(agent, tables, sequence, steps):
    """Circling logit advantage at ``steps`` when the previous labels are ``sequence`` (no feedback); the same
    windows, mirror averaging and return token as DecisionTransformer.rollout."""
    import torch

    from models.rl_deep.base import device

    cfg, dev, net = agent.config, device(), agent.nets['dt']
    context = min(cfg.context_steps, len(sequence))
    previous = torch.from_numpy(np.r_[0, sequence[:-1]].astype(np.int64)).to(dev)
    j = np.asarray(steps, dtype=np.int64)
    first = np.maximum(0, j - context + 1)
    rows = torch.from_numpy(first).to(dev)[:, None] + torch.arange(context, device=dev)
    window_rows = rows[..., None] + torch.arange(cfg.window_steps, device=dev)
    returns = torch.full((len(j), context), cfg.target_return / cfg.return_scale, device=dev)
    batch_rows, last = torch.arange(len(j), device=dev), torch.from_numpy(j - first).to(dev)
    with torch.no_grad():
        logits = [net(table[window_rows].reshape(len(j), context, -1), previous[rows], returns)[batch_rows, last]
                  for table in tables]
        logits = sum(logits) / len(logits)
    return (logits[:, 1] - logits[:, 0]).cpu().numpy()


def child(args):
    import joblib
    import polars as pl
    import torch

    from evaluation.evaluate import read_ground_truth
    from models.common.config import OUTPUTS, mstcn_workdir, video_frames
    from models.common.segments import load_meta
    from models.rl_deep.base import device
    from models.rl_deep.dt import mirror_map
    from models.rl_fqi.features import step_observations
    from models.rl_fqi.mdp import STEP, merged_spans, step_labels
    from models.rl_fqi.predict import load_agent

    saved = joblib.load(OUTPUTS / args.model / 'model.joblib')
    agent = load_agent(saved)
    cfg = agent.config
    (video, count), = video_frames().items()
    meta = load_meta(mstcn_workdir(), [video])
    obs, _ = step_observations(mstcn_workdir(), video, saved['feature_set'], meta[video], count)
    obs = np.asarray(obs, dtype=np.float32)
    views = [obs]
    if cfg.mirror_inference:
        source, sign = mirror_map(agent.columns)
        views.append(obs[:, source] * sign)
    tables = [torch.from_numpy(np.pad(agent.inputs(v), ((0, cfg.window_steps - 1), (0, 0)))).to(device())
              for v in views]

    actions, advantage = agent.rollout(obs)
    spans = merged_spans(read_ground_truth().filter(pl.col('video_id') == video).select('start', 'end').rows())
    expert = (step_labels(spans, count) >= 0.5).astype(np.int8)
    rows = []
    for bout, (s, e) in enumerate(spans):
        steps = np.arange(s // STEP, e // STEP + 1)
        correct = expert.copy()
        correct[steps] = 0
        rows.append(pl.DataFrame({
            'bout': bout, 'start': int(s), 'end': int(e), 'step': steps, 'action_free': actions[steps],
            'advantage_free': advantage[steps],
            'advantage_correct': forced_advantage(agent, tables, correct, steps),
            # Check: the free rollout's own labels as forced history must give the rollout's advantages.
            'advantage_free_check': forced_advantage(agent, tables, actions, steps)}))
    table = pl.concat(rows)
    error = float((table['advantage_free'] - table['advantage_free_check']).abs().max())
    out = OUTPUTS / 'feedback_diagnostic' / args.model
    out.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out / f'{video}.parquet')
    print(f'{video}: {len(spans)} bouts, {table.height} bout steps, opening threshold {cfg.bout_open_margin}, '
          f'free-rollout check max |difference| {error:.2e}', flush=True)


def plot(args):
    import polars as pl
    from matplotlib.figure import Figure

    tables = [pl.read_parquet(path).with_columns(test_video=pl.lit(path.stem))
              for fold in fold_folders(args.folds)
              for path in (fold / 'feedback_diagnostic' / args.model).glob('*.parquet')]
    steps = pl.concat(tables)
    print('free-rollout reproduction, max |difference|:',
          float((steps['advantage_free'] - steps['advantage_free_check']).abs().max()))
    margin = args.margin
    bouts = (steps.group_by('test_video', 'bout', 'start', 'end')
             .agg(pl.col('action_free').max().alias('found_free'), pl.col('advantage_free').max().alias('max_free'),
                  pl.col('advantage_correct').max().alias('max_correct'), pl.len().alias('steps'))
             .with_columns(missed_free=pl.col('found_free') == 0,
                           opens_correct=pl.col('max_correct') > margin)
             .sort('test_video', 'start'))
    args.out.mkdir(parents=True, exist_ok=True)
    bouts.write_csv(args.out / 'bout_scores.csv')
    summary = (bouts.filter(pl.col('missed_free')).group_by('test_video')
               .agg(pl.len().alias('missed_free'), pl.col('opens_correct').sum().alias('open_with_correct_history'),
                    (pl.col('max_free') > 0).sum().alias('free_advantage_above_0'),
                    pl.col('max_free').median().round(2).alias('median_max_free'),
                    pl.col('max_correct').median().round(2).alias('median_max_correct'))
               .sort('test_video'))
    total = summary.select(pl.lit('all').alias('test_video'),
                           *[pl.col(c).sum() for c in ('missed_free', 'open_with_correct_history',
                                                       'free_advantage_above_0')],
                           pl.lit(bouts.filter('missed_free')['max_free'].median()).round(2).alias('median_max_free'),
                           pl.lit(bouts.filter('missed_free')['max_correct'].median()).round(2)
                           .alias('median_max_correct'))
    summary = pl.concat([summary, total], how='vertical_relaxed')
    summary.write_csv(args.out / 'summary.csv')
    pl.Config.set_tbl_rows(20)
    pl.Config.set_tbl_cols(10)
    print(summary)
    found = bouts.filter(~pl.col('missed_free'))
    print(f'bouts the free rollout found: {found.height}; with correct history {found["opens_correct"].sum()} open')

    ink, muted, grid = '#1f2937', '#6b7280', '#e5e7eb'
    figure = Figure(figsize=(12, 5), layout='constrained')
    scatter, bars = figure.subplots(1, 2, width_ratios=(1.1, 1))
    for missed, color, label in ((False, '#84b9f3', 'found by the free rollout'),
                                 (True, '#f47230', 'missed by the free rollout')):
        part = bouts.filter(pl.col('missed_free') == missed)
        scatter.scatter(part['max_free'], part['max_correct'], s=14, color=color, alpha=0.8, linewidths=0,
                        label=f'{label} ({part.height})')
    low = float(min(bouts['max_free'].min(), bouts['max_correct'].min()))
    high = float(max(bouts['max_free'].max(), bouts['max_correct'].max()))
    scatter.plot([low, high], [low, high], color=muted, linewidth=0.8)
    for line in (scatter.axhline, scatter.axvline):
        line(margin, color=muted, linestyle='--', linewidth=1)
    scatter.set(xlabel='largest advantage in the bout, free rollout (own labels as history)',
                ylabel='largest advantage in the bout, correct history',
                title=f'Each annotated bout (dashed: opening threshold {margin})')
    scatter.legend(frameon=False, fontsize=8, loc='upper left')
    rows = summary.filter(pl.col('test_video') != 'all')
    x = np.arange(rows.height)
    bars.bar(x, rows['open_with_correct_history'], color='#257de0', label='open with correct history')
    bars.bar(x, rows['missed_free'] - rows['open_with_correct_history'], bottom=rows['open_with_correct_history'],
             color='#d1d5db', label='still missed with correct history')
    bars.set_xticks(x, rows['test_video'].to_list(), rotation=30, ha='right', fontsize=8)
    bars.set(ylabel='bouts missed by the free rollout', title='Missed bouts: would correct history open them?')
    bars.legend(frameon=False, fontsize=8, loc='upper right')
    for axis in (scatter, bars):
        axis.title.set_fontsize(10)
        axis.grid(color=grid, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[['top', 'right']].set_visible(False)
    figure.suptitle(f'{args.model}: does the model\'s own label history cause the missed bouts?', fontsize=11,
                    color=ink)
    figure.savefig(args.out / 'feedback_diagnostic.png', dpi=140)
    print(args.out / 'feedback_diagnostic.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('run', 'child', 'plot'):
        p = sub.add_parser(name)
        p.add_argument('--model', required=True)
        if name != 'child':
            p.add_argument('--folds', type=Path, required=True)
        if name == 'run':
            p.add_argument('--fold-index', type=int, required=True)
        if name == 'plot':
            p.add_argument('--out', type=Path, required=True)
            p.add_argument('--margin', type=float, default=0.7, help='the opening threshold of the model')
    args = parser.parse_args()
    {'run': run, 'child': child, 'plot': plot}[args.command](args)


if __name__ == '__main__':
    main()
