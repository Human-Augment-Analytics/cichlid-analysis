"""F1@50 against training updates for live Decision Transformer runs that logged held-out F1 during training.

    python experiments/run_length/analyze.py --out outputs/rl_selection/augtune/run_length \
        --run 'swap 30k (Modal)=outputs/generalizability/modal/dt-swap-30k-f1/folds:rl_dt_turns_live_swap_30k' \
        --holdout 'swap 30k (Modal)=outputs/generalizability/modal/dt-swap-30k-f1/holdout:rl_dt_turns_live_swap_30k'

Each --run is LABEL=FOLDS_ROOT:MODEL. The folds root holds <lane>/<test video>/ (Modal) or <test video>/ (PACE)
fold folders; every fold folder has <MODEL>/training_curve.csv with `heldout_f1@50` every --eval-every updates
(the fold's test video, logged only) and the fold's final predictions. Writes f1_vs_updates.png, final_scores.csv,
fold_scores.csv and curve_points.csv to --out and prints the tables.

Reference lines: the 7-fold F1@50 of rl_dt_turns_live_swap (10k updates) and xgboost_turns_live.
"""
import argparse
import sys
from pathlib import Path

import polars as pl
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.generalizability import fold_results, split_videos  # noqa: E402

REFERENCES = {'swap, 10k updates': 0.725, 'xgboost_turns_live': 0.805}
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6b7280', '#7954c7']


def parse(spec):
    label, rest = spec.split('=', 1)
    folds, model = rest.rsplit(':', 1)
    return label, Path(folds), model


def curves(folds_root, model):
    """{test video: curve rows with held-out F1}, from every fold folder below ``folds_root``."""
    out = {}
    for path in sorted(folds_root.rglob(f'{model}/training_curve.csv')):
        curve = pl.read_csv(path).filter(pl.col('heldout_f1@50').is_not_null())
        out[path.parents[1].name] = curve.select('update', 'heldout_f1@50', 'heldout_frame_f1')
    return out


def loss_figure(runs, cv, out):
    """loss_vs_updates.png: training loss (top, log scale) and held-out F1@50 (bottom) against update.

    Training loss is the running mean of the batch loss over each 250 updates (dropout on). Thin lines: single folds
    (only when one run is plotted); thick lines: the mean over the folds.
    """
    figure = Figure(figsize=(11, 7.5), layout='constrained')
    loss_axis, f1_axis = figure.subplots(2, 1, sharex=True, height_ratios=(3, 2))
    for index, (label, root, model) in enumerate(runs):
        color = COLORS[index % len(COLORS)]
        rows = []
        for path in sorted((ROOT / root).rglob(f'{model}/training_curve.csv')):
            video = path.parents[1].name
            if video not in cv:
                continue
            curve = pl.read_csv(path).filter(pl.col('update') > 0).with_columns(test_video=pl.lit(video))
            rows.append(curve)
            if len(runs) == 1:
                loss_axis.plot(curve['update'], curve['loss'], color=color, linewidth=1, alpha=0.25)
        if not rows:
            continue
        table = pl.concat(rows, how='diagonal_relaxed')
        mean = table.group_by('update').agg(pl.col('loss', 'heldout_f1@50').mean(), pl.len().alias('n')).sort('update')
        mean = mean.filter(pl.col('n') == len(rows))  # updates every fold of this run logged
        loss_axis.plot(mean['update'], mean['loss'], color=color, linewidth=2.5, label=f'{label}: mean of {len(rows)} folds')
        scores = mean.filter(pl.col('heldout_f1@50').is_not_null())
        f1_axis.plot(scores['update'], scores['heldout_f1@50'], color=color, linewidth=2.5, marker='o', markersize=5,
                     label=label)
    loss_axis.set(yscale='log', ylabel='training loss (weighted cross-entropy, log scale)',
                  title='Training loss and held-out F1@50 against update (thin lines: single folds)')
    loss_axis.title.set_fontsize(10)
    for (name, value), style in zip(REFERENCES.items(), ('--', ':')):
        f1_axis.axhline(value, color='#374151', linestyle=style, linewidth=1.2, label=f'{name} ({value})')
    f1_axis.set(xlabel='training update', ylabel='held-out F1@50\n(mean of the folds)', ylim=(0.4, 0.9))
    for axis in (loss_axis, f1_axis):
        axis.grid(color='#e5e7eb', linewidth=0.8)
        axis.spines[['top', 'right']].set_visible(False)
        axis.legend(frameon=False, fontsize=8, loc='upper right' if axis is loss_axis else 'lower right')
    figure.savefig(out / 'loss_vs_updates.png', dpi=140)


def final_scores(folds_root, model, final=False):
    # fold_results reads <folder>/<test video>/fold.json, so pass each fold folder's parent once.
    parents = sorted({path.parent.parent for path in folds_root.rglob('fold.json')})
    rows = [fold_results(parent, final=final) for parent in parents]
    rows = [r for r in rows if not r.is_empty()]
    if not rows:
        return pl.DataFrame()
    return pl.concat(rows, how='diagonal_relaxed').filter(pl.col('model') == model)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', action='append', required=True, help='LABEL=FOLDS_ROOT:MODEL (7-fold runs)')
    parser.add_argument('--holdout', action='append', default=[], help='LABEL=HOLDOUT_ROOT:MODEL (final holdout)')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    holdout, cv = split_videos()
    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_cols(14)
    pl.Config.set_tbl_width_chars(170)

    points, finals = [], []
    figure = Figure(figsize=(11, 5.2), layout='constrained')
    axis = figure.subplots()
    for index, spec in enumerate(args.run):
        label, root, model = parse(spec)
        color = COLORS[index % len(COLORS)]
        by_video = {v: c for v, c in curves(ROOT / root, model).items() if v in cv}
        for video, curve in by_video.items():
            axis.plot(curve['update'], curve['heldout_f1@50'], color=color, linewidth=1, alpha=0.25)
            points.append(curve.with_columns(run=pl.lit(label), test_video=pl.lit(video)))
        if by_video:
            mean = (pl.concat([c.with_columns(test_video=pl.lit(v)) for v, c in by_video.items()])
                    .group_by('update').agg(pl.col('heldout_f1@50').mean(), pl.len().alias('folds')).sort('update'))
            complete = mean.filter(pl.col('folds') == len(by_video))  # updates every fold of this run logged
            axis.plot(complete['update'], complete['heldout_f1@50'], color=color, linewidth=2.5, marker='o',
                      markersize=5, label=f'{label}: mean of {len(by_video)} folds')
        scores = final_scores(ROOT / root, model).filter(pl.col('test_video').is_in(cv))
        if not scores.is_empty():
            finals.append(scores.with_columns(run=pl.lit(label), split=pl.lit('7 folds')))
    for spec in args.holdout:
        label, root, model = parse(spec)
        scores = final_scores(ROOT / root, model, final=True).filter(pl.col('test_video') == holdout)
        if not scores.is_empty():
            finals.append(scores.with_columns(run=pl.lit(label), split=pl.lit(f'holdout {holdout}')))
        for video, curve in curves(ROOT / root, model).items():
            if video == holdout:
                points.append(curve.with_columns(run=pl.lit(f'{label} (holdout)'), test_video=pl.lit(video)))
    for (name, value), style in zip(REFERENCES.items(), ('--', ':')):
        axis.axhline(value, color='#374151', linestyle=style, linewidth=1.2, label=f'{name} (7-fold mean {value})')
    axis.set(xlabel='training update', ylabel='F1@50 on the fold test video', ylim=(0.3, 1.0),
             title='Held-out F1@50 during training (thin lines: single folds)')
    axis.title.set_fontsize(10)
    axis.grid(color='#e5e7eb', linewidth=0.8)
    axis.spines[['top', 'right']].set_visible(False)
    axis.legend(frameon=False, fontsize=8, loc='lower right')
    args.out.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out / 'f1_vs_updates.png', dpi=140)
    loss_figure([parse(spec) for spec in args.run], cv, args.out)

    if points:
        table = pl.concat(points, how='diagonal_relaxed')
        table.write_csv(args.out / 'curve_points.csv')
        print(table.filter(~pl.col('run').str.ends_with('(holdout)'))
              .pivot(on='update', index=['run', 'test_video'], values='heldout_f1@50').sort('run', 'test_video'))
        means = (table.sort('update').group_by('run', 'update', maintain_order=True)
                 .agg(pl.col('heldout_f1@50').mean().round(3))
                 .pivot(on='update', index='run', values='heldout_f1@50').sort('run'))
        print(means)
        means.write_csv(args.out / 'curve_means.csv')
    if finals:
        final = pl.concat(finals, how='diagonal_relaxed')
        final.select('run', 'split', 'test_video', 'f1@50', 'frame_f1', 'frame_precision', 'frame_recall',
                     'pred_segments', 'gt_segments').sort('run', 'test_video').write_csv(args.out / 'fold_scores.csv')
        summary = (final.group_by('run', 'split')
                   .agg(pl.len().alias('folds'), pl.col('f1@50').mean().round(3),
                        pl.col('f1@50').std().round(3).alias('sd'), pl.col('frame_f1').mean().round(3),
                        pl.col('frame_precision').mean().round(3).alias('precision'),
                        pl.col('frame_recall').mean().round(3).alias('recall'),
                        pl.col('pred_segments').sum().alias('pred_spans'), pl.col('gt_segments').sum().alias('gt_spans'))
                   .sort('split', 'run'))
        summary.write_csv(args.out / 'final_scores.csv')
        print(summary)
        print(final.pivot(on='run', index='test_video', values='f1@50').sort('test_video'))
    print(args.out / 'f1_vs_updates.png')


if __name__ == '__main__':
    main()
