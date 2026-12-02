"""Bout-opening threshold sweep for a trained live Decision Transformer, without retraining.

The DT opens a bout when its circling logit advantage is above ``bout_open_margin`` (the live models use 0.7) and
keeps it open while the advantage is positive. The rollout feeds each label back as the next step's input, so a
different threshold changes the whole rollout: every threshold is a full new rollout of the saved fold model.

    # on PACE, one fold per array task (CPU is enough):
    python experiments/run_length/open_margin_sweep.py run --folds outputs/generalizability/dt_updates/combo/folds \
        --model rl_dt_turns_live_combo_u50k --fold-index $SLURM_ARRAY_TASK_ID
    # locally, after copying <folds>/<video>/open_margin_sweep/ back:
    python experiments/run_length/open_margin_sweep.py plot --folds outputs/generalizability/dt_updates/combo/folds \
        --model rl_dt_turns_live_combo_u50k --out outputs/rl_selection/augtune/run_length/open_margin_combo50k

`run` writes <fold>/open_margin_sweep/<model>/m<threshold>/<test video>.csv (same columns as the fold predictions).
`plot` scores every threshold on each fold's test video (F1@50, frame precision and recall, annotated bouts with no
predicted frame) and writes open_margin_scores.csv, open_margin_summary.csv and open_margin_sweep.png.
"""
import argparse
import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

MARGINS = (-0.5, -0.25, 0.0, 0.25, 0.5, 0.7, 1.0)
CURRENT = 0.7  # the threshold the live DT models were trained and evaluated with
REFERENCE = ('xgboost_turns_live', 0.805)


def margin_dir(fold, model, margin):
    return fold / 'open_margin_sweep' / model / f'm{margin:+.2f}'


def fold_folders(folds):
    return sorted(path.parent for path in Path(folds).glob('*/fold.json'))


def run(args):
    """Parent: pick the fold and start the child with the fold's environment (as run_fold's prediction step)."""
    fold = fold_folders(args.folds)[args.fold_index]
    video = json.loads((fold / 'fold.json').read_text())['test_video']
    data_dir = args.data_dir or ROOT / 'outputs/generalizability/data'
    env = {**os.environ, 'PYTHONPATH': str(ROOT), 'PYTHONUNBUFFERED': '1', 'CIRCLING_OUTPUTS': str(fold.resolve()),
           'CIRCLING_DATA_DIR': str(data_dir), 'CIRCLING_GROUND_TRUTH': str((fold / 'finalized_spans.csv').resolve()),
           'CIRCLING_LABELS': 'ground_truth', 'CIRCLING_HARD_NEGATIVES': '0', 'CIRCLING_VIDEOS': video}
    command = [sys.executable, __file__, 'child', '--model', args.model, '--margins', *map(str, args.margins)]
    print(f'{fold.name}: {" ".join(command[1:])}', flush=True)
    subprocess.run(command, env=env, check=True)


def child(args):
    """Child (environment already set): roll out the fold model once per threshold."""
    import time

    import joblib
    import polars as pl

    from models.common.config import OUTPUTS, mstcn_workdir, video_frames
    from models.common.segments import load_meta
    from models.logistic_regression.predict import FPS
    from models.rl_fqi.features import step_observations
    from models.rl_fqi.predict import load_agent

    saved = joblib.load(OUTPUTS / args.model / 'model.joblib')
    agent = load_agent(saved)
    print(f'trained bout_open_margin {agent.config.bout_open_margin}', flush=True)
    counts = video_frames()
    workdir = mstcn_workdir()
    meta = load_meta(workdir, sorted(counts))
    for video, count in counts.items():
        obs, columns = step_observations(workdir, video, saved['feature_set'], meta[video], count)
        if columns != agent.columns:
            raise ValueError(f'{video}: feature columns differ from the trained model')
        for margin in args.margins:
            started = time.time()
            agent.config = dataclasses.replace(agent.config, bout_open_margin=margin)
            spans, _ = agent.predict_spans(obs, count)
            out = margin_dir(OUTPUTS, args.model, margin)
            out.mkdir(parents=True, exist_ok=True)
            pl.DataFrame({'VideoID': [video] * len(spans), 'StartFrame': [s for s, _, _ in spans],
                          'EndFrame': [e for _, e, _ in spans],
                          'duration_seconds': [(e - s + 1) / FPS for s, e, _ in spans],
                          'score': [c for _, _, c in spans]},
                         schema={'VideoID': pl.String, 'StartFrame': pl.Int64, 'EndFrame': pl.Int64,
                                 'duration_seconds': pl.Float64, 'score': pl.Float64}).write_csv(out / f'{video}.csv')
            print(f'{video} margin {margin:+.2f}: {len(spans)} spans, {time.time() - started:.0f} s', flush=True)


def plot(args):
    import polars as pl
    from matplotlib.figure import Figure

    from evaluation.evaluate import evaluate, read_ground_truth, read_ground_truth_labels, read_predictions
    from evaluation.generalizability import split_videos
    from experiments.run_length.missed_bouts import best_iou
    from models.logistic_regression.train import VIDEO_FRAMES

    gt, labels = read_ground_truth(), read_ground_truth_labels()
    _, cv = split_videos()
    rows = []
    for fold in fold_folders(args.folds):
        status = json.loads((fold / 'fold.json').read_text())
        video = status['test_video']
        if video not in cv:
            continue
        # As fold_results: the fold's frame counts, else the known counts.
        counts = json.loads((fold / 'video_frames.json').read_text()) if (fold / 'video_frames.json').exists() else {}
        frames = counts.get(video) or VIDEO_FRAMES[video]
        bouts = gt.filter(pl.col('video_id') == video)
        # The fold's own predictions (trained threshold) as a check that the sweep reproduces them.
        sources = [(f'm{margin:+.2f}', margin, margin_dir(fold, args.model, margin)) for margin in args.margins]
        sources.append(('fold', CURRENT, fold / 'predictions' / args.model))
        for name, margin, folder in sources:
            if not (folder / f'{video}.csv').exists():
                continue
            predicted = read_predictions(folder, labels=True, scores=True).filter(pl.col('video_id') == video)
            results, _ = evaluate(bouts, predicted, num_frames={video: frames},
                                  gt_labels=labels.filter(pl.col('video_id') == video), videos=[video])
            missed = sum(iou == 0 for iou in best_iou(bouts, predicted))
            rows.append({'source': name, 'margin': margin, 'test_video': video, 'missed_bouts': missed,
                         'bouts': bouts.height,
                         **results.filter(pl.col('video_id') == video).drop('video_id').row(0, named=True)})
    scores = pl.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    scores.write_csv(args.out / 'open_margin_scores.csv')
    sweep = scores.filter(pl.col('source') != 'fold')
    folds = sweep['test_video'].n_unique()
    summary = (sweep.group_by('margin')
               .agg(pl.len().alias('folds'), pl.col('f1@50').mean().alias('f1@50'),
                    (pl.col('f1@50').std() / pl.len().sqrt()).alias('f1@50_se'),
                    pl.col('frame_precision').mean().alias('precision'), pl.col('frame_recall').mean().alias('recall'),
                    pl.col('frame_f1').mean(), pl.col('missed_bouts').sum(), pl.col('bouts').sum(),
                    pl.col('pred_segments').sum().alias('pred_spans'))
               .sort('margin'))
    summary.write_csv(args.out / 'open_margin_summary.csv')
    pl.Config.set_tbl_cols(14)
    pl.Config.set_tbl_width_chars(170)
    print(summary.with_columns(pl.selectors.float().round(3)))
    check = scores.filter(pl.col('margin') == CURRENT).pivot(on='source', index='test_video', values='f1@50')
    print(f'reproduction check at the trained threshold {CURRENT} (sweep vs fold predictions):')
    print(check)

    ink, muted, grid = '#1f2937', '#6b7280', '#e5e7eb'
    blue, orange, aqua = '#257de0', '#f47230', '#00b894'
    figure = Figure(figsize=(12, 4.6), layout='constrained')
    f1_axis, pr_axis, miss_axis = figure.subplots(1, 3, sharex=True)
    for _, fold in sweep.group_by('test_video'):
        fold = fold.sort('margin')
        f1_axis.plot(fold['margin'], fold['f1@50'], color=blue, linewidth=0.8, alpha=0.25)
    f1_axis.errorbar(summary['margin'], summary['f1@50'], yerr=summary['f1@50_se'], color=blue, linewidth=2,
                     marker='o', markersize=5, capsize=3, label=f'mean of {folds} folds ± SE')
    f1_axis.axhline(REFERENCE[1], color=muted, linestyle=':', linewidth=1.2, label=f'{REFERENCE[0]} ({REFERENCE[1]})')
    f1_axis.set(ylabel='F1@50 on the fold test video', title='F1@50 (thin lines: single folds)')
    pr_axis.plot(summary['margin'], summary['precision'], color=orange, linewidth=2, marker='o', markersize=5,
                 label='frame precision')
    pr_axis.plot(summary['margin'], summary['recall'], color=aqua, linewidth=2, marker='o', markersize=5,
                 label='frame recall')
    pr_axis.set(ylabel='mean of the folds', title='Frame precision and recall')
    miss_axis.plot(summary['margin'], summary['missed_bouts'], color=blue, linewidth=2, marker='o', markersize=5,
                   label='annotated bouts with no predicted frame')
    miss_axis.set(ylabel=f'bouts (of {summary["bouts"][0]})', title='Missed bouts (sum over folds)')
    for axis in (f1_axis, pr_axis, miss_axis):
        axis.axvline(CURRENT, color=muted, linestyle='--', linewidth=1)
        axis.annotate('trained\nthreshold', (CURRENT, 0.5), xycoords=('data', 'axes fraction'), xytext=(4, 0),
                      textcoords='offset points', fontsize=8, color=muted, va='center')
        axis.set_xlabel('bout-opening threshold (logit advantage)', color=ink)
        axis.title.set_fontsize(10)
        axis.grid(color=grid, linewidth=0.8)
        axis.spines[['top', 'right']].set_visible(False)
        axis.legend(frameon=False, fontsize=8, loc='lower left' if axis is not miss_axis else 'lower right')
    figure.suptitle(f'{args.model}: bout-opening threshold sweep on the saved fold models (no retraining)',
                    fontsize=11, color=ink)
    figure.savefig(args.out / 'open_margin_sweep.png', dpi=140)
    print(args.out / 'open_margin_sweep.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('run', 'child', 'plot'):
        p = sub.add_parser(name)
        p.add_argument('--model', required=True)
        p.add_argument('--margins', type=float, nargs='+', default=list(MARGINS))
        if name != 'child':
            p.add_argument('--folds', type=Path, required=True)
        if name == 'run':
            p.add_argument('--fold-index', type=int, required=True)
            p.add_argument('--data-dir', type=Path, default=None)
        if name == 'plot':
            p.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    {'run': run, 'child': child, 'plot': plot}[args.command](args)


if __name__ == '__main__':
    main()
