"""Sort each annotated bout of the 7 fold test videos by its best overlap with any predicted span.

    python experiments/run_length/missed_bouts.py --out DIR --run 'LABEL=FOLDS_ROOT:MODEL' [--run ...]

For each annotated bout, best IoU = the largest intersection-over-union with one predicted span of the fold's final
predictions. Classes: 'missed' (no predicted frame overlaps the bout), 'partial' (overlap, best IoU < 0.5),
'matched' (best IoU >= 0.5, the F1@50 threshold; the matching here is not one-to-one, so the count can be a little
higher than the true positives of F1@50). Writes missed_bouts.csv to --out and prints the counts per run and per run
and video.
"""
import argparse
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.evaluate import read_ground_truth, read_predictions  # noqa: E402
from evaluation.generalizability import split_videos  # noqa: E402


def best_iou(bouts, spans):
    """Best IoU of each bout (start, end inclusive) with any span, by brute force (a few hundred spans per video)."""
    out = []
    for start, end in bouts.select('start', 'end').iter_rows():
        best = 0.0
        for s, e in spans.select('start', 'end').iter_rows():
            inter = min(end, e) - max(start, s) + 1
            if inter > 0:
                best = max(best, inter / ((end - start + 1) + (e - s + 1) - inter))
        out.append(best)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', action='append', required=True, help='LABEL=FOLDS_ROOT:MODEL')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    gt = read_ground_truth()
    _, cv = split_videos()
    rows = []
    for spec in args.run:
        label, rest = spec.split('=', 1)
        root, model = rest.rsplit(':', 1)
        for video in cv:
            folder = ROOT / root / video / 'predictions' / model
            if not (folder / f'{video}.csv').exists():
                continue
            spans = read_predictions(folder, labels=True, scores=True).filter(pl.col('video_id') == video)
            bouts = gt.filter(pl.col('video_id') == video)
            rows.append(bouts.with_columns(run=pl.lit(label), iou=pl.Series(best_iou(bouts, spans))))
    table = pl.concat(rows).with_columns(
        result=pl.when(pl.col('iou') == 0).then(pl.lit('missed'))
        .when(pl.col('iou') < 0.5).then(pl.lit('partial')).otherwise(pl.lit('matched')))
    args.out.mkdir(parents=True, exist_ok=True)
    table.write_csv(args.out / 'missed_bouts.csv')
    pl.Config.set_tbl_rows(80)
    pl.Config.set_tbl_cols(12)
    order = [spec.split('=', 1)[0] for spec in args.run]
    counts = (table.group_by('run', 'result').len().pivot(on='result', index='run', values='len')
              .with_columns(bouts=pl.sum_horizontal('missed', 'partial', 'matched'))
              .sort(pl.col('run').replace_strict(order, list(range(len(order))))))
    print(counts.select('run', 'bouts', 'missed', 'partial', 'matched'))
    print(table.filter(pl.col('result') == 'missed').group_by('run', 'video_id').len()
          .pivot(on='run', index='video_id', values='len').sort('video_id').select('video_id', *order))


if __name__ == '__main__':
    main()
