"""Drop predicted spans shorter than the annotation protocol's minimum bout length (decode-only, no training).

    python -m models.rl_deep.min_length SOURCE --output-name NAME [--seconds 3]

Reads outputs/predictions/SOURCE/<video>.csv for the selected videos (CIRCLING_VIDEOS) and writes the spans that
last at least ``--seconds`` to outputs/predictions/NAME/<video>.csv, with the same columns. The annotation
protocol (ground_truth_annotations/README.md, rule 6) counts a bout only if it lasts at least 3 s, so a shorter
predicted span can never match an annotated bout.

Live use: a span is then reported only once it has lasted ``--seconds``, so this adds up to ``--seconds`` of
latency on top of the model's own look-ahead.
"""
import argparse

import polars as pl

from models.common.config import OUTPUTS, video_frames
from models.logistic_regression.predict import FPS


def keep_long(table, seconds):
    """Rows of a prediction table whose inclusive frame span lasts at least ``seconds``."""
    return table.filter((pl.col('EndFrame') - pl.col('StartFrame') + 1) / FPS >= seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', help='the model whose predictions are filtered')
    parser.add_argument('--output-name', required=True)
    parser.add_argument('--seconds', type=float, default=3.0)
    args = parser.parse_args()
    source, target = OUTPUTS / 'predictions' / args.source, OUTPUTS / 'predictions' / args.output_name
    target.mkdir(parents=True, exist_ok=True)
    for video in video_frames():
        table = pl.read_csv(source / f'{video}.csv', schema_overrides={'VideoID': pl.String})
        kept = keep_long(table, args.seconds)
        kept.write_csv(target / f'{video}.csv')
        print(f'{video}: kept {kept.height} of {table.height} spans (>= {args.seconds:g} s) -> {target / video}.csv',
              flush=True)


if __name__ == '__main__':
    main()
