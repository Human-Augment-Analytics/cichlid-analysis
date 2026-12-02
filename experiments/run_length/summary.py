"""Final 7-fold F1@50 against run length, from the curve_points.csv / per-fold scores that analyze.py wrote.

    python experiments/run_length/summary.py outputs/rl_selection/augtune/run_length/dt_updates

Run labels must look like '<augmentation> <N>k' (for example 'swap 20k'); other runs are ignored. Writes
f1_vs_run_length.png (mean of the folds, error bars = standard error over folds, thin lines = single folds) and
paired_differences.csv (per-fold combo minus swap at each run length) next to the input files, and prints both tables.
"""
import re
import sys
from pathlib import Path

import polars as pl
from matplotlib.figure import Figure

COLORS = {'swap': '#257de0', 'combo': '#f47230'}
REFERENCES = {'xgboost_turns_live': 0.805}
LABEL = re.compile(r'^(?P<aug>\w+) (?P<k>\d+)k$')


def main():
    out = Path(sys.argv[1])
    per_fold = pl.read_csv(out / 'fold_scores.csv')
    runs = (per_fold.with_columns(pl.col('run').str.extract_groups(LABEL.pattern).alias('g')).unnest('g')
            .filter(pl.col('aug').is_not_null()).with_columns(updates=pl.col('k').cast(pl.Int64) * 1000))
    summary = (runs.group_by('aug', 'updates')
               .agg(pl.len().alias('folds'), pl.col('f1@50').mean().alias('mean'),
                    (pl.col('f1@50').std() / pl.len().sqrt()).alias('se'))
               .sort('aug', 'updates'))
    print(summary)

    figure = Figure(figsize=(8, 4.8), layout='constrained')
    axis = figure.subplots()
    for aug, color in COLORS.items():
        part = runs.filter(pl.col('aug') == aug)
        for _, fold in part.group_by('test_video'):
            fold = fold.sort('updates')
            axis.plot(fold['updates'] / 1000, fold['f1@50'], color=color, linewidth=0.8, alpha=0.25)
        rows = summary.filter(pl.col('aug') == aug)
        folds = rows['folds'].min()
        axis.errorbar(rows['updates'] / 1000, rows['mean'], yerr=rows['se'], color=color, linewidth=2.5, marker='o',
                      markersize=6, capsize=4, label=f'{aug} ({folds} folds)')
        for updates, y in zip(rows['updates'], rows['mean']):
            # Label above the point when this line is the higher one at this run length, else below.
            top = summary.filter(pl.col('updates') == updates)['mean'].max()
            axis.annotate(f'{y:.3f}', (updates / 1000, y), textcoords='offset points',
                          xytext=(7, 6 if y >= top else -12), ha='left', fontsize=8, color=color)
    for name, value in REFERENCES.items():
        axis.axhline(value, color='#374151', linestyle=':', linewidth=1.2, label=f'{name} (7-fold mean {value})')
    axis.set(xlabel='training updates (thousands; each run has its own cosine schedule)',
             ylabel='F1@50 on the fold test video', xticks=[10, 20, 30, 50], ylim=(0.55, 0.92),
             title='Live DT: final F1@50 against run length (mean ± standard error; thin lines: single folds)')
    axis.title.set_fontsize(10)
    axis.grid(color='#e5e7eb', linewidth=0.8)
    axis.spines[['top', 'right']].set_visible(False)
    axis.legend(frameon=False, fontsize=8, loc='lower right')
    figure.savefig(out / 'f1_vs_run_length.png', dpi=140)

    wide = runs.pivot(on='aug', index=['test_video', 'updates'], values='f1@50')
    if {'swap', 'combo'} <= set(wide.columns):
        paired = (wide.drop_nulls().with_columns(diff=pl.col('combo') - pl.col('swap'))
                  .group_by('updates').agg(pl.len().alias('folds'), pl.col('diff').mean().round(3).alias('mean_diff'),
                                           (pl.col('diff') > 0).sum().alias('combo_better'))
                  .sort('updates'))
        paired.write_csv(out / 'paired_differences.csv')
        print('combo minus swap, paired by fold:')
        print(paired)
    print(out / 'f1_vs_run_length.png')


if __name__ == '__main__':
    main()
