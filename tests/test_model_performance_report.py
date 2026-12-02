import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import polars as pl

from evaluation.evaluate import evaluate
from evaluation import evaluate_models as helpers


class ModelPerformanceReportTests(unittest.TestCase):
    def test_windows_use_evaluated_frame_counts_for_additional_videos(self):
        truth = pl.DataFrame({'video_id': ['extra_video'], 'start': [0], 'end': [99]})
        results = evaluate(truth, truth, num_frames={'extra_video': 3600})
        with patch.object(helpers, 'video_frames', side_effect=AssertionError('default videos used')):
            windows = helpers.window_report(truth, {'model': results}, {'model': truth})
        self.assertEqual(windows['windows'].to_list(), [3, 3])
        self.assertEqual(windows['f1'].to_list(), [1.0, 1.0])

    def test_heldout_reads_test_and_windowed_xgboost_formats(self):
        metrics = dict(frames=100, positive_frames=20, prevalence=.2,
                       average_precision=.9, roc_auc=.95, precision=.8, recall=.7, f1=.75)
        with TemporaryDirectory() as directory:
            paths = {}
            for name, key in [('mstcn', 'test'), ('xgboost', 'holdout')]:
                paths[name] = Path(directory) / f'{name}.json'
                paths[name].write_text(json.dumps({key: metrics}))
            with patch.object(helpers, 'metrics_path', side_effect=paths.get):
                table = helpers.heldout_metrics(list(paths))
        self.assertEqual(table['model'].to_list(), ['mstcn', 'xgboost'])
        self.assertEqual(table['test_items'].to_list(), [100, 100])

    def test_notebook_reads_final_holdout_predictions(self):
        import model_performance_report as report

        videos = ['holdout_video', 'train_a', 'train_b']
        truth = pl.DataFrame({'video_id': videos, 'start': [10] * 3, 'end': [3599] * 3,
                              'direction': ['CW'] * 3, 'cycles': [2.0] * 3})
        row = 'holdout_video,10,3599,CW,2,0.9\n'
        header = 'VideoID,StartFrame,EndFrame,Direction,Cycles,Score\n'
        with (patch('evaluation.evaluate.read_ground_truth', new=lambda: truth.select('video_id', 'start', 'end')),
              patch('evaluation.evaluate.read_ground_truth_labels', new=lambda *args, **kwargs: truth)):
            from evaluation.generalizability import split_videos
            holdout, cv_videos = split_videos()
        with TemporaryDirectory() as directory:
            root = Path(directory)

            def run(folder, test_video, train_videos, models):
                folder.mkdir(parents=True)
                (folder / 'fold.json').write_text(json.dumps({
                    'test_video': test_video, 'train_videos': train_videos,
                    'models': {name: {'annotated_negatives': negatives,
                                      'predictions': f'predictions/{name}/{test_video}.csv'}
                               for name, negatives in models}}))
                for name, _ in models:
                    (folder / 'predictions' / name).mkdir(parents=True)
                    (folder / 'predictions' / name / f'{test_video}.csv').write_text(
                        header + row.replace('holdout_video', test_video))

            modal = root / 'modal'
            run(modal / 'boosted-fqi-turns' / 'holdout' / 'fqi' / holdout, holdout, cv_videos,
                [('rl_fqi_turns', True)])
            run(modal / 'baseline-holdout' / 'holdout' / 'xgboost' / holdout, holdout, cv_videos,
                [('xgboost', True)])
            run(modal / 'baseline-holdout-without-negatives' / 'holdout' / 'xgboost' / holdout, holdout,
                cv_videos, [('xgboost', False)])
            # Not the standard training set, and not the holdout video: both ignored.
            run(modal / 'baseline-holdout' / 'holdout' / 'debug' / holdout, holdout, cv_videos[:1],
                [('debug_model', True)])
            run(modal / 'baseline-holdout' / 'holdout' / 'fold' / cv_videos[0], cv_videos[0],
                [holdout, cv_videos[1]], [('fold_model', True)])
            (root / 'rule_based' / 'predictions').mkdir(parents=True)
            (root / 'rule_based' / 'predictions' / f'{holdout}.csv').write_text(header)
            with (patch('evaluation.generalizability.GENERALIZABILITY_DIR', root),
                  patch('evaluation.generalizability.HOLDOUT_DIR', root / 'holdout' / 'final'),
                  patch('evaluation.evaluate.read_ground_truth', new=lambda: truth.select('video_id', 'start', 'end')),
                  patch('evaluation.evaluate.read_ground_truth_labels', new=lambda *args, **kwargs: truth),
                  patch('video_source.download', side_effect=AssertionError('unexpected download'))):
                _, definitions = report.app.run()
        self.assertEqual(definitions['holdout'], holdout)
        self.assertEqual(set(definitions['evaluations']),
                         {'rl_fqi_turns', 'xgboost', 'xgboost_without_negatives', 'rule_based'})
        self.assertEqual(definitions['predictions']['rule_based'].height, 0)
        for results, _ in definitions['evaluations'].values():
            self.assertEqual(results['video_id'].to_list(), [holdout, 'overall'])

if __name__ == '__main__':
    unittest.main()
