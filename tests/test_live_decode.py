"""Fixed-lag online decoding (models/common/live_decode.py)."""

import itertools
import unittest

import numpy as np

from models.common.live_decode import decode, step_scores


def total(labels, scores, threshold, cost):
    labels = np.asarray(labels)
    switches = np.abs(np.diff(np.r_[0, labels])).sum()
    return float(np.where(labels == 1, scores - threshold, threshold - scores).sum() - cost * switches)


class LiveDecodeTests(unittest.TestCase):
    def test_full_lag_equals_the_best_sequence(self):
        rng = np.random.default_rng(1)
        for _ in range(30):
            scores = rng.random(10)
            threshold, cost = rng.uniform(0.3, 0.7), rng.choice([0.0, 0.5, 1.0, 2.0])
            best = max(total(seq, scores, threshold, cost) for seq in itertools.product((0, 1), repeat=10))
            self.assertAlmostEqual(total(decode(scores, threshold, cost, lag_steps=10), scores, threshold, cost), best)

    def test_a_decision_uses_no_score_beyond_the_lag(self):
        rng = np.random.default_rng(2)
        scores = rng.random(200)
        base = decode(scores, 0.5, 1.0, lag_steps=7)
        for t in (20, 100, 150):
            changed = scores.copy()
            changed[t + 8:] = rng.random(len(changed) - t - 8)
            np.testing.assert_array_equal(decode(changed, 0.5, 1.0, lag_steps=7)[:t + 1], base[:t + 1])

    def test_switch_cost_removes_short_flickers(self):
        scores = np.full(100, 0.1)
        scores[40:60] = 0.9
        scores[10] = 0.9  # one isolated step
        actions = decode(scores, 0.5, 1.0)
        self.assertEqual(actions[10], 0)
        self.assertTrue(actions[42:58].all())

    def test_step_scores_average_each_step(self):
        np.testing.assert_allclose(step_scores(np.r_[np.ones(15), np.zeros(15), [1.0] * 5], 35), [1, 0, 1])


if __name__ == '__main__':
    unittest.main()
