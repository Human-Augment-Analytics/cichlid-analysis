"""Training-set preparation for the RL agents (models/rl_fqi/augment.py)."""

import unittest

import numpy as np

from models.rl_fqi.augment import filter_empty, mirror_map, mirrored, training_set
from models.rl_fqi.fqi import Video
from models.rl_fqi.mdp import STEP, step_labels

COLUMNS = ['speed', 'rel_heading_rad_sin_mean', 'rel_heading_rad_sin_min', 'rel_heading_rad_sin_max',
           'rel_heading_rad_cos_min', 'd_orbital_rad_s_max', 'd_orbital_rad_s_min', 'rule_orbit_rate', 'rule_turns_4s']


def video(steps=4000, spans=((1000, 1100), (3000, 3050)), seed=0):
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=(steps, len(COLUMNS))).astype(np.float32)
    frames = [(a * STEP, b * STEP - 1) for a, b in spans]
    return Video.from_spans('v', obs, steps * STEP, frames)


class MirrorTests(unittest.TestCase):
    def test_signed_columns_flip_and_min_max_swap(self):
        source, sign = mirror_map(COLUMNS)
        self.assertEqual(sign.tolist(), [1, -1, -1, -1, 1, -1, -1, -1, 1])
        self.assertEqual(COLUMNS[source[2]], 'rel_heading_rad_sin_max')  # min -> -max
        self.assertEqual(COLUMNS[source[5]], 'd_orbital_rad_s_min')  # max -> -min
        v = video()
        m = mirrored(v, COLUMNS)
        np.testing.assert_array_equal(m.obs[:, 2], -v.obs[:, 3])
        np.testing.assert_array_equal(mirrored(m, COLUMNS).obs, v.obs)  # its own inverse
        np.testing.assert_array_equal(m.labels, v.labels)

    def test_unpaired_signed_min_is_rejected(self):
        with self.assertRaises(ValueError):
            mirror_map(['bearing_1_rad_sin_min'])
        with self.assertRaises(ValueError):
            mirror_map(['dino_000'])


class FilterTests(unittest.TestCase):
    def test_every_event_step_is_kept_and_labels_match_spans(self):
        v = video()
        pieces = filter_empty(v, margin_s=30, background_share=0.0)
        self.assertEqual(len(pieces), 2)
        self.assertEqual(sum((p.labels >= 0.5).sum() for p in pieces), (v.labels >= 0.5).sum())
        self.assertLess(sum(len(p.labels) for p in pieces), 0.2 * len(v.labels))
        for p in pieces:
            np.testing.assert_allclose(p.labels, step_labels(p.spans, p.frame_count))
            self.assertEqual(len(p.obs), len(p.labels))

    def test_background_share_adds_empty_chunks_and_mirror_doubles(self):
        v = video()
        plain = sum(len(p.labels) for p in filter_empty(v, 30, 0.0))
        more = sum(len(p.labels) for p in filter_empty(v, 30, 0.5, rng=np.random.default_rng(1)))
        self.assertGreater(more, plain)
        both = training_set([v], COLUMNS, mirror=True, margin_s=30, background_share=0.0)
        self.assertEqual(len(both), 4)
        self.assertTrue(any(p.name.startswith('v~mirror') for p in both))


if __name__ == '__main__':
    unittest.main()
