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


REAL = ['track_count', 'pair_count', 'Nose_mean', 'turn_mean', 'centroid_distance_px_mean', 'dist_nose1_tailtip2_px_min',
        'dist_nose2_tailtip1_px_min', 'd_heading_1_rad_s_mean', 'd_heading_2_rad_s_mean', 'd_orbital_rad_s_mean',
        'orbital_rad_sin_min', 'orbital_rad_sin_max', 'orbital_rad_cos_mean', 'rel_heading_rad_sin_min',
        'rel_heading_rad_sin_max', 'rel_heading_rad_cos_mean', 'bearing_1_rad_sin_mean', 'bearing_2_rad_sin_mean',
        'rule_closest_dist_px', 'rule_orbit_rate', 'rule_close', 'rule_turns_4s']


def real_video(steps=2000, seed=0):
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=(steps, len(REAL))).astype(np.float32)
    obs[:, :2] = rng.integers(0, 4, size=(steps, 2))
    return Video.from_spans('v', obs, steps * STEP, [(300 * STEP, 400 * STEP - 1), (1500 * STEP, 1560 * STEP - 1)])


class AugmentationTests(unittest.TestCase):
    def test_swap_exchanges_fish_and_is_its_own_inverse(self):
        from models.rl_fqi.augment import swapped
        v = real_video()
        s = swapped(v, REAL)
        i = REAL.index
        np.testing.assert_array_equal(s.obs[:, i('d_heading_1_rad_s_mean')], v.obs[:, i('d_heading_2_rad_s_mean')])
        np.testing.assert_array_equal(s.obs[:, i('dist_nose1_tailtip2_px_min')], v.obs[:, i('dist_nose2_tailtip1_px_min')])
        np.testing.assert_array_equal(s.obs[:, i('orbital_rad_sin_min')], -v.obs[:, i('orbital_rad_sin_max')])
        np.testing.assert_array_equal(s.obs[:, i('orbital_rad_cos_mean')], -v.obs[:, i('orbital_rad_cos_mean')])
        np.testing.assert_array_equal(s.obs[:, i('rel_heading_rad_cos_mean')], v.obs[:, i('rel_heading_rad_cos_mean')])
        np.testing.assert_array_equal(s.obs[:, i('d_orbital_rad_s_mean')], v.obs[:, i('d_orbital_rad_s_mean')])
        np.testing.assert_array_equal(swapped(s, REAL).obs, v.obs)

    def test_speed_rescales_time_rates_and_spans(self):
        from models.rl_fqi.augment import time_scaled
        v = real_video()
        f = time_scaled(v, REAL, 1.25)
        self.assertEqual(len(f.obs), 1600)
        self.assertEqual(len(f.labels), len(f.obs))
        self.assertAlmostEqual((f.labels >= 0.5).sum() / (v.labels >= 0.5).sum(), 0.8, delta=0.02)
        i = REAL.index
        np.testing.assert_allclose(f.obs[10, i('rule_orbit_rate')], 1.25 * v.obs[12, i('rule_orbit_rate')], rtol=1e-6)
        np.testing.assert_allclose(f.obs[10, i('orbital_rad_sin_min')], v.obs[12, i('orbital_rad_sin_min')])
        np.testing.assert_array_equal(f.obs[:, i('track_count')], v.obs[np.minimum(np.rint(np.arange(1600) * 1.25)
                                                                                  .astype(int), 1999), 0])

    def test_zoom_dropout_and_noise_touch_only_their_columns(self):
        from models.rl_fqi.augment import noisy, track_dropout, zoomed
        v = real_video()
        i = REAL.index
        z = zoomed(v, REAL, 1.1)
        np.testing.assert_allclose(z.obs[:, i('rule_closest_dist_px')], 1.1 * v.obs[:, i('rule_closest_dist_px')], rtol=1e-6)
        np.testing.assert_array_equal(z.obs[:, i('turn_mean')], v.obs[:, i('turn_mean')])
        d = track_dropout(v, REAL, 0.2, np.random.default_rng(0))
        gap = np.isnan(d.obs[:, i('centroid_distance_px_mean')])
        self.assertTrue(0.05 < gap.mean() < 0.4)
        self.assertTrue(np.all(d.obs[gap, i('pair_count')] == 0) and np.all(d.obs[gap, i('track_count')] <= 1))
        np.testing.assert_array_equal(d.obs[:, i('Nose_mean')], v.obs[:, i('Nose_mean')])
        np.testing.assert_array_equal(d.labels, v.labels)
        n = noisy(v, REAL, 0.1, np.random.default_rng(0))
        np.testing.assert_array_equal(n.obs[:, i('rule_close')], v.obs[:, i('rule_close')])
        self.assertGreater(np.abs(n.obs[:, i('Nose_mean')] - v.obs[:, i('Nose_mean')]).mean(), 0.01)

    def test_training_set_adds_copies(self):
        v = real_video()
        plain = training_set([v], REAL, margin_s=0)
        more = training_set([v], REAL, margin_s=0, copies=2, swap=0.5, zoom=0.1, speed=0.2, dropout=0.05, noise=0.05)
        self.assertEqual(len(plain), 2)
        self.assertEqual(len(more), 6)
        self.assertEqual(len({p.name for p in more}), 6)


class SymmetricFeatureTests(unittest.TestCase):
    COLUMNS = ['bearing_1_rad_sin_mean', 'bearing_2_rad_sin_mean', 'rel_heading_rad_sin_mean', 'rel_heading_rad_sin_min',
               'rel_heading_rad_sin_max', 'rel_heading_rad_cos_mean', 'dist_nose1_tailtip2_px_mean',
               'dist_nose2_tailtip1_px_mean', 'track_count']

    def test_features_are_invariant_to_the_fish_swap(self):
        from models.rl_fqi.augment import swap_map, symmetric_features, symmetric_plan
        names = [n for n, *_ in symmetric_plan(self.COLUMNS)]
        self.assertEqual(names, ['sym_mean_bearing_1_rad_sin_mean', 'sym_absdiff_bearing_1_rad_sin_mean',
                                 'sym_abs_rel_heading_rad_sin_mean', 'sym_absmax_rel_heading_rad_sin',
                                 'sym_mean_dist_nose1_tailtip2_px_mean', 'sym_absdiff_dist_nose1_tailtip2_px_mean'])
        obs = np.random.default_rng(0).normal(size=(20, len(self.COLUMNS))).astype(np.float32)
        obs[3, 0] = np.nan
        source, sign = swap_map(self.COLUMNS)
        a = symmetric_features(obs, self.COLUMNS)
        b = symmetric_features(obs[:, source] * sign, self.COLUMNS)
        np.testing.assert_allclose(a, b, equal_nan=True)
        self.assertTrue(np.isnan(a[3, :2]).all() and np.isfinite(a[3, 2:]).all())

    def test_swap_copies_hold_the_swapped_values(self):
        from models.rl_fqi.augment import swap_copy_features, swap_copy_plan, swap_map
        plan = swap_copy_plan(self.COLUMNS)
        self.assertEqual([n for n, *_ in plan], ['swap_bearing_1_rad_sin_mean', 'swap_bearing_2_rad_sin_mean',
                                                 'swap_rel_heading_rad_sin_mean', 'swap_rel_heading_rad_sin_min',
                                                 'swap_rel_heading_rad_sin_max', 'swap_dist_nose1_tailtip2_px_mean',
                                                 'swap_dist_nose2_tailtip1_px_mean'])
        obs = np.random.default_rng(1).normal(size=(5, len(self.COLUMNS))).astype(np.float32)
        source, sign = swap_map(self.COLUMNS)
        changed = [i for i in range(len(self.COLUMNS)) if source[i] != i or sign[i] < 0]
        np.testing.assert_allclose(swap_copy_features(obs, plan), (obs[:, source] * sign)[:, changed])
        np.testing.assert_allclose(swap_copy_features(obs, plan)[:, 2], -obs[:, 2])
