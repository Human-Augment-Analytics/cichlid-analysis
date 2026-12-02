"""Computer-vision step features (models/common/cv_steps.py) and how the RL agents read them."""

import unittest

import numpy as np

from models.common.cv_steps import crop, crop_matrix, rotation
from models.rl_fqi.features import split_cv


class FlowTests(unittest.TestCase):
    def test_clockwise_rotation_on_screen_is_positive(self):
        size = 64
        y, x = np.mgrid[0:size, 0:size].astype(np.float32)
        rx, ry = x - (size / 2 - 0.5), y - (size / 2 - 0.5)
        omega = 0.05  # rad/frame; clockwise on screen (y down): v = omega * rx, u = -omega * ry
        flow = np.dstack([-omega * ry, omega * rx])
        mid, act, speed, trans, active = rotation(flow, 0.01, (size / 2 - 0.5, size / 2 - 0.5))
        self.assertAlmostEqual(mid, omega, places=4)
        self.assertAlmostEqual(act, omega, places=3)
        self.assertLess(trans, 1e-4)  # pure rotation does not translate
        self.assertGreater(active, 0.9)
        self.assertLess(rotation(-flow, 0.01)[0], 0)

    def test_crop_maps_its_centre_to_the_requested_point(self):
        m = crop_matrix((100.0, 50.0), 30.0, 10, angle=np.pi / 2)
        centre = m @ np.array([5.0, 5.0, 1.0])  # crop pixel coordinates -> video pixel coordinates
        np.testing.assert_allclose(centre, [100.0, 50.0], atol=1e-4)
        frame = np.zeros((200, 300), np.uint8)
        frame[45:56, 95:106] = 255
        patch = crop(frame, (100.0, 50.0), 30.0, 10)
        self.assertGreater(patch[4:7, 4:7].mean(), 200)
        self.assertEqual(patch[0, 0], 0)

    def test_dropped_stream_reconnects_at_the_next_frame(self):
        import models.common.cv_steps as cv_steps

        drops = iter([7, 15])  # the 1st connection ends after frame 6, the 2nd after frame 14

        class Capture:
            def __init__(self, *args):
                self.position, self.stop = 0, next(drops, 10**9)

            def isOpened(self):
                return True

            def set(self, prop, value):
                self.position = int(value)

            def get(self, prop):
                return self.position

            def read(self):
                if self.position >= self.stop:
                    return False, None
                self.position += 1
                return True, np.full((2, 2), self.position - 1, np.uint8)

            def release(self):
                pass

        original, sleep = cv_steps.cv2.VideoCapture, cv_steps.time.sleep
        cv_steps.cv2.VideoCapture, cv_steps.time.sleep = Capture, lambda seconds: None
        try:
            got = [(i, int(f[0, 0])) for i, f in cv_steps.frames('url', 20)]
        finally:
            cv_steps.cv2.VideoCapture, cv_steps.time.sleep = original, sleep
        self.assertEqual(got, [(i, i) for i in range(20)])

    def test_feature_set_names(self):
        self.assertEqual(split_cv('pairmotionflowdino'), ('pairmotion', ('flow', 'dino')))
        self.assertEqual(split_cv('pairturnsflow'), ('pairturns', ('flow',)))
        self.assertEqual(split_cv('pairmotion'), ('pairmotion', ()))


if __name__ == '__main__':
    unittest.main()
