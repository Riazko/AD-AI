import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from predict import DEFAULT_CONFIG, correct_background, load_config, segment


class TestBackgroundCorrection(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(DEFAULT_CONFIG.with_name("a1.json"))

    def test_invalid_background_scale(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "config.json"
            for value in (0, 1, -3, "12", True, float("inf")):
                path.write_text(json.dumps({**self.cfg, "background_sigma": value}))
                with self.assertRaises(ValueError):
                    load_config(path)

    def test_dark_pixels_do_not_wrap_around(self):
        for dtype in (np.uint8, np.uint16):
            image = np.full((72, 72), 100, dtype=dtype)
            image[36, 36] = 0
            image[45, 45] = 240
            contrast = correct_background(image, 12)
            self.assertEqual(contrast.dtype, dtype)
            self.assertEqual(contrast[36, 36], 0)
            self.assertEqual(contrast.max(), contrast[45, 45])
            self.assertLessEqual(contrast.max(), 140)
            self.assertGreater(contrast[45, 45], 130)

    def test_flat_frames_and_independent_thresholds(self):
        empty = np.full((96, 96), 65535, dtype=np.uint16)
        line = np.full_like(empty, 100)
        line[:, 46:51] += 300
        out = segment(np.stack([empty, line, line + 500]), self.cfg)
        self.assertEqual(out.dtype, np.uint8)
        self.assertFalse(out[0].any())
        self.assertTrue(out[1, :, 48].all())
        self.assertFalse(out[1, :, :30].any())
        np.testing.assert_array_equal(out[1], out[2])
        np.testing.assert_array_equal(out[1], segment(line, self.cfg))

    def test_stripe_on_a_brightness_gradient(self):
        frame = np.tile(np.arange(128, dtype=np.uint16) * 2 + 100, (128, 1))
        frame[:, 32:37] += 100
        mask = segment(frame, self.cfg)
        self.assertTrue(mask[:, 34].all())
        self.assertFalse(mask[:, 60:].any())


if __name__ == "__main__":
    unittest.main()
