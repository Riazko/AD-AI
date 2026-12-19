import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metrics import METRICS, score
from predict import inputs, load_config, predict_file, segment


class TestMetrics(unittest.TestCase):
    def test_exact(self):
        mask = np.array([0, 1, 0, 1])
        self.assertEqual(score(mask, mask), dict(tp=2, fp=0, fn=0, dice=1, iou=1,
                                                precision=1, recall=1))

    def test_partial(self):
        # Two true positives, one false positive, three missed pixels.
        result = score(np.array([1, 1, 1, 0, 0, 0, 0]), np.array([1, 1, 0, 1, 1, 1, 0]))
        self.assertEqual(result, dict(tp=2, fp=1, fn=3, dice=0.5, iou=1/3,
                                      precision=2/3, recall=2/5))

    def test_disjoint_or_empty(self):
        a = np.array([0, 1])
        empty = np.zeros_like(a)
        for pred, truth in [(a, 1-a), (empty, a), (a, empty)]:
            self.assertTrue(all(score(pred, truth)[k] == 0 for k in METRICS))
        self.assertTrue(all(score(empty, empty)[k] == 1 for k in METRICS))

    def test_pool_before_scoring(self):
        pred = np.array([[[1, 0, 0]], [[0, 0, 0]]])
        truth = np.array([[[1, 0, 0]], [[1, 1, 1]]])
        self.assertAlmostEqual(score(pred, truth)["dice"], 2/5)

    def test_invalid_mask(self):
        for invalid in [np.ones((2, 1)), np.array([0, 255]), np.array([0, np.nan])]:
            with self.assertRaises(ValueError):
                score(np.zeros(2), invalid)


class TestPrediction(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.stack = np.full((2, 32, 32), 90, dtype=np.uint16)
        self.stack[0, :, 12:20] = 1000

    def test_bright_stripe_and_flat_frame(self):
        result = segment(self.stack, self.config)
        self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(result, self.stack > 90)
        np.testing.assert_array_equal(result[0], segment(self.stack[0], self.config))

    def test_standalone_tiff_matches_zip(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            path = root / "stack.tif"
            tifffile.imwrite(path, self.stack, photometric="minisblack")
            predict_file(path, root / "plain_mask.tif", self.config)
            with ZipFile(root / "test.zip", "w") as archive:
                archive.write(path, "example/stack.tif")
                archive.writestr("example/mask.tif", b"unreadable mask")
            predict_file(root / "test.zip", root / "zip_mask.tif", self.config)
            expected = tifffile.imread(root / "plain_mask.tif")
            np.testing.assert_array_equal(expected, self.stack > 90)
            np.testing.assert_array_equal(expected, tifffile.imread(root / "zip_mask.tif"))

    def test_directory_skips_annotations(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            for f in ["stack.tif", "centerline.tif", "mask.tif", "test_mask.tif", "metadata.csv"]:
                (root / f).touch()
            self.assertEqual(inputs(root), [root / "stack.tif"])

    def test_invalid_input(self):
        for bad in [self.stack.astype(float), self.stack[None], self.stack[:0]]:
            with self.assertRaises(ValueError):
                segment(bad, self.config)


if __name__ == "__main__":
    unittest.main()
