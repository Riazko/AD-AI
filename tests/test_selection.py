import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dataset import ROOT
from development import classical_configs, classical_masks, development_rows, sequence_scores
from metrics import score
from pixel_model import features, probability
from predict import classify, load_config, remove_specks, segment


class TestSelection(unittest.TestCase):
    def test_whole_records_in_balanced_folds(self):
        rows = development_rows()
        self.assertEqual(len({r["id"] for r in rows}), 54)
        self.assertTrue(all(r["split"] == "dev" for r in rows))
        for f in range(3):
            valid = [r for r in rows if r["fold"] == f]
            train = [r for r in rows if r["fold"] != f]
            self.assertEqual((len(train), len(valid)), (36, 18))
            self.assertFalse({r["id"] for r in train} & {r["id"] for r in valid})
            counts = Counter((r["density"], r["snr"]) for r in valid)
            self.assertEqual((len(counts), set(counts.values())), (9, {2}))

    def test_components_and_connectivity(self):
        mask = np.zeros((64, 64), np.uint8)
        mask[1:8, 1:8] = 1  # too compact for A2
        mask[20:22, 1:12] = 1  # too small for both
        mask[30:35, 1:6] = mask[35:40, 6:11] = 1  # diagonal contact
        filtered = remove_specks(mask, 40, 10)
        self.assertEqual(filtered.sum(), 50)
        self.assertEqual(filtered[35, 6], 1)
        self.assertEqual(classify(mask, {"min_area": 32, "threshold": .5}).sum(), 99)

    def test_search_matches_single_prediction(self):
        image = np.random.default_rng(1).integers(100, 200, (64, 64), dtype=np.uint16)
        image[4:60, 32:35] += 400
        methods = classical_configs()
        self.assertEqual(len(methods), 27)
        for name, mask in classical_masks(image, methods):
            np.testing.assert_array_equal(mask, segment(image, methods[name]))

    def test_streaming_matches_reference(self):
        truth = np.array([[[1, 0], [0, 0]], [[1, 1], [1, 1]]], np.uint8)
        pred = np.array([[[0, 1], [0, 0]], [[1, 0], [1, 0]]], np.uint8)
        result = sequence_scores(development_rows()[0], ([("x", p)] for p in pred), truth)[0]
        for k, v in score(pred, truth).items():
            self.assertEqual(result[k], v)

    def test_model_inputs_and_probabilities(self):
        cfg = load_config(ROOT / "configs/ml.json")
        image = np.full((96, 96), 90, np.uint16)
        image[15:75, 46:51] = 480
        idx, x = features(image)
        self.assertEqual(x.shape, (len(idx), 19))
        self.assertTrue(np.isfinite(x).all())
        prob = probability(x, cfg["network"])
        self.assertTrue(np.all((prob >= 0) & (prob <= 1)))
        self.assertGreater(prob.max(), .5)
        masks = segment(np.stack([image, np.zeros_like(image)]), cfg)
        self.assertEqual(masks.dtype, np.uint8)
        self.assertTrue(masks[0].any())
        self.assertFalse(masks[1].any())
        np.testing.assert_array_equal(masks[0], segment(image, cfg))


if __name__ == "__main__":
    unittest.main()
