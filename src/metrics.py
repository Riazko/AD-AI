"""Binary segmentation metrics pooled over all pixels of one sequence."""

import numpy as np

METRICS = ("dice", "iou", "precision", "recall")


def score(pred, truth):
    if pred.shape != truth.shape or not pred.size:
        raise ValueError("Masks must have equal, nonempty shapes")
    for array in (pred, truth):
        if not np.all((array == 0) | (array == 1)):
            raise ValueError("Expected mask values 0 and 1")
    tp = int(np.count_nonzero(np.logical_and(pred, truth)))
    fp = int(np.count_nonzero(pred)) - tp
    fn = int(np.count_nonzero(truth)) - tp
    return from_counts(tp, fp, fn)


def from_counts(tp, fp, fn):
    """Derive the same metrics from counts accumulated frame by frame."""
    # Internal convention: two empty masks agree, one empty mask scores zero.
    empty_score = float(tp + fp + fn == 0)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "dice": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else empty_score,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else empty_score,
        "precision": tp / (tp + fp) if tp + fp else empty_score,
        "recall": tp / (tp + fn) if tp + fn else empty_score,
    }
