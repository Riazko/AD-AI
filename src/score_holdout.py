"""Read-only scoring of completed holdout predictions, without fitting or inference."""

import io
from statistics import mean, median, stdev
from zipfile import ZipFile

import cv2
import numpy as np
import tifffile

from compare_pilot import track_stats
from dataset import SYNTH, read_csv
from evaluate import write_rows
from holdout import OUT, METHODS, read_mask, records, verify_predictions
from metrics import METRICS, score
from verify_choice import check_files

PAIRS = (("a0", "a1"), ("a2", "ml"))


def checked_score(pred, truth):
    result = score(pred, truth)
    # Independent contingency table, with the four (truth, prediction) pairs.
    _, fp, fn, tp = map(int, np.bincount((2 * truth + pred).ravel(), minlength=4))
    if (tp, fp, fn) != (result["tp"], result["fp"], result["fn"]):
        raise ValueError("Inconsistent confusion counts")
    if tp:
        expected = [2*tp/(truth.sum()+pred.sum()), tp/(truth | pred).sum(),
                    tp/pred.sum(), tp/truth.sum()]
        np.testing.assert_allclose([result[k] for k in METRICS], expected, atol=1e-12, rtol=0)
    return result


def subsets(rows):
    yield "all", "all", rows
    for key in ("snr", "density"):
        for value in sorted({r[key] for r in rows}, key=int):
            yield key, value, [r for r in rows if r[key] == value]


def summarize(rows, metrics, pairs):
    summary, changes = [], []
    for group, value, subset in subsets(rows):
        ids = {r["id"] for r in subset}
        label = dict(group=group, value=value, n=len(ids))
        for method in METHODS:
            sample = [r for r in metrics if r["id"] in ids and r["method"] == method]
            averages = {key: mean(r[key] for r in sample) for key in METRICS}
            dice = [r["dice"] for r in sample]
            summary.append(dict(**label, method=method, **averages, sd_dice=stdev(dice),
                                median_dice=median(dice), min_dice=min(dice), max_dice=max(dice)))
        for left, right in PAIRS:
            field = f"{right}_minus_{left}"
            delta = [p[field] for p in pairs if p["id"] in ids]
            changes.append(dict(**label, comparison=field, improved=sum(d > 0 for d in delta),
                                tied=sum(d == 0 for d in delta), mean=mean(delta), sd=stdev(delta),
                                median=median(delta), minimum=min(delta), maximum=max(delta)))
    return summary, changes


def describe_real():
    masks = read_mask("real", "ml")
    stats = []
    for i, mask in enumerate(masks):
        components = cv2.connectedComponents(mask, connectivity=8)[0] - 1
        stats.append(dict(frame=i, foreground_pct=100 * mask.mean(), components=components,
                          overlap_previous=score(mask, masks[i-1])["dice"] if i else None))
    return stats


def run():
    check_files()
    rows = records()
    timings = verify_predictions(rows)
    expected_paths = {r["id"]: int(r["n_paths"]) for r in read_csv(SYNTH / "index.csv")}
    results, pairs, frames = [], [], []
    paths = {key: [] for key in PAIRS}
    for row in rows:
        seq = row["id"]
        meta = {k: row[k] for k in ("id", "density", "snr")}
        with ZipFile(SYNTH / f"{seq}.zip") as archive:
            target = tifffile.imread(io.BytesIO(archive.read(f"{seq}/mask.tif")))
        masks = {method: read_mask(seq, method) for method in METHODS}
        pair = meta.copy()
        for method, mask in masks.items():
            measured = checked_score(mask, target)
            results.append(dict(**meta, method=method, **measured))
            pair[method] = measured["dice"]
            if method == "ml":
                local = [dict(id=seq, frame=i, **score(p, y))
                         for i, (p, y) in enumerate(zip(mask, target, strict=True))]
                if any(sum(r[k] for r in local) != measured[k] for k in ("tp", "fp", "fn")):
                    raise ValueError(f"Inconsistent frame totals for {seq}")
                frames.extend(local)
        for left, right in PAIRS:
            pair[f"{right}_minus_{left}"] = pair[right] - pair[left]
            details = list(track_stats(seq, [masks[left], masks[right]], (left, right)))
            if sum(r["paths"] for r in details) != expected_paths[seq]:
                raise ValueError(f"Path totals differ for {seq}")
            paths[left, right].extend(details)
        pairs.append(pair)
    summary, changes = summarize(rows, results, pairs)
    write_rows(OUT / "metrics.csv", results)
    write_rows(OUT / "paired.csv", pairs)
    write_rows(OUT / "summary.csv", summary)
    write_rows(OUT / "differences.csv", changes)
    write_rows(OUT / "ml_frames.csv", frames)
    write_rows(OUT / "real.csv", describe_real())
    for (left, right), details in paths.items():
        write_rows(OUT / f"paths_{left}_{right}.csv", details)
    for row in summary[:4]:
        total = sum(float(t["total_s"]) for t in timings
                    if t["method"] == row["method"] and t["id"] != "real")
        print(row["method"], {k: round(row[k], 5) for k in METRICS}, f"{total:.2f} s")


if __name__ == "__main__":
    run()
