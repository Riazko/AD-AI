"""Pair the two saved pilot outputs, audit scores and locate missed pixels."""

import io
from statistics import mean, median
from zipfile import ZipFile

import cv2
import numpy as np
import tifffile

from dataset import ROOT, SYNTH, read_csv, read_sequence, load_split
from evaluate import write_rows
from metrics import METRICS, score

REPORT = ROOT / "analysis" / "a1"
METHODS = ("a0", "a1")


def masks_for(seq):
    return [tifffile.imread(ROOT / "predictions" / m / "pilot" / f"{seq}_mask.tif")
            for m in METHODS]


def track_stats(seq, masks, methods=METHODS):
    """Audit the coverage of short and longer annotated polylines, per frame."""
    with ZipFile(SYNTH / f"{seq}.zip") as z:
        coords = np.loadtxt(io.BytesIO(z.read(f"{seq}/tracks.csv")), delimiter=",",
                            skiprows=1, usecols=(0, 1, 2, 3, 4))
    coords = coords[np.lexsort((coords[:, 2], coords[:, 0], coords[:, 1]))]
    cuts = np.flatnonzero(np.any(np.diff(coords[:, :2], axis=0), axis=1)) + 1
    counts = {group: [] for group in ("short", "longer")}
    for path in np.split(coords, cuts):
        length = np.linalg.norm(np.diff(path[:, 3:5], axis=0), axis=1).sum()
        frame = int(path[0, 1])
        y, x = np.rint(path[:, 3:5]).astype(int).T
        valid = (y >= 0) & (x >= 0) & (y < masks[0].shape[1]) & (x < masks[0].shape[2])
        if not valid.any():
            raise ValueError(f"No points in frame {frame} of {seq}")
        hits = [int(pred[frame, y[valid], x[valid]].sum()) for pred in masks]
        counts["short" if length < 20 else "longer"].append([int(valid.sum()), *hits])
    for group, values in counts.items():
        points, a, b = np.array(values, dtype=int).reshape(-1, 3).T
        first, second = methods
        yield {"id": seq, "group": group, "paths": len(points), "points": points.sum(),
               f"{first}_hits": a.sum(), f"{second}_hits": b.sum(),
               f"{first}_no_hits": (a == 0).sum(), f"{second}_no_hits": (b == 0).sum(),
               "lost": ((a > 0) & (b == 0)).sum(), "gained": ((a == 0) & (b > 0)).sum()}


def border_stats(seq, target, masks):
    """Count missed foreground pixels within the one-pixel rim and interior."""
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    core = np.stack([cv2.erode(frame, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
                     for frame in target])
    for name, region in (("rim", target - core), ("core", core)):
        counts = [int(np.count_nonzero(region > mask)) for mask in masks]
        yield dict(id=seq, region=name, pixels=int(region.sum()), a0_fn=counts[0], a1_fn=counts[1])


def compare():
    pilot = [r for r in load_split() if r["pilot"] == "1"]
    stored = [read_csv(ROOT / "analysis" / m / "metrics.csv") for m in METHODS]
    for table in stored:
        if len(table) != len(pilot) or {r["id"] for r in table} != {r["id"] for r in pilot}:
            raise ValueError("Both runs must use the same nine pilot IDs")
    pairs, borders, tracks, frames = [], [], [], []
    expected_paths = {r["id"]: int(r["n_paths"]) for r in read_csv(SYNTH / "index.csv")}
    for row in pilot:
        seq = row["id"]
        _, target = read_sequence(seq)
        masks = masks_for(seq)
        pair = dict(id=seq, density=row["density"], snr=row["snr"])
        for method, pred, table in zip(METHODS, masks, stored):
            stat = score(pred, target)
            saved = next(r for r in table if r["id"] == seq)
            if any(float(saved[k]) != v for k, v in stat.items()):
                raise ValueError(f"Stale scores for {method} {seq}")
            pair.update({f"{method}_{k}": value for k, value in stat.items()})
        for k in METRICS:
            pair[f"delta_{k}"] = pair[f"a1_{k}"] - pair[f"a0_{k}"]
        pairs.append(pair)
        regions = list(border_stats(seq, target, masks))
        paths = list(track_stats(seq, masks))
        if sum(r["paths"] for r in paths) != expected_paths[seq]:
            raise ValueError(f"Incorrect number of paths for {seq}")
        for key in ("a0_fn", "a1_fn"):
            if sum(r[key] for r in regions) != pair[key]:
                raise ValueError(f"Missed pixels do not sum to {key} for {seq}")
        borders.extend(regions)
        tracks.extend(paths)
        if seq == "S0002":
            for i, t in enumerate(target):
                entry = dict(frame=i, reference_pct=100 * t.mean())
                for method, mask in zip(METHODS, masks):
                    entry[f"{method}_pct"] = 100 * mask[i].mean()
                    entry.update({f"{method}_{k}": v for k, v in score(mask[i], t).items()})
                frames.append(entry)
    write_rows(REPORT / "paired.csv", pairs)
    write_rows(REPORT / "borders.csv", borders)
    write_rows(REPORT / "paths.csv", tracks)
    write_rows(REPORT / "S0002_frames.csv", frames)
    groups = []
    for snr in ("all", "6", "12", "20"):
        sample = [p for p in pairs if snr == "all" or p["snr"] == snr]
        delta = [p["delta_dice"] for p in sample]
        summary = dict(snr=snr, n=len(sample), improved=sum(v > 0 for v in delta),
                       median_delta_dice=median(delta), min_delta_dice=min(delta),
                       max_delta_dice=max(delta))
        for key in METRICS:
            for prefix in (*METHODS, "delta"):
                field = f"{prefix}_{key}"
                summary[field] = mean(p[field] for p in sample)
        groups.append(summary)
        print(f"SNR {snr}: mean Dice change {mean(delta):+.5f}, "
              f"median {median(delta):+.5f}, improved {summary['improved']}/{len(sample)}")
    write_rows(REPORT / "summary.csv", groups)


if __name__ == "__main__":
    compare()
