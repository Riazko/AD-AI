"""Model selection uses development sequences only. No holdout images are opened."""

import json
import itertools
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import mean
from time import perf_counter

import cv2
import numpy as np

from dataset import ROOT, load_split, read_sequence
from evaluate import write_rows
from metrics import METRICS, from_counts
from predict import blur, correct_background, load_config, otsu_level, threshold_mask

OUT = ROOT / "analysis" / "development"
SEARCH = json.loads((ROOT / "configs/search.json").read_text(encoding="utf-8"))


def development_rows():
    groups = defaultdict(list)
    for row in load_split():
        if row["split"] == "dev":
            groups[row["density"], row["snr"]].append(row)
    rng = np.random.default_rng(SEARCH["seed"])
    records = []
    for key in sorted(groups):
        group = groups[key]
        for i, index in enumerate(rng.permutation(len(group))):
            records.append({**group[index], "fold": i % 3})
    return sorted(records, key=lambda row: row["id"])


def classical_configs():
    grid = SEARCH["classical"]
    variants = {m: load_config(ROOT / "configs" / f"{m}.json") for m in ("a0", "a1")}
    for ranges in (grid, SEARCH["refinement"]):
        for sigma, bg, scale in itertools.product(ranges["sigma"], ranges["background_sigma"],
                                                 ranges["threshold_scale"]):
            name = f"a2_s{sigma:g}_b{bg:g}_t{scale:g}"
            variants[name] = dict(method="a2", sigma=sigma, background_sigma=bg, threshold_scale=scale,
                                  min_area=grid["min_area"], min_span=grid["min_span"])
    return variants


def classical_masks(frame, variants):
    """Share identical filters when comparing configurations on one frame."""
    smoothed, corrected = {}, {}
    for name, cfg in variants.items():
        s, b = cfg["sigma"], cfg.get("background_sigma")
        if s not in smoothed:
            smoothed[s] = blur(frame, s)
        if (s, b) not in corrected:
            signal = smoothed[s] if b is None else correct_background(smoothed[s], b)
            corrected[s, b] = signal, otsu_level(signal)
        signal, threshold = corrected[s, b]
        yield name, threshold_mask(signal, threshold, cfg)


def sequence_scores(row, predictions, truth):
    target_pixels = int(np.count_nonzero(truth))
    totals = defaultdict(lambda: [0, 0])
    for reference, outputs in zip(truth, predictions, strict=True):
        for name, mask in outputs:
            totals[name][0] += int(np.count_nonzero(mask & reference))
            totals[name][1] += int(np.count_nonzero(mask))
    return [dict(id=row["id"], fold=row["fold"], density=row["density"], snr=row["snr"],
                 variant=name, **from_counts(tp, predicted - tp, target_pixels - tp))
            for name, (tp, predicted) in totals.items()]


def summarize(results):
    by_name = defaultdict(list)
    for r in results:
        by_name[r["variant"]].append(r)
    summary = []
    for name, rows in by_name.items():
        if len(rows) != 54 or len({r["id"] for r in rows}) != 54:
            raise ValueError(f"Incomplete variant {name}")
        values = {k: mean(float(r[k]) for r in rows) for k in METRICS}
        summary.append(dict(variant=name, **values))
    return sorted(summary, key=lambda x: -x["dice"])


def classical_sequence(row, variants):
    images, truth = read_sequence(row["id"])
    return sequence_scores(row, (classical_masks(x, variants) for x in images), truth)


def run_classical(refine_only=False):
    start = perf_counter()
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    rows = development_rows()
    write_rows(OUT / "folds.csv", rows)
    results, variants = [], classical_configs()
    if refine_only:
        from dataset import read_csv
        results = read_csv(OUT / "classical.csv")
        # This option is only for adding configurations to the existing run.
        completed = {r["variant"] for r in results}
        variants = {k: v for k, v in variants.items() if k not in completed}
        if not variants:
            print("No additional configurations")
            return
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, sequence in enumerate(pool.map(classical_sequence, rows, itertools.repeat(variants)), 1):
            results.extend(sequence)
            if i % 6 == 0:
                print(f"Classical {i}/54, {perf_counter()-start:.1f} s", flush=True)
    summary = summarize(results)
    write_rows(OUT / "classical.csv", results)
    write_rows(OUT / "classical_summary.csv", summary)
    print(summary[:3])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refine-only", action="store_true")
    run_classical(parser.parse_args().refine_only)
