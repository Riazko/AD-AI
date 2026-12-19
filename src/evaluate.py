"""Run predictions on the pilot subset, then score the saved TIFFs."""

import argparse
import csv
import io
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import tifffile

from dataset import ROOT, SYNTH, REAL, load_split
from metrics import METRICS, score
from predict import DEFAULT_CONFIG, load_config, predict_file


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def evaluate(config_path):
    config = load_config(config_path)
    method = config["method"]
    if method == "ml":
        raise ValueError("The final MLP was fitted on the pilot records. Use train.py for out-of-fold scores.")
    output = ROOT / "predictions" / method / "pilot"
    report = ROOT / "analysis" / method
    report.mkdir(parents=True, exist_ok=True)
    pilot = [r for r in load_split() if r["pilot"] == "1"]
    times, results = [], []
    for r in pilot:
        seq = r["id"]
        elapsed = predict_file(SYNTH / f"{seq}.zip", output / f"{seq}_mask.tif", config)
        times.append(dict(id=seq, **elapsed))
    real_time = predict_file(REAL, output / "real_mask.tif", config)
    write_rows(report / "times.csv", [*times, dict(id="real", **real_time)])

    # Do not open a single reference mask until all predictions have been saved.
    for r in pilot:
        seq = r["id"]
        prediction = tifffile.imread(output / f"{seq}_mask.tif")
        with ZipFile(SYNTH / f"{seq}.zip") as z:
            target = tifffile.imread(io.BytesIO(z.read(f"{seq}/mask.tif")))
        stats = score(prediction, target)
        results.append(dict(id=seq, density=r["density"], snr=r["snr"], **stats))
        print(seq, " ".join(f"{key}={stats[key]:.4f}" for key in METRICS))
    write_rows(report / "metrics.csv", results)
    print("Mean", " ".join(f"{k}={mean(r[k] for r in results):.6f}" for k in METRICS))
    print(f"Pilot segmentation {sum(t['segment_s'] for t in times):.3f} s, "
          f"including I/O {sum(t['total_s'] for t in times):.3f} s")
    print(f"Real sequence including I/O {real_time['total_s']:.3f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    evaluate(parser.parse_args().config)
