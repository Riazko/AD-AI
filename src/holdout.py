"""Generate the frozen predictions before opening any holdout reference masks."""

import hashlib

import numpy as np
import tifffile

from dataset import ROOT, REAL, SYNTH, load_split, read_csv
from evaluate import write_rows
from predict import load_config, predict_file
from verify_choice import check_files

OUT = ROOT / "analysis" / "holdout"
MASKS = ROOT / "predictions" / "holdout"
METHODS = ("a0", "a1", "a2", "ml")


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def records():
    split = load_split()
    held = [r for r in split if r["split"] == "holdout"]
    train = {r["id"] for r in split if r["split"] == "dev"}
    dev = OUT.parent / "development"
    for table in ("folds.csv", "classical.csv", "ml.csv"):
        if {r["id"] for r in read_csv(dev / table)} != train:
            raise ValueError(f"Development IDs differ in {table}")
    if len(held) != 18 or train.intersection(r["id"] for r in held):
        raise ValueError("Invalid holdout")
    return held


def path_for(seq, method):
    return MASKS / method / f"{seq}_mask.tif"


def read_mask(seq, method):
    mask = tifffile.imread(path_for(seq, method))
    if mask.shape != (30, 512, 512) or mask.dtype != np.uint8 or mask.max() > 1:
        raise ValueError(f"Invalid mask {seq} {method}")
    return mask


def verify_predictions(rows):
    entries = read_csv(OUT / "predictions.csv")
    expected = {(r["id"], m) for r in rows for m in METHODS} | {("real", "ml")}
    if len(entries) != len(expected) or {(r["id"], r["method"]) for r in entries} != expected:
        raise ValueError("Incomplete prediction manifest")
    for entry in entries:
        if sha256(path_for(entry["id"], entry["method"])) != entry["sha256"]:
            raise ValueError(f"Output changed for {entry['id']} {entry['method']}")
    return entries


def run():
    check_files()
    rows = records()
    print(f"Separated {len(rows)} holdout records from 54 development IDs.", flush=True)
    sums = {name: digest for digest, name in (line.split() for line in
            (SYNTH / "SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines())}
    for row in rows:
        path = SYNTH / (row["id"] + ".zip")
        if sha256(path) != sums[path.name]:
            raise ValueError(f"Source archive changed: {path}")
    if sha256(REAL) != "b66df32f5568d058554c94af69cc4d9b733a10983fef49e99e574bbcc03db039":
        raise ValueError("Unexpected real sequence")
    OUT.mkdir(exist_ok=True, parents=True)
    if (OUT / "predictions.csv").exists() and MASKS.exists():
        verify_predictions(rows)
        print("Existing predictions verified, no new inference required.")
        return
    files = []
    for method in METHODS:
        cfg = load_config(ROOT / "configs" / ("selected.json" if method == "ml" else f"{method}.json"))
        inputs = [(r["id"], SYNTH / (r["id"] + ".zip")) for r in rows]
        if method == "ml":
            inputs.append(("real", REAL))
        for seq, source in inputs:
            dest = path_for(seq, method)
            elapsed = predict_file(source, dest, cfg)
            read_mask(seq, method)
            files.append(dict(id=seq, method=method, frames=30, **elapsed, sha256=sha256(dest)))
        print(f"{method}: {len(inputs)} stacks saved", flush=True)
    check_files()
    write_rows(OUT / "predictions.csv", files)
    verify_predictions(rows)
    print(f"{len(files)} output stacks verified. Reference masks were not read.")


if __name__ == "__main__":
    run()
