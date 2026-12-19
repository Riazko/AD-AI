"""Split checks and read-only access to the published records."""

import csv
import io
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SYNTH = ROOT / "data" / "synthetic"
REAL = ROOT / "data" / "real" / "motility_assay_sequence_01.tif"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_split():
    rows = read_csv(ROOT / "configs" / "split.csv")
    index = read_csv(SYNTH / "index.csv")
    expected = {f"S{i:04d}" for i in range(1, 73)}
    for table in (rows, index):
        if len(table) != 72 or {r["id"] for r in table} != expected:
            raise ValueError("Missing or repeated sequence ID")
    meta = {r["id"]: r for r in index}
    counts = Counter()
    for r in rows:
        rec = meta[r["id"]]
        if (rec["cell_density"], rec["cell_snr"]) != (r["density"], r["snr"]):
            raise ValueError(f"Incorrect metadata for {r['id']}")
        counts[r["density"], r["snr"], r["split"], r["pilot"]] += 1
    expected_counts = {
        (d, s, split, pilot): n
        for d in ("20", "40", "60") for s in ("6", "12", "20")
        for split, pilot, n in (("dev", "1", 1), ("dev", "0", 5), ("holdout", "0", 2))
    }
    if counts != expected_counts:
        raise ValueError("Invalid split, expected 1 pilot + 5 other dev + 2 holdout per cell")
    return rows


def read_sequence(seq_id):
    """Only for offline analysis. Never pass labels to the prediction function."""
    import tifffile

    with ZipFile(SYNTH / f"{seq_id}.zip") as z:
        stack = tifffile.imread(io.BytesIO(z.read(f"{seq_id}/stack.tif")))
        mask = tifffile.imread(io.BytesIO(z.read(f"{seq_id}/mask.tif")))
    return stack, mask
