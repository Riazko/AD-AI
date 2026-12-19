"""Verify the selected files and reproduce one result with only inference inputs."""

import hashlib
import json
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import tifffile

from dataset import REAL, ROOT
from predict import load_config, segment


def check_files():
    selection = json.loads((ROOT / "analysis/development/frozen.json").read_text(encoding="utf-8"))
    for filename, digest in selection["sha256"].items():
        if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed since selection: {filename}")
    print(f"Selected {selection['selected']}, {len(selection['sha256'])} matching SHA-256 checksums.")


def check_inference():
    with TemporaryDirectory() as temp:
        directory = Path(temp)
        for name in ("src/predict.py", "src/pixel_model.py", "configs/selected.json",
                     "weights/filament_mlp.npz"):
            (directory / name).parent.mkdir(exist_ok=True)
            shutil.copyfile(ROOT / name, directory / name)
        shutil.copyfile(REAL, directory / "input.tif")
        subprocess.run([sys.executable, "src/predict.py", "--input", "input.tif",
                        "--output", "result"], cwd=directory, check=True)
        actual = tifffile.imread(directory / "result/input_mask.tif")
        frames = tifffile.imread(REAL)
        expected = segment(frames, load_config(ROOT / "configs/selected.json"))
        if actual.dtype != np.uint8 or actual.shape != frames.shape or set(np.unique(actual)) != {0, 1}:
            raise ValueError("Unexpected mask format")
        np.testing.assert_array_equal(actual, expected)
        print(f"Matched all {len(actual)} frames in an isolated folder without labels.")


if __name__ == "__main__":
    check_files()
    if "--files-only" not in sys.argv:
        check_inference()
