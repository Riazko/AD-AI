"""Segment grayscale TIFF sequences independently of their annotations."""

import argparse
import io
import json
import math
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
import tifffile

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
DEFAULT_CONFIG = CONFIG_DIR / "a0.json"  # pilot comparison in evaluate.py


def load_config(path=DEFAULT_CONFIG):
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("method") == "ml":
        from pixel_model import load_weights
        if set(config) != {"method", "threshold", "min_area", "weights"}:
            raise ValueError(f"Unknown configuration: {config}")
        if not 0 < config["threshold"] < 1 or type(config["min_area"]) != int or config["min_area"] < 0:
            raise ValueError("Invalid probability threshold or component area")
        return {**config, "network": load_weights(path.parent / config["weights"])}
    fields = {"a0": {"method", "sigma"}, "a1": {"method", "sigma", "background_sigma"},
              "a2": {"method", "sigma", "background_sigma", "threshold_scale", "min_area", "min_span"}}
    if set(config) != fields.get(config.get("method")):
        raise ValueError(f"Unknown configuration: {config}")
    for key in fields[config["method"]] - {"method"}:
        value = config[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be a positive finite number")
    if "background_sigma" in config and config["background_sigma"] <= config["sigma"]:
        raise ValueError("Background smoothing must be broader than noise smoothing")
    return config


def load_images(path):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            # Only read the input TIFF, even if labels are stored next to it.
            files = [p for p in archive.namelist() if Path(p).name.lower() == "stack.tif"]
            if len(files) != 1:
                raise ValueError(f"Expected exactly one stack.tif in {path}")
            source = io.BytesIO(archive.read(files[0]))
    else:
        source = path
    with tifffile.TiffFile(source) as tif:
        series = tif.series[0]
        if not series.axes.endswith("YX") or len(series.shape) not in (2, 3):
            raise ValueError(f"Expected grayscale TIFF, got {series.axes} in {path}")
        return series.asarray()


def blur(frame, sigma):
    size = 2 * math.ceil(3 * sigma) + 1
    return cv2.GaussianBlur(frame, (size, size), sigma, borderType=cv2.BORDER_REFLECT_101)


def correct_background(smooth, sigma):
    """Keep only positive contrast above the locally estimated background."""
    signal = smooth.astype(np.float32)
    background = blur(signal, sigma)
    # Subtract before converting back to uint, avoiding wrap-around of dark pixels.
    residual = np.maximum(signal - background, 0)
    return np.rint(residual).astype(smooth.dtype)


def remove_specks(mask, min_area, min_span):
    """Retain 8-connected regions large enough to resemble annotated lines."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    span = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = (stats[:, cv2.CC_STAT_AREA] >= min_area) & (span >= min_span)
    keep[0] = False
    return np.take(keep.astype(np.uint8), labels)


def otsu_level(signal):
    if signal.min() == signal.max():
        return float(signal.max())
    return cv2.threshold(signal, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0]


def threshold_mask(signal, level, config):
    mask = (signal > level * config.get("threshold_scale", 1.0)).astype(np.uint8)
    if "min_area" in config:
        mask = remove_specks(mask, config["min_area"], config["min_span"])
    return mask


def classify(probabilities, config):
    mask = (probabilities >= config["threshold"]).astype(np.uint8)
    if config["min_area"]:
        return remove_specks(mask, config["min_area"], 1)
    return mask


def segment(images, config):
    """Apply the configured pipeline to each frame of a grayscale stack."""
    if images.ndim not in (2, 3) or images.dtype not in (np.uint8, np.uint16) or not images.size:
        raise ValueError("Expected uint8 or uint16 images with shape (Y,X) or (T,Y,X)")
    frames = images[None] if images.ndim == 2 else images
    masks = np.zeros(frames.shape, dtype=np.uint8)
    for i, frame in enumerate(frames):
        if config["method"] == "ml":
            from pixel_model import probability_map
            masks[i] = classify(probability_map(frame, config["network"]), config)
            continue
        smooth = blur(frame, config["sigma"])
        if "background_sigma" in config:
            smooth = correct_background(smooth, config["background_sigma"])
        masks[i] = threshold_mask(smooth, otsu_level(smooth), config)
    return masks.reshape(images.shape)


def predict_file(path, destination, config):
    """Return segmentation time and total time including input and output."""
    if path.resolve() == destination.resolve():
        raise ValueError("Input and output files must differ")
    start = perf_counter()
    images = load_images(path)
    loaded = perf_counter()
    masks = segment(images, config)
    segmented = perf_counter()
    destination.parent.mkdir(exist_ok=True, parents=True)
    tifffile.imwrite(destination, masks, photometric="minisblack", compression="deflate",
                     metadata={"axes": "TYX" if masks.ndim == 3 else "YX"})
    return {"segment_s": segmented - loaded, "total_s": perf_counter() - start}


def inputs(path):
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(path)
    files = sorted(p for p in path.rglob("*") if p.is_file()
                   and p.suffix.lower() in (".tif", ".tiff", ".zip")
                   and p.stem.lower() not in ("mask", "centerline")
                   and not p.stem.lower().endswith("_mask"))
    if not files:
        raise ValueError(f"No inputs found in {path}")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="TIFF, dataset ZIP, or directory")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "selected.json",
                        help="JSON configuration. Defaults to the selected development model.")
    args = parser.parse_args()
    config = load_config(args.config)
    paths = inputs(args.input.resolve())
    names = [p.parent.name if p.stem.lower() == "stack" else p.stem for p in paths]
    if len(set(map(str.casefold, names))) != len(paths):
        parser.error("Duplicate sequence names. Use separate input directories.")
    for path, name in zip(paths, names):
        destination = args.output / f"{name}_mask.tif"
        times = predict_file(path, destination, config)
        print(f"{path.name} -> {destination.name} ({times['total_s']:.3f} s)")


if __name__ == "__main__":
    main()
