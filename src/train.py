"""Fit the pixel MLP with grouped cross-validation, then refit it on 54 sequences."""

import itertools
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import cv2
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dataset import ROOT, read_sequence
from development import OUT, SEARCH, development_rows, sequence_scores, summarize
from evaluate import write_rows
from pixel_model import features, probability, probability_map
from predict import classify

ML = SEARCH["ml"]
SEED = SEARCH["seed"]


def ml_configs():
    return {f"ml_p{p:g}_a{area}": dict(method="ml", threshold=p, min_area=area,
                                      weights="../weights/filament_mlp.npz")
            for p, area in itertools.product(ML["thresholds"], ML["min_areas"])}


def samples(row):
    """Uniform sample among eligible pixels. No label-based candidate selection."""
    images, truth = read_sequence(row["id"])
    rng = np.random.default_rng(SEED + int(row["id"][1:]))
    x, y = [], []
    for frame in ML["training_frames"]:
        idx, values = features(images[frame])
        if idx.size:
            chosen = rng.choice(idx.size, min(ML["pixels_per_frame"], idx.size), replace=False)
            x.append(values[chosen])
            y.append(truth[frame].ravel()[idx[chosen]])
    return np.concatenate(x), np.concatenate(y)


def fit(training):
    x = np.concatenate([data[0] for data in training])
    y = np.concatenate([data[1] for data in training])
    scaler = StandardScaler()
    normalized = scaler.fit_transform(x)
    model = MLPClassifier(hidden_layer_sizes=tuple(ML["hidden"]), activation="relu",
                          batch_size=1024, solver="adam", learning_rate_init=0.003,
                          alpha=0.0001, random_state=np.random.RandomState(SEED))
    for _ in range(ML["epochs"]):
        model.partial_fit(normalized, y, classes=np.array([0, 1]))
    weights = dict(mean=scaler.mean_.astype(np.float32), scale=scaler.scale_.astype(np.float32))
    for i, (w, bias) in enumerate(zip(model.coefs_, model.intercepts_)):
        weights[f"w{i}"] = w.astype(np.float32)
        weights[f"b{i}"] = bias.astype(np.float32)
    # Check that the small inference-only representation matches scikit-learn.
    ref = model.predict_proba(normalized[::19])[:, 1]
    error = float(np.max(np.abs(probability(x[::19], weights) - ref)))
    if not error < 1e-5:
        raise ValueError(f"Network export differs by {error}")
    # n_iter_ counts just the last partial_fit. The loss curve spans all calls.
    if model.t_ != len(y) * ML["epochs"] or len(model.loss_curve_) != ML["epochs"]:
        raise ValueError("Unexpected number of training iterations")
    return weights, dict(pixels=len(y), positive=int(y.sum()), epochs=len(model.loss_curve_),
                         loss=float(model.loss_), export_max_abs_error=error)


def ml_masks(frame, network):
    probabilities = probability_map(frame, network)
    for name, cfg in ml_configs().items():
        yield name, classify(probabilities, cfg)


def validate(row, weights):
    images, truth = read_sequence(row["id"])
    return sequence_scores(row, (ml_masks(x, weights) for x in images), truth)


def run():
    start = perf_counter()
    OUT.mkdir(exist_ok=True, parents=True)
    rows = development_rows()
    write_rows(OUT / "folds.csv", rows)
    print("Preparing samples from the 54 development records", flush=True)
    results, logs = [], []
    with ThreadPoolExecutor(max_workers=2) as pool:
        data = dict(zip([r["id"] for r in rows], pool.map(samples, rows), strict=True))
        print(f"Prepared samples in {perf_counter()-start:.1f} s", flush=True)
        for fold in range(3):
            train_ids = [r["id"] for r in rows if r["fold"] != fold]
            validation = [r for r in rows if r["fold"] == fold]
            if len(train_ids) != 36 or len(validation) != 18 or set(train_ids) & {r["id"] for r in validation}:
                raise ValueError("Invalid grouped split")
            network, info = fit([data[key] for key in train_ids])
            # Keep each fold's weights locally for honest example images.
            fold_dir = ROOT / "predictions" / "ml" / "folds"
            fold_dir.mkdir(exist_ok=True, parents=True)
            np.savez(fold_dir / f"exclude_{fold}.npz", **network)
            logs.append(dict(excluded_fold=fold, **info))
            print(f"Fold {fold}: {info}", flush=True)
            for scores in pool.map(validate, validation, itertools.repeat(network)):
                results.extend(scores)
            print(f"Validated fold {fold}, elapsed {perf_counter()-start:.1f} s", flush=True)
    summary = summarize(results)
    write_rows(OUT / "ml.csv", results)
    write_rows(OUT / "ml_summary.csv", summary)
    print("Cross-validation:", summary[:3], flush=True)
    network, info = fit(list(data.values()))
    logs.append(dict(excluded_fold="none", **info))
    write_rows(OUT / "training.csv", logs)
    weights_dir = ROOT / "weights"
    weights_dir.mkdir(exist_ok=True)
    np.savez(weights_dir / "filament_mlp.npz", **network)
    print(f"Refit on all 54 sequences: {info}. Total {perf_counter()-start:.1f} s")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        run()
