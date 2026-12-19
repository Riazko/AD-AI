"""Image features and inference for the pixel classifier. No training dependencies."""

import cv2
import numpy as np


def gaussian(frame, sigma):
    return cv2.GaussianBlur(frame, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)


def features(frame):
    """Return candidate flat indices and their rotation-invariant image features."""
    image = frame.astype(np.float32)
    # Estimate noise from local differences. Slow illumination changes mostly cancel.
    sample = image[::3]
    noise = max(float(np.median(np.abs(np.diff(sample, axis=1)))) * 1.048, 1.0) if image.shape[1] > 1 else 1.0
    fine = gaussian(image, 1.0)
    medium = gaussian(image, 1.7)
    coarse = gaussian(image, 3.2)
    background = cv2.blur(coarse, (33, 33))
    contrast = (fine - background) / noise
    neighborhood = cv2.dilate(contrast, np.ones((5, 5), np.uint8))
    idx = np.flatnonzero((neighborhood > 1.05) & (contrast > -0.3))
    if not idx.size:
        return idx, None

    def pick(array):
        return array.ravel()[idx]

    local = pick(contrast)
    peak = pick(cv2.dilate(contrast, np.ones((9, 9), np.uint8)))
    columns = [local, pick(medium - background) / noise, pick(coarse - background) / noise,
               peak, local / peak]

    # Gradient and principal curvatures at two scales distinguish thin ridges,
    # isolated dots and diffuse bright regions without fixing a direction.
    for scale, smoothed in ((1.7, medium), (3.2, coarse)):
        signal = (smoothed - background) / noise
        dx = cv2.Sobel(signal, cv2.CV_32F, 1, 0, scale=scale / 8)
        dy = cv2.Sobel(signal, cv2.CV_32F, 0, 1, scale=scale / 8)
        xx = pick(cv2.Sobel(signal, cv2.CV_32F, 2, 0, scale=scale**2 / 4))
        yy = pick(cv2.Sobel(signal, cv2.CV_32F, 0, 2, scale=scale**2 / 4))
        xy = pick(cv2.Sobel(signal, cv2.CV_32F, 1, 1, scale=scale**2 / 4))
        gradient = np.hypot(pick(dx), pick(dy))
        gap = np.hypot(xx - yy, 2 * xy)
        low, high = (xx + yy - gap) / 2, (xx + yy + gap) / 2
        columns.extend([gradient, low, high, gradient / peak, low / peak, high / peak])
        if scale == 1.7:
            # Eigenvalue contrast of the local structure tensor.
            a, b, c = [pick(cv2.blur(v, (13, 13))) for v in (dx*dx, dy*dy, dx*dy)]
            columns.extend([np.hypot(a-b, 2*c) / (a+b+1e-5), np.sqrt(a+b) / peak])
    return idx, np.arcsinh(np.column_stack(columns))


def load_weights(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def probability(x, weights):
    """The exported scikit-learn network has two ReLU layers and a sigmoid."""
    hidden = (x - weights["mean"]) / weights["scale"]
    for i in range(3):
        hidden = hidden @ weights[f"w{i}"] + weights[f"b{i}"]
        if i < 2:
            np.maximum(hidden, 0, out=hidden)
    return 1 / (1 + np.exp(-np.clip(hidden.ravel(), -60, 60)))


def probability_map(frame, weights):
    idx, x = features(frame)
    prob = np.zeros(frame.shape, np.float32)
    if idx.size:
        prob.ravel()[idx] = probability(x, weights)
    return prob
