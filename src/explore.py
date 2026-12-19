"""Reproduce the exploratory figures and summaries without reading the holdout."""

import csv
import hashlib
import io
import os
from zipfile import ZipFile

from dataset import ROOT, REAL, SYNTH, load_split, read_csv, read_sequence

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import tifffile

OUTPUT = ROOT / "analysis"
SHAPE = (30, 512, 512)
INK, MUTED, TEAL = "#102a43", "#456175", "#007669"


def check_image(image):
    if image.shape != SHAPE or image.dtype != np.uint16:
        raise ValueError(f"Unexpected TIFF: {image.shape} {image.dtype}")


def check_labels(seq, image, mask, manifest):
    check_image(image)
    if mask.shape != SHAPE or mask.dtype != np.uint8 or mask.max() != 1:
        raise ValueError(f"Invalid mask in {seq}")
    with ZipFile(SYNTH / f"{seq}.zip") as z:
        for name in ("stack.tif", "mask.tif", "centerline.tif"):
            path = f"{seq}/{name}"
            raw = z.read(path)
            if hashlib.sha256(raw).hexdigest() != manifest[path]:
                raise ValueError(f"Invalid content: {path}")
            if name == "centerline.tif":
                line = tifffile.imread(io.BytesIO(raw))
    if line.shape != mask.shape or line.max() != 1 or np.any(line > mask):
        raise ValueError(f"Centerline outside the reference mask: {seq}")
    if not np.all(line.any(axis=(1, 2))):
        raise ValueError(f"Empty centerline frame: {seq}")


def summarize(image, mask=None):
    p1, p50, p999 = np.percentile(image, [1, 50, 99.9])
    summary = dict(min=int(image.min()), p01=p1, median=p50, p99_9=p999, max=int(image.max()))
    if mask is not None:
        obj = mask.astype(bool)
        fraction = mask.mean(axis=(1, 2)) * 100
        summary.update(foreground_pct=round(float(fraction.mean()), 5),
                       frame_min_pct=round(float(fraction.min()), 5),
                       frame_max_pct=round(float(fraction.max()), 5),
                       median_inside=np.median(image[obj]), median_outside=np.median(image[~obj]))
    return summary


def panel_grid(rows, height, title, caption):
    fig = plt.figure(figsize=(12, height), facecolor="white")
    fig.text(.035, 1-.40/height, title, fontsize=18, weight="bold", color=INK)
    fig.text(.035, 1-.68/height, caption, fontsize=10.4, color=MUTED)
    axes = fig.subplots(rows, 3, squeeze=False)
    fig.subplots_adjust(left=.035, right=.965, bottom=.20/height, top=1-1.10/height,
                        wspace=.052, hspace=.135)
    for ax in axes.flat:
        ax.set_axis_off()
    return fig, axes


def show(ax, pixels, lo, hi):
    ax.imshow(pixels, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")


def synthetic_figure(examples):
    fig, grid = panel_grid(
        3, 13,
        "Как выглядят филаменты при разном отношении сигнал/шум",
        "Кадр 0  ·  Плотность 40  ·  Бирюзовая рамка отмечает фрагмент 128 × 128 пикселей. Контур взят из разметки.")
    for i, (row, image, mask) in enumerate(examples):
        left, middle, right = grid[i]
        lo, hi = np.percentile(image, [1, 99.9])
        show(left, image, lo, hi)
        left.add_patch(Rectangle((127.5, 127.5), 128, 128, fill=False, lw=1.2, color="#27ecce"))
        show(middle, mask, 0, 1)
        cut = np.s_[128:256, 128:256]
        show(right, image[cut], lo, hi)
        right.contour(mask[cut], levels=[.5], colors=["#27ecce"], linewidths=1.0)
        for ax, title in zip(grid[i], (f"{row['id']}   ·   SNR {row['snr']}",
                                      "Эталонная маска", "Увеличение с контуром")):
            ax.set_title(title, fontsize=11, loc="left", color=TEAL if ax is left else INK,
                         weight="bold", pad=6)
    fig.savefig(OUTPUT / "synthetic.png", dpi=125)
    plt.close(fig)


def real_figure(image):
    fig, axes = panel_grid(
        1, 4.9, "Реальная съёмка под микроскопом",
        "Одна шкала яркости для всех трёх кадров  ·  Исходное разрешение 512 × 512 пикселей  ·  Эталонной маски нет")
    lo, hi = np.percentile(image, [1, 99.9])
    for ax, frame in zip(axes[0], (0, 14, 29)):
        show(ax, image[frame], lo, hi)
        ax.set_title(f"Кадр {frame}", fontsize=11, loc="left", weight="bold", color=TEAL, pad=6)
    fig.savefig(OUTPUT / "real.png", dpi=125)
    plt.close(fig)


def profile_figure(image, mask):
    """Illustrative cross section selected after inspecting the pilot images."""
    y = 171
    x0, x1 = 132, 238
    cut = np.s_[118:224, x0:x1]
    orange = "#cb510f"
    fig = plt.figure(figsize=(12, 4.9), facecolor="white")
    fig.text(.035, .915, "Яркое пятно между двумя нитями", fontsize=18, weight="bold", color=INK)
    fig.text(.035, .85, "S0043  ·  Кадр 0  ·  Пунктир показывает строку y = 171. Бирюзовым выделена эталонная разметка.",
             fontsize=10.4, color=MUTED)
    left = fig.add_axes([.035, .13, .273, .668])
    left.set_axis_off()
    show(left, image[cut], *np.percentile(image, [1, 99.9]))
    left.contour(mask[cut], levels=[.5], colors=["#27ecce"], linewidths=1.3)
    left.axhline(y-118, color="#ffad61", lw=1.25, ls="--")
    ax = fig.add_axes([.406, .20, .558, .555])
    xs = np.arange(x0, x1)
    profile, marked = image[y, x0:x1], mask[y, x0:x1].astype(bool)
    ax.fill_between(xs, 0, 1500, where=marked, step="mid", color="#caf3e7")
    ax.plot(xs, profile, color=INK, lw=1.65)
    for inside, a, b in ((True, 145, 165), (False, 165, 190), (True, 210, 230)):
        region = (xs >= a) & (xs < b) & (marked == inside)
        i = np.where(region, profile, 0).argmax()
        color = TEAL if inside else orange
        text = f"Нить · {profile[i]}" if inside else f"Пятно · {profile[i]}"
        ax.scatter(xs[i], profile[i], s=40, color=color, zorder=5, edgecolors="white")
        ax.text(xs[i], profile[i]+95, text, ha="center", color=color, weight="bold", fontsize=10)
    ax.set(xlim=(x0, x1-1), ylim=(0, 1500), yticks=range(0, 1501, 300))
    ax.set_xlabel("Координата x, пиксели", labelpad=8, color=INK)
    ax.set_ylabel("Яркость, усл. ед.", labelpad=8, color=INK)
    ax.grid(axis="y", alpha=.35, color="#adc1d1")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5, colors=MUTED)
    fig.text(.035, .046, "I. Starodubtsev, M. Abrosimova  ·  filament-synth 0.1  ·  doi.org/10.5281/zenodo.24190760  ·  CC BY 4.0",
             fontsize=8.2, color=MUTED)
    fig.savefig(OUTPUT / "profile.png", dpi=125)
    plt.close(fig)


def main():
    rows = [r for r in load_split() if r["pilot"] == "1"]
    manifest = {r["path"]: r["sha256"] for r in read_csv(SYNTH / "CONTENTS.csv")}
    OUTPUT.mkdir(exist_ok=True)
    stats, examples = [], []
    for row in rows:
        seq = row["id"]
        image, mask = read_sequence(seq)
        check_labels(seq, image, mask, manifest)
        stats.append(dict(id=seq, density=row["density"], snr=row["snr"], **summarize(image, mask)))
        if row["density"] == "40":
            examples.append((row, image[0].copy(), mask[0].copy()))
        if seq == "S0043":
            profile_figure(image[0], mask[0])
    real = tifffile.imread(REAL)
    check_image(real)
    stats.append(dict(id="real", **summarize(real)))
    with (OUTPUT / "summary.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=stats[0].keys())
        writer.writeheader()
        writer.writerows(stats)
    synthetic_figure(examples)
    real_figure(real)
    print(f"Checked {len(rows)} pilot recordings and one real sequence.")
    print("Mean foreground, %:", np.mean([r["foreground_pct"] for r in stats[:-1]]))


if __name__ == "__main__":
    main()
