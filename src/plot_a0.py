"""Reproduce the A0 error analysis from the persisted pilot predictions."""

import os

from dataset import REAL, ROOT, load_split, read_csv, read_sequence
from evaluate import write_rows
from metrics import score

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile

REPORT = ROOT / "analysis" / "a0"
MASKS = ROOT / "predictions" / "a0" / "pilot"
INK, MUTED, TEAL, ORANGE = "#102a43", "#456175", "#007669", "#ba450d"
COLORS = np.array([[10, 23, 40], [255, 143, 69], [191, 157, 255], [75, 235, 201]], np.uint8)


def decimal(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


def areas(truth, pred):
    frames = []
    for i, (actual, inferred) in enumerate(zip(truth, pred)):
        frames.append(dict(frame=i, reference_pct=100 * actual.mean(),
                           predicted_pct=100 * inferred.mean(), **score(inferred, actual)))
    write_rows(REPORT / "S0002_frames.csv", frames)
    fig = plt.figure(figsize=(12, 4.7))
    fig.text(.04, .895, "S0002   /   Алгоритм начинает выделять фон", fontsize=18,
             color=INK, weight="bold")
    fig.text(.04, .81, "Доля пикселей, отнесённых к филаментам, за 30 кадров    ·    Плотность 20    ·    SNR 6",
             fontsize=11, color=MUTED)
    ax = fig.add_axes([.09, .18, .77, .55])
    for key, label, color in (("predicted_pct", "A0", ORANGE), ("reference_pct", "Эталон", TEAL)):
        values = [frame[key] for frame in frames]
        ax.plot(range(30), values, color=color, marker="o", markersize=4, linewidth=2)
        ax.text(29.6, values[-1], f"{label}  {decimal(values[-1], 1)}%", va="center",
                color=color, weight="bold", fontsize=11)
    ax.set(xlim=(0, 29.2), ylim=(0, 31), xticks=[0, 5, 10, 15, 20, 25, 29])
    ax.set_yticks(range(0, 31, 5), [f"{i}%" for i in range(0, 31, 5)])
    ax.grid(axis="y", alpha=.55, color="#ccdbe5")
    ax.set_xlabel("Номер кадра", labelpad=8, color=INK)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=MUTED)
    fig.savefig(REPORT / "S0002.png", dpi=125)
    plt.close(fig)


def errors():
    rows = sorted(read_csv(REPORT / "metrics.csv"), key=lambda r: float(r["dice"]))
    if {r["id"] for r in rows} != {r["id"] for r in load_split() if r["pilot"] == "1"}:
        raise ValueError("This figure expects the pilot split")
    examples = [(rows[len(rows)//2]["id"], "Медианная запись", 10, np.s_[:, :]),
                (rows[0]["id"], "Худшая запись", 24, np.s_[:, :]),
                ("S0043", "Фрагмент с ярким пятном", 0, np.s_[128:256, 128:256])]
    fig = plt.figure(figsize=(12, 10.95))
    fig.text(.035, .96, "Что выделяет метод Оцу после сглаживания", fontsize=18,
             weight="bold", color=INK)
    for x, label, code in ((.035, "Совпадение", 3), (.245, "Ложное выделение", 1), (.515, "Пропуск", 2)):
        fig.text(x, .92, "■", color=COLORS[code]/255, fontsize=15)
        fig.text(x+.024, .921, label, fontsize=10.5, color=INK)
    for col, title in enumerate(("Исходный кадр", "Эталон", "Предсказание A0", "Карта ошибок")):
        fig.text(.035+.235*col, .88, title, fontsize=11.5, weight="bold", color=INK)
    for row, (seq, title, frame, crop) in enumerate(examples):
        x, y = read_sequence(seq)
        p = tifffile.imread(MASKS / f"{seq}_mask.tif")
        if seq == "S0002":
            areas(y, p)
        image, mask, pred = (a[frame][crop] for a in (x, y, p))
        value = score(p[frame], y[frame])["dice"]
        top = .842 - row*.276
        fig.text(.035, top, f"{title}   ·   {seq}   ·   кадр {frame}   ·   Dice всего кадра {decimal(value)}",
                 color=TEAL, weight="bold", fontsize=10.5)
        lo, hi = np.percentile(x[frame], [1, 99.9])
        for col, pixels in enumerate((image, mask, pred, COLORS[2*mask + pred])):
            ax = fig.add_axes([.035+.235*col, top-.253, .224, .2455])
            ax.set_axis_off()
            vmin, vmax = (lo, hi) if col == 0 else (0, 1)
            ax.imshow(pixels, interpolation="nearest", cmap="gray", vmin=vmin, vmax=vmax)
    fig.text(.035, .012, "I. Starodubtsev, M. Abrosimova   ·   filament-synth 0.1   ·   doi.org/10.5281/zenodo.24190760   ·   CC BY 4.0",
             color=MUTED, fontsize=8.5)
    fig.savefig(REPORT / "errors.png", dpi=130)
    plt.close(fig)


def real():
    frames = tifffile.imread(REAL)
    masks = tifffile.imread(MASKS / "real_mask.tif")
    fig = plt.figure(figsize=(12, 5))
    fig.text(.035, .905, "A0 на реальной съёмке", fontsize=18, color=INK, weight="bold")
    fig.text(.035, .833, "Бирюзовый контур показывает предсказание. Указана доля выделенных пикселей. Эталонных масок нет.",
             color=MUTED, fontsize=10.5)
    lo, hi = np.percentile(frames, [1, 99.9])
    for col, i in enumerate((0, 14, 29)):
        ax = fig.add_axes([.035+.315*col, .035, .3, .72])
        ax.imshow(frames[i], cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        ax.contour(masks[i], levels=[.5], colors=["#27ecce"], linewidths=.72)
        ax.set_title(f"Кадр {i}   ·   {decimal(100 * masks[i].mean(), 2)}%",
                     loc="left", fontsize=10.5, weight="bold", color=TEAL)
        ax.set_axis_off()
    fig.savefig(REPORT / "real.png", dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    errors()
    real()
