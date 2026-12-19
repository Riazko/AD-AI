"""Visual comparisons for the pilot experiment, using saved masks only."""

import os

from compare_pilot import REPORT, masks_for
from dataset import ROOT, REAL, read_sequence
from metrics import score

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile

from plot_a0 import INK, MUTED, TEAL, ORANGE, COLORS, decimal

SOURCE = "I. Starodubtsev, M. Abrosimova   ·   filament-synth 0.1   ·   doi.org/10.5281/zenodo.24190760   ·   CC BY 4.0"


def image_panel(fig, x, top, size, pixels, title, color=INK, scale=(0, 1)):
    height = size * fig.get_figwidth() / fig.get_figheight()
    ax = fig.add_axes([x, top-height, size, height])
    ax.set_axis_off()
    ax.imshow(pixels, interpolation="nearest", cmap="gray", vmin=scale[0], vmax=scale[1])
    ax.set_title(title, fontsize=11, loc="left", weight="bold", color=color, pad=7)
    return ax


def recovery():
    images, truth = read_sequence("S0002")
    f = 24
    image, target = images[f], truth[f]
    a0, a1 = (m[f] for m in masks_for("S0002"))
    fig = plt.figure(figsize=(12, 4.55))
    fig.text(.035, .90, "Коррекция фона убрала большую часть ложных выделений",
             fontsize=16, color=INK, weight="bold")
    fig.text(.035, .822, "S0002   ·   Кадр 24   ·   SNR 6   ·   Проценты показывают долю выделенной площади кадра",
             fontsize=10.4, color=MUTED)
    image_panel(fig, .035, .706, .224, image, "Исходный кадр", scale=np.percentile(image, [1, 99.9]))
    for i, (name, pixels, color) in enumerate((("Эталон", target, INK), ("A0", a0, ORANGE), ("A1", a1, TEAL)), 1):
        image_panel(fig, .035+.235*i, .706, .224, pixels, f"{name}   ·   {decimal(100*pixels.mean(), 2)}%", color)
    fig.text(.035, .042, SOURCE, color=MUTED, fontsize=8.2)
    fig.savefig(REPORT / "recovery.png", dpi=130)
    plt.close(fig)


def limitations():
    fig = plt.figure(figsize=(12, 8.75))
    fig.text(.035, .936, "Ошибки после коррекции фона", fontsize=17, color=INK, weight="bold")
    for x, label, code in ((.035, "Совпадение", 3), (.245, "Ложное выделение", 1), (.515, "Пропуск", 2)):
        fig.text(x, .884, "■", color=COLORS[code]/255, fontsize=15)
        fig.text(x+.024, .885, label, fontsize=10.5, color=INK)
    examples = [
        ("S0065", 29, np.s_[372:452, 44:124], "A1 пропустил центральную линию короткой нити в центре фрагмента"),
        ("S0043", 0, np.s_[128:256, 128:256], "Оба метода выделили светлое пятно между нитями"),
    ]
    for i, (seq, frame, crop, label) in enumerate(examples):
        images, truth = read_sequence(seq)
        image, target = images[frame], truth[frame][crop]
        top = .785 - .407*i
        fig.text(.035, top+.047, f"{seq}   ·   Кадр {frame}   ·   {label}", fontsize=11,
                 color=TEAL, weight="bold")
        image_panel(fig, .035, top, .224, image[crop], "Фрагмент", scale=np.percentile(image, [1, 99.9]))
        image_panel(fig, .270, top, .224, target, "Эталон")
        for j, mask in enumerate(masks_for(seq)):
            pred = mask[frame][crop]
            dice = decimal(score(pred, target)["dice"])
            image_panel(fig, .505+.235*j, top, .224, COLORS[2*target+pred], f"A{j}   ·   Dice фрагмента {dice}")
    fig.text(.035, .018, SOURCE, color=MUTED, fontsize=8.2)
    fig.savefig(REPORT / "limitations.png", dpi=125)
    plt.close(fig)


def real():
    frames = tifffile.imread(REAL)
    masks = masks_for("real")
    scale = np.percentile(frames, [1, 99.9])
    fig = plt.figure(figsize=(12, 9.0))
    fig.text(.035, .945, "Реальная съёмка до и после коррекции фона",
             fontsize=17, weight="bold", color=INK)
    fig.text(.035, .902, "Контуры масок на одних и тех же кадрах. Проценты показывают долю выделенных пикселей. Разметки нет.",
             color=MUTED, fontsize=10.5)
    for row, mask in enumerate(masks):
        for col, frame in enumerate((0, 14, 29)):
            title = f"A{row}   ·   Кадр {frame}   ·   {decimal(100*mask[frame].mean(), 2)}%"
            ax = image_panel(fig, .035+.314*col, .846-.442*row, .296, frames[frame],
                             title, (ORANGE, TEAL)[row], scale)
            ax.contour(mask[frame], levels=[.5], colors=[("#ff9d5a", "#27ecce")[row]], linewidths=.72)
    fig.savefig(REPORT / "real.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    recovery()
    limitations()
    real()
