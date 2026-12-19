"""Plot the saved independent results without fitting or running a predictor."""

import os
from statistics import median, mean

from dataset import ROOT, REAL, read_csv, read_sequence
from holdout import OUT, read_mask, records, verify_predictions

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import tifffile

INK, MUTED, TEAL, ORANGE = "#102a43", "#456175", "#007669", "#b64916"
COLORS = np.array([[10, 23, 40], [255, 143, 69], [191, 157, 255], [75, 235, 201]], np.uint8)
SYNTH_SOURCE = "I. Starodubtsev, M. Abrosimova   ·   filament-synth 0.1   ·   doi.org/10.5281/zenodo.24190760   ·   CC BY 4.0"


def fmt(number, digits=3):
    return f"{number:.{digits}f}".replace(".", ",")


def comparison():
    rows = sorted(read_csv(OUT / "paired.csv"), key=lambda r: (int(r["snr"]), r["id"]))
    x = np.arange(len(rows))
    fig = plt.figure(figsize=(12, 5.25))
    fig.text(.04, .905, "Сравнение на 18 отложенных записях", color=INK, fontsize=18, weight="bold")
    fig.text(.04, .826, "Каждый отрезок соединяет значения Dice двух методов для одной записи. Чем выше точка, тем лучше.",
             color=MUTED, fontsize=10.5)
    ax = fig.add_axes([.085, .18, .735, .515])
    a2, ml = [[float(r[k]) for r in rows] for k in ("a2", "ml")]
    for i, snr in enumerate((6, 12, 20)):
        ax.text(2.5+i*6, .957, f"SNR {snr}", color=MUTED, ha="center", fontsize=11, weight="bold")
        if i < 2:
            ax.axvline(5.5+6*i, color="#adbdc7", lw=.8)
    ax.vlines(x, a2, ml, color="#94a9b8", lw=1.6)
    for values, color, label in ((ml, TEAL, "Нейросеть"), (a2, ORANGE, "A2")):
        ax.scatter(x, values, color=color, edgecolors="white", linewidths=.8, s=60, zorder=4)
        ax.text(18, mean(values), f"{label}\nСреднее {fmt(mean(values),4)}", va="center",
                color=color, fontsize=11, weight="bold")
    ticks = np.arange(.82, .96, .02)
    ax.set_yticks(ticks, [fmt(v, 2) for v in ticks])
    ax.set_xticks(x, [r["id"] for r in rows], rotation=40, ha="right")
    ax.set(xlim=(-.5, 17.5), ylim=(.82, .95))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=9.5)
    ax.grid(axis="y", color="#dee6ed")
    fig.savefig(OUT / "comparison.png", dpi=130)
    plt.close(fig)


def panel(fig, left, top, width, pixels, limits=(0, 1)):
    height = width * fig.get_figwidth() / fig.get_figheight()
    ax = fig.add_axes([left, top-height, width, height])
    ax.set_axis_off()
    ax.imshow(pixels, cmap="gray", vmin=limits[0], vmax=limits[1], interpolation="nearest")
    return ax


def examples():
    ranking = sorted(read_csv(OUT / "paired.csv"), key=lambda r: float(r["ml"]))
    frames = read_csv(OUT / "ml_frames.csv")
    fig = plt.figure(figsize=(12, 8.4))
    fig.text(.035, .935, "Где нейросеть ошибается", color=INK, fontsize=18, weight="bold")
    for x, label, code in ((.035, "Совпадение", 3), (.245, "Лишнее выделение", 1), (.515, "Пропуск", 2)):
        fig.text(x, .882, "■", color=COLORS[code]/255, fontsize=15)
        fig.text(x+.024, .883, label, fontsize=10.5, color=INK)
    for col, label in enumerate(("Исходный кадр", "Эталон", "Нейросеть", "Карта ошибок")):
        fig.text(.035+.235*col, .83, label, color=INK, weight="bold", fontsize=11.5)
    for row, (record, caption) in enumerate(((ranking[8], "Типичный пример"),
                                            (ranking[0], "Самая трудная запись"))):
        seq = record["id"]
        available = [r for r in frames if r["id"] == seq]
        mid = median(float(r["dice"]) for r in available)
        chosen = min(available, key=lambda r: abs(float(r["dice"])-mid) if row == 0 else float(r["dice"]))
        k = int(chosen["frame"])
        images, truth = read_sequence(seq)
        image, target, pred = images[k], truth[k], read_mask(seq, "ml")[k]
        top = .773-.384*row
        fig.text(.035, top+.015, f"{caption}   ·   {seq}   ·   кадр {k}   ·   Dice кадра {fmt(float(chosen['dice']))}"
                 f"   ·   Dice записи {fmt(float(record['ml']))}", color=TEAL, fontsize=10.5, weight="bold")
        for col, pixels in enumerate((image, target, pred, COLORS[2*target+pred])):
            panel(fig, .035+.235*col, top, .224, pixels,
                  np.percentile(image, [1, 99.9]) if col == 0 else (0, 1))
    fig.text(.035, .022, SYNTH_SOURCE, color=MUTED, fontsize=8.5)
    fig.savefig(OUT / "errors.png", dpi=130)
    plt.close(fig)


def short_example():
    seq, k = "S0049", 7
    images, truth = read_sequence(seq)
    crop = np.s_[390:486, 328:424]
    data = [images[k][crop], truth[k][crop]] + [read_mask(seq, m)[k][crop] for m in ("a2", "ml")]
    fig = plt.figure(figsize=(12, 4.6))
    fig.text(.035, .892, "Короткая нить, которую пропустила нейросеть", color=INK, fontsize=17, weight="bold")
    fig.text(.035, .808, "S0049   ·   Кадр 7   ·   Рамка отмечает одну и ту же область на всех четырёх фрагментах.",
             fontsize=10.5, color=MUTED)
    for i, (label, pixels) in enumerate(zip(("Исходный фрагмент", "Эталон", "Метод A2", "Нейросеть"), data)):
        ax = panel(fig, .035+.235*i, .692, .224, pixels,
                   np.percentile(images[k], [1, 99.9]) if i == 0 else (0, 1))
        ax.set_title(label, fontsize=11, weight="bold", loc="left", color=INK, pad=6)
        ax.add_patch(Rectangle((36.5, 39.5), 23, 17, lw=1.6, fill=False, edgecolor="#ffaa4b"))
    fig.text(.035, .036, SYNTH_SOURCE, color=MUTED, fontsize=8.5)
    fig.savefig(OUT / "short.png", dpi=130)
    plt.close(fig)


def real():
    images = tifffile.imread(REAL)
    masks = read_mask("real", "ml")
    limits = np.percentile(images, [1, 99.9])
    fig = plt.figure(figsize=(12, 9.15))
    fig.text(.035, .942, "Реальная съёмка под микроскопом", fontsize=18, weight="bold", color=INK)
    fig.text(.035, .895, "Сверху исходные кадры, снизу те же кадры с контурами нейросети. Эталонной разметки нет.",
             fontsize=11, color=MUTED)
    for col, frame in enumerate((0, 14, 29)):
        for row in range(2):
            ax = panel(fig, .035+.315*col, .837-.404*row, .3, images[frame], limits)
            if row:
                ax.contour(masks[frame], levels=[.5], colors=["#38f4cb"], linewidths=.83)
            else:
                ax.set_title(f"Кадр {frame}", color=TEAL, weight="bold", loc="left", fontsize=11)
    fig.text(.035, .011, "I. Starodubtsev и соавт.   ·   doi.org/10.5281/zenodo.21991618   ·   CC BY 4.0",
             color=MUTED, fontsize=8.5)
    fig.savefig(OUT / "real.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    verify_predictions(records())
    comparison()
    examples()
    short_example()
    real()
