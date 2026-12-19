"""Display model selection and two earlier failure cases, strictly out of fold."""

import os
from dataset import ROOT, read_csv, read_sequence
from metrics import score
from pixel_model import load_weights
from predict import load_config, segment

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = ROOT / "analysis/development"
INK, MUTED, TEAL, ORANGE = "#102a43", "#456175", "#007669", "#bf511c"


def comparison(rows):
    groups = {m: {r["id"]: float(r["dice"]) for r in rows if r["method"] == m}
              for m in ("a2", "ml")}
    ids = sorted(groups["a2"], key=groups["a2"].get)
    fig = plt.figure(figsize=(12, 5.1))
    fig.text(.045, .89, "Dice по 54 записям разработки", weight="bold", fontsize=18, color=INK)
    fig.text(.045, .81, "Одна пара точек на запись. Нейросеть оценена на записях, исключённых из её обучения.",
             fontsize=11, color=MUTED)
    ax = fig.add_axes([.083, .17, .68, .565])
    positions = np.arange(1, len(ids)+1)
    vals = {m: [group[seq] for seq in ids] for m, group in groups.items()}
    ax.vlines(positions, vals["a2"], vals["ml"], color="#adbdc7", lw=1.3)
    for method, color, name in (("a2", ORANGE, "A2"), ("ml", TEAL, "Нейросеть")):
        ax.scatter(positions, vals[method], color=color, s=24, zorder=4)
        avg = np.mean(vals[method])
        ax.text(56, avg, f"{name}\nСреднее {avg:.4f}".replace(".", ","), fontsize=11,
                color=color, weight="bold", va="center")
    ax.set(xlim=(0, 55), ylim=(.81, .96), xticks=[1, 10, 20, 30, 40, 50, 54])
    ticks = np.arange(.82, .97, .02)
    ax.set_yticks(ticks, [f"{v:.2f}".replace(".", ",") for v in ticks])
    ax.set_xlabel("Порядковый номер после сортировки по Dice метода A2", labelpad=10, color=INK)
    ax.grid(axis="y", color="#dee6ed")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=MUTED)
    fig.savefig(OUT / "comparison.png", dpi=130)
    plt.close(fig)


def examples(rows):
    fig = plt.figure(figsize=(12, 6.65))
    fig.text(.035, .925, "Как методы справились с двумя сложными фрагментами",
             fontsize=17, color=INK, weight="bold")
    fig.text(.035, .863, "Белым показаны пиксели маски. Dice под каждым предсказанием относится к показанному фрагменту.",
             fontsize=10.5, color=MUTED)
    for i, label in enumerate(["Исходный кадр", "Эталон", "A1  ·  Фон", "A2  ·  Области", "Нейросеть"]):
        fig.text(.035+.188*i, .798, label, fontsize=11, weight="bold", color=TEAL if i == 4 else INK)
    cases = [("S0043", 0, np.s_[128:256, 128:256]), ("S0065", 29, np.s_[372:452, 44:124])]
    for row, (seq, frame, crop) in enumerate(cases):
        x, y = read_sequence(seq)
        lo, hi = np.percentile(x[frame], [1, 99.9])
        panels = [x[frame][crop], y[frame][crop]]
        for method in ("a1", "a2", "ml"):
            record = next(r for r in rows if r["id"] == seq and r["method"] == method)
            cfg = load_config(ROOT / f"configs/{method}.json")
            if method == "ml":
                fold = record["fold"]
                cfg["network"] = load_weights(ROOT / f"predictions/ml/folds/exclude_{fold}.npz")
            pred = segment(x, cfg)
            if score(pred, y)["dice"] != float(record["dice"]):
                raise ValueError(f"Prediction differs from validation for {seq} {method}")
            panels.append(pred[frame][crop])
        for col, pixels in enumerate(panels):
            left, bottom = .035+.188*col, .462-.387*row
            ax = fig.add_axes([left, bottom, .176, .3176])
            vmin, vmax = (lo, hi) if col == 0 else (0, 1)
            ax.imshow(pixels, vmin=vmin, vmax=vmax, cmap="gray", interpolation="nearest")
            ax.set_axis_off()
            if col == 0:
                text = f"{seq}  ·  кадр {frame}"
            elif col == 1:
                text = f"{pixels.shape[0]} × {pixels.shape[1]} пикселей"
            else:
                text = f"Dice {score(pixels, panels[1])['dice']:.3f}".replace(".", ",")
            fig.text(left, bottom-.031, text, fontsize=10, color=TEAL if col == 4 else MUTED)
    fig.text(.035, .004, "I. Starodubtsev, M. Abrosimova   ·   filament-synth 0.1   ·   doi.org/10.5281/zenodo.24190760   ·   CC BY 4.0",
             color=MUTED, fontsize=8)
    fig.savefig(OUT / "examples.png", dpi=130, bbox_inches="tight", pad_inches=.2)
    plt.close(fig)


if __name__ == "__main__":
    data = read_csv(OUT / "by_sequence.csv")
    comparison(data)
    examples(data)
