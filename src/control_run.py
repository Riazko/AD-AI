"""Local Windows helper for new, unlabelled images. Do not select or train a model."""

import argparse
import csv
import hashlib
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import tifffile

from dataset import ROOT
from predict import inputs, load_images
from verify_choice import check_files


def preview(path, frame, mask):
    """Write a separate first-frame preview. Never alter the predicted TIFF."""
    lo, hi = np.percentile(frame, [1, 99.9])
    gray = np.clip((frame.astype(float) - lo) * 255 / max(hi - lo, 1), 0, 255).astype(np.uint8)
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    edge = mask - cv2.erode(mask, np.ones((3, 3), np.uint8))
    overlay[edge > 0] = (201, 235, 75)
    ok, png = cv2.imencode(".png", np.hstack((cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), overlay)))
    if not ok:
        raise ValueError("Не удалось создать изображение для просмотра.")
    path.write_bytes(png.tobytes())


def check_one(source, dest, preview_dir):
    images = load_images(source)
    masks = tifffile.imread(dest)
    if images.shape != masks.shape or masks.dtype != np.uint8 or masks.max() > 1:
        raise ValueError(f"Проверьте размер, тип и значения маски {dest.name}")
    first = 0 if images.ndim == 3 else Ellipsis
    preview(preview_dir / (dest.stem + ".png"), images[first], masks[first])
    share = float(masks.mean())
    if share in (0, 1):
        print(f"Внимание! Вся маска {dest.name} состоит из {int(share)}. Проверьте источник.")
    with dest.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return [dest.name, len(images) if images.ndim == 3 else 1, *images.shape[-2:],
            f"{100 * share:.6f}", digest]


def predict_batch(inbox, base):
    check_files()
    files = inputs(inbox)
    pairs = {}
    for source in files:
        if source.suffix.lower() == ".zip":
            with ZipFile(source) as archive:
                stacks = [p for p in archive.namelist() if Path(p).name.lower() == "stack.tif"]
                if len(stacks) != 1:
                    raise ValueError(f"{source.name} должен содержать один stack.tif. "
                                     "Общий архив распакуйте в input, сам архив оставьте вне input.")
        name = source.parent.name if source.stem.lower() == "stack" else source.stem
        filename = f"{name}_mask.tif"
        if filename.casefold() in pairs:
            raise ValueError(f"Совпали имена выходов {filename}. Проверьте дубликаты в input.")
        pairs[filename.casefold()] = (source, filename)
    run = base / "results" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    masks, pictures = run / "masks", run / "preview"
    run.mkdir(parents=True, exist_ok=False)
    print(f"Входных записей — {len(files)}. Запуск сохранённой модели на CPU.")
    subprocess.run([sys.executable, "-B", "-X", "utf8", "-u", str(ROOT / "src/predict.py"),
                    "--input", str(inbox), "--output", str(masks)], cwd=ROOT, check=True)
    if {p.name.casefold() for p in masks.iterdir()} != set(pairs) or files != inputs(inbox):
        raise ValueError("Изменился список входов или отсутствуют выходные файлы.")
    pictures.mkdir()
    rows = [check_one(source, masks / name, pictures) for source, name in pairs.values()]
    check_files()
    with (run / "checked.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mask", "frames", "height", "width", "foreground_pct", "sha256"])
        writer.writerows(rows)
    print(f"Проверено файлов — {len(rows)}, кадров — {sum(r[1] for r in rows)}.")
    print("Размеры, тип и значения масок проверены. Для Dice нужна разметка организатора.")
    print("Сверьте число записей, формат и названия с техническим приложением.")
    print(run)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--base", type=Path, default=Path.home() / "FilamentChallenge")
    args = parser.parse_args()
    base = args.base.resolve()
    inbox = base / "input"
    inbox.mkdir(parents=True, exist_ok=True)
    if any(p.is_file() for p in inbox.rglob("*")):
        folder = predict_batch(inbox, base)
    else:
        print(f"Положите сюда входные TIFF или ZIP с одним stack.tif и повторите запуск.\n{inbox}")
        folder = inbox
    if not args.no_open and os.name == "nt":
        try:
            os.startfile(str(folder))
        except OSError:
            print(f"Откройте папку вручную — {folder}")
            input("Нажмите Enter, чтобы закрыть окно.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Обработка остановлена. {exc}", file=sys.stderr)
        print("Папку запуска без checked.csv не используйте для сдачи.", file=sys.stderr)
        sys.exit(1)
