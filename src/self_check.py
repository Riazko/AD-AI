"""Repeat inference with the frozen CPU model and verify the original results."""

import base64
import io
import json
import sys
import unittest
from datetime import datetime
from statistics import mean
from string import Template
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
import tifffile

from dataset import REAL, ROOT, SYNTH, read_csv
from holdout import OUT, read_mask, records, sha256, verify_predictions
from metrics import METRICS, score
from predict import load_config, load_images, predict_file
from score_holdout import checked_score
from verify_choice import check_files

CHECK = ROOT / "check"
EXAMPLE = "S0049"
REAL_SHA = "b66df32f5568d058554c94af69cc4d9b733a10983fef49e99e574bbcc03db039"


def run_tests():
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(stream=sys.stdout).run(suite)
    if result.testsRun < 18 or not result.wasSuccessful() or result.skipped:
        raise ValueError("Пройдены не все тесты проекта.")
    return result.testsRun


def reproduce(rows):
    sums = {name: digest for digest, name in (line.split() for line in
            (SYNTH / "SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines())}
    cfg = load_config(ROOT / "configs/selected.json")
    sources = [(r["id"], SYNTH / (r["id"] + ".zip")) for r in rows] + [("real", REAL)]
    for n, (seq, source) in enumerate(sources, 1):
        print(f"  {n:2}/{len(sources)}   {seq}", end="  ", flush=True)
        if sha256(source) != (REAL_SHA if seq == "real" else sums[source.name]):
            raise ValueError(f"Изменился исходный файл {source.name}")
        path = CHECK / f"{seq}_mask.tif"
        predict_file(source, path, cfg)
        fresh = tifffile.imread(path)
        if fresh.dtype != np.uint8 or not np.array_equal(fresh, read_mask(seq, "ml")):
            raise ValueError(f"Маска {seq} отличается от результата этапа 5.")
        print(f"{len(fresh)} кадров совпали")


def compare_metrics(actual, previous, label):
    for key, value in actual.items():
        if not np.isclose(value, float(previous[key]), atol=1e-12, rtol=0):
            raise ValueError(f"Не совпала метрика {key} для {label}")


def evaluate(rows):
    # Open reference masks only after the last inference has finished.
    prior = [r for r in read_csv(OUT / "metrics.csv") if r["method"] == "ml"]
    expected = {r["id"]: r for r in prior}
    if len(prior) != len(rows) or set(expected) != {r["id"] for r in rows}:
        raise ValueError("Список записей в metrics.csv отличается от проверочной выборки.")
    results = {}
    for row in rows:
        seq = row["id"]
        with ZipFile(SYNTH / f"{seq}.zip") as archive:
            truth = tifffile.imread(io.BytesIO(archive.read(f"{seq}/mask.tif")))
        fresh = tifffile.imread(CHECK / f"{seq}_mask.tif")
        results[seq] = checked_score(fresh, truth)
        compare_metrics(results[seq], expected[seq], seq)
        if seq == EXAMPLE:
            sample_truth = truth
    averages = {key: mean(r[key] for r in results.values()) for key in METRICS}
    previous, = [r for r in read_csv(OUT / "summary.csv")
                 if r["group"] == "all" and r["method"] == "ml"]
    compare_metrics(dict(n=len(rows), **averages), previous, "среднего по записям")
    return results, averages, sample_truth


def encode(image, ext):
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        raise ValueError("Не удалось подготовить кадр для просмотра.")
    return base64.b64encode(encoded).decode("ascii")


def fmt(value):
    return f"{value:.4f}".replace(".", ",")


def preview(seq, source, truth=None):
    images = load_images(source)
    masks = tifffile.imread(CHECK / f"{seq}_mask.tif")
    low, high = np.percentile(images, [1, 99.9])
    # BGRA for OpenCV. Transparent background, orange FP, purple FN, teal TP.
    colors = np.array([[0, 0, 0, 0], [69, 143, 255, 255], [255, 157, 191, 255],
                       [201, 235, 75, 255]], dtype=np.uint8)
    frames = []
    for i, (image, mask) in enumerate(zip(images, masks, strict=True)):
        gray = np.clip((image.astype(float) - low) * 255 / max(high - low, 1), 0, 255)
        if truth is None:
            layer = 3 * (mask - cv2.erode(mask, np.ones((3, 3), np.uint8)))
            detail = f"Выделено {100 * mask.mean():.2f} % площади".replace(".", ",")
        else:
            layer = 2 * truth[i] + mask
            detail = "Dice кадра " + fmt(score(mask, truth[i])["dice"])
        frames.append([encode(gray.astype(np.uint8), ".jpg"), encode(colors[layer], ".png"), detail])
    return frames


def write_report(tests, results, averages, truth, start):
    previews = {"real": preview("real", REAL),
                "synth": preview(EXAMPLE, SYNTH / f"{EXAMPLE}.zip", truth)}
    table = []
    for seq, values in sorted(results.items(), key=lambda item: item[1]["dice"]):
        cells = "".join(f"<td>{fmt(values[k])}</td>" for k in METRICS)
        table.append(f'<tr><th scope="row">{seq}</th>{cells}</tr>')
    template = Template((ROOT / "src/check_view.html").read_text(encoding="utf-8"))
    html = template.substitute(
        tests=tests, rows="\n".join(table), example=EXAMPLE, previews=json.dumps(previews),
        date=datetime.now().strftime("%d.%m.%Y в %H:%M:%S"), seconds=round(perf_counter() - start),
        **{k: fmt(v) for k, v in averages.items()})
    temp = CHECK / "report.html.part"
    temp.write_text(html, encoding="utf-8")
    temp.replace(CHECK / "report.html")


def main():
    start = perf_counter()
    print("[1/4] Проверяем код, веса, разбиение данных и сохранённые маски.")
    check_files()
    rows = records()
    verify_predictions(rows)
    tests = run_tests()
    print("[2/4] Запускаем нейросеть на процессоре. Обучение не требуется.")
    reproduce(rows)
    print("[3/4] Сверяем полученные маски с разметкой и пересчитываем метрики.")
    results, averages, truth = evaluate(rows)
    print("[4/4] Готовим кадры для просмотра.")
    write_report(tests, results, averages, truth, start)
    print(f"Проверка пройдена. Средний Dice {fmt(averages['dice'])}.")
    print(CHECK / "report.html")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nПроверка остановлена. {exc}", file=sys.stderr)
        print("Новый результат не создан. Проверьте файлы проекта.", file=sys.stderr)
        sys.exit(1)
