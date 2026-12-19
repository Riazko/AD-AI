"""Choose by the unweighted sequence Dice on the development data and record hashes."""

import hashlib
import json
from statistics import mean, median

from dataset import ROOT, read_csv
from development import OUT, classical_configs, development_rows, summarize
from evaluate import write_rows
from metrics import METRICS, from_counts
from train import ml_configs


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def checked_results():
    rows = read_csv(OUT / "classical.csv") + read_csv(OUT / "ml.csv")
    dev = {r["id"]: r for r in development_rows()}
    for r in rows:
        expected = dev[r["id"]]
        if any(str(expected[key]) != r[key] for key in ("fold", "density", "snr")):
            raise ValueError(f"Different splits or conditions for {r['id']}")
        values = from_counts(*(int(r[k]) for k in ("tp", "fp", "fn")))
        if any(float(r[k]) != values[k] for k in METRICS):
            raise ValueError(f"Counts disagree with scores for {r['id']}")
    return rows


def select():
    configs = {**classical_configs(), **ml_configs()}
    rows = checked_results()
    ranking = summarize(rows)
    if {r["variant"] for r in ranking} != set(configs):
        raise ValueError("Incomplete search. Run development.py and train.py first.")
    write_rows(OUT / "ranking.csv", ranking)
    best = {}
    for r in ranking:
        best.setdefault(configs[r["variant"]]["method"], r["variant"])
    for method in ("a2", "ml"):
        save_json(ROOT / f"configs/{method}.json", configs[best[method]])
    winner = ranking[0]["variant"]
    save_json(ROOT / "configs/selected.json", configs[winner])

    records = []
    for method in ("a0", "a1", "a2", "ml"):
        group = [r for r in rows if r["variant"] == best[method]]
        for snr in ("all", "6", "12", "20"):
            chosen = [r for r in group if snr == "all" or r["snr"] == snr]
            avg = {k: mean(float(r[k]) for r in chosen) for k in METRICS}
            values = [float(r["dice"]) for r in chosen]
            records.append(dict(method=method, variant=best[method], snr=snr, n=len(chosen),
                                **avg, median_dice=median(values), min_dice=min(values)))
    write_rows(OUT / "summary.csv", records)
    selected = [dict(method=configs[r["variant"]]["method"], **r) for r in rows
                if r["variant"] in best.values()]
    write_rows(OUT / "by_sequence.csv", sorted(selected, key=lambda r: (r["id"], r["method"])))

    files = ["src/predict.py", "src/pixel_model.py", "src/metrics.py", "requirements.txt",
             "configs/split.csv", "configs/search.json", "configs/selected.json",
             "configs/a0.json", "configs/a1.json", "configs/a2.json", "configs/ml.json",
             "weights/filament_mlp.npz"]
    hashes = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in files}
    save_json(OUT / "frozen.json", dict(criterion="mean sequence Dice on 54 development records",
              selected=winner, variants=best, sha256=hashes))
    for r in records:
        if r["snr"] == "all":
            print(r["variant"], {k: round(r[k], 5) for k in METRICS})
    print("Selected:", winner)


if __name__ == "__main__":
    select()
