"""Two flare forecasts that use no images, only the GOES flare record before the forecast time t. No GPU.

persistence: an M or X flare in the past 24 h -> forecast a flare.
logistic:    logistic regression with 3 inputs per past day: any M/X flare, any C/M/X flare, log(1 + cumulative index).
             Number of past days and class weight are chosen by validation CSS at 0.5; test is never used to choose.

The label row of hour h covers the 24 h after h, so the row of t - 24 h describes the past day and is known at t.
If that row is missing, the latest row before it is used.

Saves results.json (validation), test_results.json, valid_predictions.csv and test_predictions.csv, like a student run, in
experiments/results_224/no_image_baselines/persistence/ and .../logistic/. From downstream_examples/solar_flare_forcasting:
    /home/rakshyapanta/.conda/envs/suryaenv/bin/python experiments/student/no_image_baselines.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "teacher_224"))

from teacher224_lora import round4, scores_at  # same scores as the teacher and the students

CUTOFF = 0.5
PAST_DAYS = [1, 2, 3, 7, 14, 27]


def flare_history(times, record, days):
    """3 inputs per past day, for every forecast time: M+ flare (0/1), C+ flare (0/1), log(1 + cumulative index)."""
    inputs = []
    for day in range(1, days + 1):
        row = record.index.searchsorted(times - pd.Timedelta(days=day), side="right") - 1  # latest row at or before t - day
        known = row >= 0  # False only before the record starts
        past = record.iloc[np.maximum(row, 0)]
        goes_class = past.max_goes_class.str[0]
        inputs += [goes_class.isin(["M", "X"]) & known, goes_class.isin(["C", "M", "X"]) & known,
                   np.log1p(past.cumulative_index) * known]
    return np.stack([np.asarray(x, dtype=float) for x in inputs], axis=1)


def fit_logistic(x, y, flare_weight):
    """Weighted logistic regression on standardized inputs; returns a function: inputs -> flare probability."""
    mean, std = x.mean(0), x.std(0) + 1e-9
    scale = lambda a: torch.tensor((a - mean) / std)
    inputs, target = scale(x), torch.tensor(y, dtype=torch.float64)
    weights = torch.zeros(x.shape[1] + 1, dtype=torch.float64, requires_grad=True)  # the last one is the bias
    optimizer = torch.optim.LBFGS([weights], max_iter=500, line_search_fn="strong_wolfe")

    def loss():
        optimizer.zero_grad()
        value = F.binary_cross_entropy_with_logits(inputs @ weights[:-1] + weights[-1], target,
                                                   pos_weight=torch.tensor(flare_weight, dtype=torch.float64))
        value = value + 1e-4 * (weights[:-1] ** 2).sum()
        value.backward()
        return value

    optimizer.step(loss)
    w = weights.detach()
    return lambda a: torch.sigmoid(scale(a) @ w[:-1] + w[-1]).numpy()


def main():
    cfg = yaml.safe_load(open("config_224.yaml"))
    d = cfg["data"]
    read = lambda path: pd.read_csv(path, parse_dates=["timestamp"])
    record = read(Path(d["test_flare_data_path"]).with_name("data.csv")).set_index("timestamp").sort_index()
    data = {"train": read(d["train_flare_data_path"]), "valid": read(d["valid_flare_data_path"]),
            "test": read(d["test_flare_data_path"])}
    times = {s: pd.DatetimeIndex(x.timestamp) for s, x in data.items()}
    labels = {s: x[d["label_column"]].to_numpy() for s, x in data.items()}

    # 1. Persistence: the first input, "M/X flare in the past 24 h", is the forecast
    models = {"persistence": ({}, {s: flare_history(times[s], record, 1)[:, 0] for s in ("valid", "test")})}

    # 2. Logistic regression: fit every setting on train, keep the best validation CSS
    full = float((1 - labels["train"].mean()) / labels["train"].mean())
    best = -1.0
    for days in PAST_DAYS:
        x = {s: flare_history(times[s], record, days) for s in data}
        for name, weight in (("plain", 1.0), ("half", full / 2), ("full", full)):
            predict = fit_logistic(x["train"], labels["train"], weight)
            probs = {s: predict(x[s]) for s in ("valid", "test")}
            css = scores_at(labels["valid"], probs["valid"], CUTOFF)["css"]
            print(f"logistic, past {days:2d} days, class weight {name:5s}: validation CSS {css:.4f}")
            if css > best:
                best, models["logistic"] = css, ({"past_days": days, "pos_weight": name}, probs)

    # 3. Score and save
    table = []
    for name, (settings, probs) in models.items():
        out = Path(cfg["output_folder"]) / "no_image_baselines" / name
        out.mkdir(parents=True, exist_ok=True)
        scores = {}
        for split, file in (("valid", "results.json"), ("test", "test_results.json")):
            scores[split] = round4(scores_at(labels[split], probs[split], CUTOFF))
            if name == "persistence":
                scores[split]["roc_auc"] = None  # a yes/no forecast has no ranking to measure
            json.dump({"model": name, **settings, **scores[split]}, open(out / file, "w"), indent=1)
            flare = probs[split] >= CUTOFF
            data[split][["timestamp", d["label_column"]]].assign(prob=probs[split], flare=flare).to_csv(
                out / f"{split}_predictions.csv", index=False)
        quiet = labels["test"] == 0
        table.append({"model": name, **settings, "valid CSS": scores["valid"]["css"], "test CSS": scores["test"]["css"],
                      "test AUC": scores["test"]["roc_auc"], "flare calls": scores["test"]["forecast"],
                      "false alarms": f"{flare[quiet].mean():.0%}"})
        print(f"saved in {out}")
    print("\n" + pd.DataFrame(table).fillna("-").to_string(index=False))


if __name__ == "__main__":
    main()
