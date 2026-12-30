"""Does normalization push a trained student's flare calls up in the active years? No training, labels only for scoring.

1. Feature length: the size of the vector that enters the classifier, per image. Compares the test years with the
   training images. A LayerNorm before the classifier keeps this length nearly constant; without one it can grow.
2. BatchNorm averages: each BatchNorm layer uses means and variances stored during training (2010-2019). They are
   recomputed from 3,366 random images and the test set is scored again, with every weight unchanged:
       from training images: the control, scores should stay close to the trained model's
       from test images:     a large change here, but not in the control, points to the stored averages
   Compare the two students: if both change by a similar amount, the averages do not explain their difference.
   This uses test images, so it is a diagnostic only: never report these scores or pick a model with them.

Within-year CSS: the mean of the 2021, 2022, 2023 and 2024 CSS. Saves norm_check.csv (feature length and logit per
image) into each run folder.

Run from downstream_examples/solar_flare_forcasting:
    CUDA_VISIBLE_DEVICES=0 /home/rakshyapanta/.conda/envs/suryaenv/bin/python experiments/student/norm_check.py <run folder> ...
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "teacher_224"))

from teacher224_lora import Flare224Dataset, roc_auc, skill
from train_student224 import build_student

N_IMAGES = 3366  # size of both random image sets (the validation set's size, as for the teacher's train subset)


def lengths_and_logits(model, loader):
    """Length of the classifier's input vector and the flare logit, for every image."""
    lengths, logits = [], []
    hook = model.classifier.register_forward_pre_hook(lambda _, args: lengths.append(args[0].norm(dim=1).cpu()))
    model.eval()
    with torch.no_grad():
        for batch in loader:
            logits.append(model(batch["ts"].cuda())[0].squeeze(1).cpu())
    hook.remove()
    return torch.cat(lengths).numpy(), torch.cat(logits).numpy()


def recompute_batchnorm(model, loader):
    """Replace every BatchNorm layer's stored mean and variance by the average over the loader's batches."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None  # plain average over batches
            m.train()
    with torch.no_grad():
        for batch in loader:
            model(batch["ts"].cuda())
    model.eval()


def test_scores(labels, years, logits, cutoff):
    flare = torch.sigmoid(torch.from_numpy(logits)).numpy() >= cutoff
    within = np.mean([skill(labels[years == y], flare[years == y])["css"] for y in range(2021, 2025)])
    return {"pooled CSS": skill(labels, flare)["css"], "within-year CSS": within, "AUC": roc_auc(labels, logits),
            "calls": int(flare.sum()), **{f"calls {y}": int(flare[years == y].sum()) for y in range(2020, 2025)}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path, help="student run folders with best.pth and results.json")
    folders = p.parse_args().folders
    d = yaml.safe_load(open("config_224.yaml"))["data"]

    train = Flare224Dataset(d, d["train_flare_data_path"])
    test = Flare224Dataset(d, d["test_flare_data_path"])
    rng = np.random.default_rng(0)
    train_rows = rng.choice(len(train), N_IMAGES, replace=False)  # random order, so every batch mixes the years
    test_rows = rng.choice(len(test), N_IMAGES, replace=False)
    make_loader = lambda dataset, **kw: DataLoader(dataset, batch_size=d["batch_size"], num_workers=d["num_data_workers"], **kw)
    train_loader, test_loader = make_loader(Subset(train, train_rows)), make_loader(test)
    years = pd.to_datetime(test.samples.timestamp).dt.year.to_numpy()

    for folder in folders:
        valid = json.load(open(folder / "results.json"))
        model = build_student(valid["model"], valid.get("head_norm")).cuda()
        load_best = lambda: model.load_state_dict(torch.load(folder / "best.pth", map_location="cuda"))
        load_best()
        print(f"\n=== {folder.parent.name} {folder.name}")

        # 1. Feature length
        train_len, train_logit = lengths_and_logits(model, train_loader)
        test_len, test_logit = lengths_and_logits(model, test_loader)
        rows = pd.concat([
            pd.DataFrame({"period": "train", "timestamp": train.samples.timestamp.to_numpy()[train_rows],
                          "label": train.labels[train_rows], "length": train_len, "logit": train_logit}),
            pd.DataFrame({"period": years.astype(str), "timestamp": test.samples.timestamp.to_numpy(),
                          "label": test.labels, "length": test_len, "logit": test_logit})])
        rows.to_csv(folder / "norm_check.csv", index=False)
        high = np.quantile(train_len, 0.99)
        groups, quiet = rows.groupby("period", sort=False), rows[rows.label == 0].groupby("period", sort=False)
        print("1. Feature length (train = 3,366 random training images)")
        print(pd.DataFrame({"images": groups.size(), "flare rate": groups.label.mean(),
                            "median length": groups.length.median(),
                            "median length, no-flare": quiet.length.median(),
                            "share above train 99%": groups.length.agg(lambda x: (x > high).mean()),
                            "mean logit, no-flare": quiet.logit.mean()}).round(3).to_string())
        print(f"   test correlation of length and logit: {np.corrcoef(test_len, test_logit)[0, 1]:.3f}")

        # 2. BatchNorm averages
        table = {"as trained": test_scores(test.labels, years, test_logit, valid["threshold"])}
        for name, dataset, chosen in (("from training images", train, train_rows), ("from test images", test, test_rows)):
            load_best()
            recompute_batchnorm(model, make_loader(Subset(dataset, chosen), drop_last=True))
            table[name] = test_scores(test.labels, years, lengths_and_logits(model, test_loader)[1], valid["threshold"])
        print("2. Test scores with the BatchNorm averages")
        print(pd.DataFrame(table).T.astype({k: int for k in table["as trained"] if k.startswith("calls")})
              .round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
