"""Best validation cut-off per model, then test at that cut-off. No GPU: reads the saved predictions.

For each run folder (student or teacher) with valid_predictions.csv and test_predictions.csv:
  1. try cut-offs 0.01, 0.02, ..., 0.99 on validation and keep the one with the highest CSS
  2. score test at 0.5 (the cut-off used so far) and at that validation cut-off
The cut-off is chosen on validation only; test is never used to choose it.


check which threshold gives best val css and test using that thresholdinstead of using fixed 0.5.Results show that the best threshold is around 0.5 for all student models.
From downstream_examples/solar_flare_forcasting:
    /home/rakshyapanta/.conda/envs/suryaenv/bin/python experiments/student/best_val_threshold.py <run folder> [<run folder> ...]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "teacher_224"))

from teacher224_lora import scores_at  # same CSS, TSS and HSS as training and testing

CUTOFFS = np.round(np.arange(0.01, 1.0, 0.01), 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path, help="run folders with valid_predictions.csv and test_predictions.csv")
    folders = p.parse_args().folders
    label = yaml.safe_load(open("config_224.yaml"))["data"]["label_column"]

    rows = []
    for folder in folders:
        valid = pd.read_csv(folder / "valid_predictions.csv")
        test = pd.read_csv(folder / "test_predictions.csv")
        y_valid, p_valid = valid[label].to_numpy(), valid.prob.to_numpy()
        y_test, p_test = test[label].to_numpy(), test.prob.to_numpy()

        # 1. the cut-off with the highest validation CSS (ties: the lowest such cut-off)
        valid_css = [scores_at(y_valid, p_valid, c)["css"] for c in CUTOFFS]
        best = CUTOFFS[int(np.argmax(valid_css))]

        # 2. test at 0.5 and at the validation cut-off
        test_05, test_best = scores_at(y_test, p_test, 0.5), scores_at(y_test, p_test, best)
        rows.append({"run": folder.name[-11:], "val_cutoff": best,
                     "val_css@0.5": scores_at(y_valid, p_valid, 0.5)["css"], "val_css@cutoff": max(valid_css),
                     "test_css@0.5": test_05["css"], "test_css@cutoff": test_best["css"],
                     "test_tss@cutoff": test_best["tss"], "test_hss@cutoff": test_best["hss"],
                     "test_calls@0.5": test_05["forecast"], "test_calls@cutoff": test_best["forecast"]})

    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
