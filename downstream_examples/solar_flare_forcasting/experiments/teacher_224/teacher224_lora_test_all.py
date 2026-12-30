"""Test-set predictions of every finetuned teacher trial in a sweep folder.

Same steps as teacher224_lora_test.py, looped over each trial folder that has best.pth.
Run from downstream_examples/solar_flare_forcasting:
    CUDA_VISIBLE_DEVICES=0 conda run -n suryaenv --no-capture-output python experiments/teacher_224/teacher224_lora_test_all.py \
        --sweep sweep_correct_css
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from teacher224_lora import Flare224Dataset, add_lora, load_teacher_224, predict, round4, scores_at


def main():
    cfg = yaml.safe_load(open("config_224.yaml"))
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", default="sweep_correct_css", help="results subfolder with one folder per trial")
    d = cfg["data"]
    sweep = Path(cfg["output_folder"]) / parser.parse_args().sweep
    trials = sorted(p.parent for p in sweep.glob("*/best.pth"))
    print(f"{len(trials)} trials with best.pth in {sweep}")

    # 1. Test data, once for all trials
    test = Flare224Dataset(d, d["test_flare_data_path"])
    loader = DataLoader(test, batch_size=d["batch_size"], num_workers=d["num_data_workers"])

    # 2. The model, built once: teacher at 224 + LoRA. Each trial's best.pth then replaces all its weights
    model = add_lora(load_teacher_224(cfg), cfg).cuda()

    rows = []
    for i, out in enumerate(trials, 1):
        model.load_state_dict(torch.load(out / "best.pth", map_location="cpu"))

        # 3. Predict, and call a flare when the probability reaches the trial's validation cut-off
        valid = json.load(open(out / "results.json"))
        threshold = valid["threshold"]
        probs = predict(model, loader)
        flare = probs >= threshold

        # 4. Test scores at that cut-off: ROC-AUC, TSS, HSS, CSS, F1 and precision
        result = round4(scores_at(test.labels, probs, threshold))
        print(f"[{i}/{len(trials)}] {out.name}: {result}", flush=True)
        rows.append({"trial": out.name, "valid_css": valid["css"], **result})

        # 5. Save test_results.json and test_predictions.csv in the trial folder
        json.dump(result, open(out / "test_results.json", "w"), indent=1)
        test.samples.assign(prob=probs, flare=flare)[["timestamp", d["label_column"], "prob", "flare"]].to_csv(
            out / "test_predictions.csv", index=False)

    # 6. All trials in one table, in folder order
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
