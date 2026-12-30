"""Where do two tested students differ in flare calls? Reads each run's test_predictions.csv (from test_student224.py).

1. Pooled test scores at the 0.5 cut-off: flare calls, CSS, AUC.
2. Matched calls: each model calls "flare" for its own N most flare-like test hours, with N = each model's call
   count at 0.5. If the CSS gap at 0.5 disappears at the same N, the gap comes from how many flares each model calls.
3. Flare calls per year (prob >= 0.5) and the difference A - B, with each year's share of the total difference.

Run from downstream_examples/solar_flare_forcasting:
    /home/rakshyapanta/.conda/envs/suryaenv/bin/python experiments/student/calls_by_year.py <run A folder> <run B folder>
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "teacher_224"))

from teacher224_lora import roc_auc, skill  # the same CSS and AUC code as the test scores

CUTOFF = 0.5


def top_n(probs, n):
    """True for the n most flare-like hours."""
    flare = np.zeros(len(probs), dtype=bool)
    flare[np.argsort(-probs)[:n]] = True
    return flare


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_a", type=Path, help="tested run folder with test_predictions.csv")
    p.add_argument("run_b", type=Path, help="tested run folder with test_predictions.csv")
    args = p.parse_args()

    name_a = f"A {args.run_a.parent.name} {args.run_a.name[-11:]}"
    name_b = f"B {args.run_b.parent.name} {args.run_b.name[-11:]}"
    a = pd.read_csv(args.run_a / "test_predictions.csv")
    b = pd.read_csv(args.run_b / "test_predictions.csv")
    assert (a.timestamp.values == b.timestamp.values).all(), "the two runs must cover the same test hours"
    labels = a.label_max.values
    probs = {name_a: a.prob.values, name_b: b.prob.values}
    calls = {name: int((pr >= CUTOFF).sum()) for name, pr in probs.items()}

    print(f"1. Pooled test scores at cut-off {CUTOFF}")
    for name, pr in probs.items():
        s = skill(labels, pr >= CUTOFF)
        print(f"   {name:45s} calls {calls[name]:6d}   CSS {s['css']:.3f}   AUC {roc_auc(labels, pr):.3f}")

    print("\n2. CSS when both models make the same number of flare calls (each its own top-N hours)")
    for n in calls.values():
        row = "   ".join(f"{name[:1]} {skill(labels, top_n(pr, n))['css']:.3f}" for name, pr in probs.items())
        print(f"   N = {n:6d}:   {row}")

    print(f"\n3. Flare calls per year (prob >= {CUTOFF})")
    year = pd.to_datetime(a.timestamp).dt.year
    table = pd.DataFrame({"flare rate": a.label_max.groupby(year).mean().round(3),
                          "A calls": (a.prob >= CUTOFF).groupby(year).sum(),
                          "B calls": (b.prob >= CUTOFF).groupby(year).sum()})
    table["A - B"] = table["A calls"] - table["B calls"]
    table["share of A - B"] = (table["A - B"] / table["A - B"].sum()).round(2)
    print(table.to_string())
    print(f"   total A - B: {table['A - B'].sum()}")


if __name__ == "__main__":
    main()
