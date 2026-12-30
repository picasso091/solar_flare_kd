"""Did distillation help, and which students to test? (distillation-plan.txt, last two questions)
Reads every finished student run in experiments/results_224/students/<model>_<kd>/<run>/results.json.

Table 1: per student, method and beta, the number of runs and the best and mean validation CSS.
    beta 0 runs learn from the labels only: a best CSS at beta > 0 above beta 0 suggests the teacher helped.
    kd "none" is the separate labels-only sweep. A best over more runs is higher by chance alone: compare n too.
Table 2: per student and method, the best run that used the teacher (beta > 0) and the best that did not (beta 0),
    with their folders: the runs to give to test_student224.py. Test columns fill in once test_results.json exists.
The teacher (student.teacher_folder in config_224.yaml) is printed for reference.

Run from downstream_examples/solar_flare_forcasting:
    python experiments/student/compare_students.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path("experiments/results_224/students")


def scores(folder):
    """Validation scores (results.json) and, if tested, test scores (test_results.json) of one run."""
    valid = json.load(open(folder / "results.json"))
    test_file = folder / "test_results.json"
    test = json.load(open(test_file)) if test_file.exists() else {}
    return {**valid, **{f"test_{k}": test.get(k) for k in ("css", "tss", "hss", "roc_auc")}, "folder": str(folder)}


runs = pd.DataFrame([scores(f.parent) for f in sorted(ROOT.glob("*/*/results.json"))])
if runs.empty:
    sys.exit(f"No finished student runs in {ROOT}: train the students first")
pd.set_option("display.width", 250)

# 1. Validation CSS per student, method and beta
print("Validation CSS per beta (beta 0 = labels only)")
print(runs.groupby(["model", "kd", "beta"]).css.agg(n="size", best="max", mean="mean").round(4).to_string())

# 2. Best run with and without the teacher, per student and method
runs["teacher_used"] = runs.beta > 0
best = runs.loc[runs.groupby(["model", "kd", "teacher_used"]).css.idxmax()]
print("\nBest run with (teacher_used True) and without the teacher, chosen on validation CSS")
print(best[["model", "kd", "beta", "learning_rate", "dropout", "decay", "pos_weight", "best_step",
            "roc_auc", "tss", "hss", "css", "test_roc_auc", "test_tss", "test_hss", "test_css"]].to_string(index=False))
print("\nFolders, in the same order:\n" + "\n".join(best.folder))

# 3. The teacher, for reference
teacher = Path(yaml.safe_load(open("config_224.yaml"))["student"]["teacher_folder"])
valid = json.load(open(teacher / "results.json"))
test = json.load(open(teacher / "test_results.json")) if (teacher / "test_results.json").exists() else {}
print(f"\nTeacher {teacher}\n  validation CSS {valid['css']:.4f}, TSS {valid['tss']:.4f}, HSS {valid['hss']:.4f}, "
      f"ROC-AUC {valid['roc_auc']:.4f}" + (f"\n  test CSS {test['css']:.4f}, TSS {test['tss']:.4f}, "
                                           f"HSS {test['hss']:.4f}, ROC-AUC {test['roc_auc']:.4f}" if test else ""))
