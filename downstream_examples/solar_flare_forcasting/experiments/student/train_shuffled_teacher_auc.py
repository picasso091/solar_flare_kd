"""train_shuffled_teacher.py again, with the best step and the early stop chosen by validation AUC instead of CSS.
Shuffled targets push the flare probabilities down, so few hours reach 0.5 and CSS falls even while the ranking (AUC)
improves; choosing by CSS kept a barely trained student.
train_student224.py is not changed: this script runs its main() with the lines in CHANGES replaced.
Takes the flags of train_student224.py; results go to experiments/results_224/shuffled_teacher_auc_students/.
"""

import inspect
import sys

import train_student224 as base
from train_shuffled_teacher import ShuffledTeacherDataset

CHANGES = [  # (text in main(), its replacement)
    ('v["css"] > max((h["css"] for', 'v["roc_auc"] > max((h["roc_auc"] for'),                                   # best.pth
    ('stop_early(history[1:], patience, "css")', 'stop_early(history[1:], patience, "roc_auc")'),               # early stop
    ('max(history[1:], key=lambda h: h["css"])', 'max(history[1:], key=lambda h: h["roc_auc"])'),               # best_step
    ("no better validation CSS in", "no better validation AUC in"),                                             # message
]

if __name__ == "__main__":
    code = inspect.getsource(base.main)
    for old, new in CHANGES:
        assert code.count(old) == 1, f"train_student224.py has changed, text not found exactly once: {old}"
        code = code.replace(old, new)
    base.TeacherCacheDataset = ShuffledTeacherDataset
    exec(code, base.__dict__)  # redefines base.main
    sys.argv += ["--kd", "logit_feature", "--prefix", "shuffled_teacher_auc_"]
    base.main()
