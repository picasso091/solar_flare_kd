"""Control for logit_feature KD: does the teacher's knowledge help, or only softer targets?
Each training hour gets the teacher's outputs (logit and feature) of another random hour with the same label.
The targets stay just as soft, but no longer describe the image. If the KD gain disappears, the knowledge was real.
Everything else is train_student224.py, which is not changed: this script only swaps its training dataset.
Takes the flags of train_student224.py; results go to experiments/results_224/shuffled_teacher_students/.
"""

import sys

import numpy as np

import train_student224 as base


class ShuffledTeacherDataset(base.TeacherCacheDataset):
    def __init__(self, data_cfg, teacher_folder):
        super().__init__(data_cfg, teacher_folder)
        rng = np.random.default_rng(0)  # its own generator: student weights and batch order stay those of normal KD
        order = np.arange(len(self.samples))
        for label in (0, 1):
            rows = np.flatnonzero(self.labels == label)
            order[rows] = rng.permutation(rows)
        for column in ("teacher_logit", "feature_row"):  # same order, so logit and feature come from the same hour
            self.samples[column] = self.samples[column].to_numpy()[order]
        print(f"teacher outputs shuffled within each class: {(order != np.arange(len(order))).mean():.1%} of hours changed")


if __name__ == "__main__":
    base.TeacherCacheDataset = ShuffledTeacherDataset
    sys.argv += ["--kd", "logit_feature", "--prefix", "shuffled_teacher_"]
    base.main()
