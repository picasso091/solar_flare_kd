"""logit_feature KD with flare hours weighted in both distillation terms (logit MSE and feature cosine distance).
Everything else is train_student224.py, which is not changed: this script only swaps its loss function.
    loss = WBCE + beta * (weighted mean of MSE + weighted mean of cosine distance)
Takes the flags of train_student224.py; results go to experiments/results_224/weighted_distill_students/.
"""

import sys

import torch.nn.functional as F

import train_student224 as base

FLARE_WEIGHT = 3.6569  # weight of a flare hour, no-flare = 1; the teacher's own class weight ("half")


def weighted_student_loss(logit, feature, batch, kd, beta, pos_weight):
    wbce = F.binary_cross_entropy_with_logits(logit, batch["label"], pos_weight=pos_weight)
    w = 1 + (FLARE_WEIGHT - 1) * batch["label"]
    w = w / w.sum()  # weights add up to 1, so beta keeps its meaning
    mse = (w * (logit - batch["teacher_logit"]) ** 2).sum()
    cosine = (w * (1 - F.cosine_similarity(feature, batch["teacher_feature"], dim=1))).sum()
    distill = mse + cosine
    return wbce + beta * distill, {"wbce": wbce.item(), "distill": distill.item(),
                                   "distill_logit": mse.item(), "distill_feat": cosine.item()}


if __name__ == "__main__":
    base.student_loss = weighted_student_loss
    sys.argv += ["--kd", "logit_feature", "--prefix", "weighted_distill_"]
    base.main()
