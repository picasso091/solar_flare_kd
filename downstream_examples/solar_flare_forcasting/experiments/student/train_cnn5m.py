"""A CNN matched to TinyViT: about 5M weights and a LayerNorm before the heads. Otherwise it is the design of
student224_cnn.py: same layers, 0.83 times the channels. Trained and tested by the unchanged main scripts;
this one only adds the model to them as "cnn5m".

Train (flags of train_student224.py; results in experiments/results_224/size_match_students/cnn5m_<kd>/):
    python experiments/student/train_cnn5m.py --kd none --learning_rate ... --dropout ... --pos_weight half
Test:
    python experiments/student/train_cnn5m.py test <run folder> <run folder> ...
"""

import sys

import torch.nn as nn

import train_student224 as base
from student224_cnn import conv_block


class StudentCNN5M(nn.Module):
    """[B, 13 channels, 2 times, 224, 224] -> flare logit [B, 1] and projected feature [B, 1280]."""

    def __init__(self, in_channels=26, feature_dim=1280, dropout=0.0):
        super().__init__()
        c1, c2, c3, c4 = 53, 106, 212, 424                       # student224_cnn.py: 64, 128, 256, 512
        self.backbone = nn.Sequential(
            conv_block(in_channels, c1), nn.MaxPool2d(2),        # -> 112 x 112
            conv_block(c1, c2), nn.MaxPool2d(2),                 # ->  56 x  56
            conv_block(c2, c3), nn.MaxPool2d(2),                 # ->  28 x  28
            conv_block(c3, c4), nn.MaxPool2d(2),                 # ->  14 x  14
            conv_block(c4, c4), nn.MaxPool2d(2),                 # ->   7 x   7
            conv_block(c4, c4, kernel=3, stride=3, padding=0),   # ->   2 x   2
            nn.Conv2d(c4, c4, kernel_size=2, stride=2),          # ->   1 x   1
            nn.Flatten(),                                        # -> [B, 424]
            nn.LayerNorm(c4),                                    # as in TinyViT, also counted in its backbone
        )
        self.dropout = nn.Dropout(dropout)                       # before both heads
        self.classifier = nn.Linear(c4, 1)                       # flare logit
        self.feature_head = nn.Linear(c4, feature_dim)           # projection to the teacher's CLS size

    def forward(self, ts):
        h = self.dropout(self.backbone(ts.flatten(1, 2)))        # [B, 13, 2, H, W] -> [B, 26, H, W] -> [B, 424]
        return self.classifier(h), self.feature_head(h)


if __name__ == "__main__":
    base.STUDENTS["cnn5m"] = StudentCNN5M
    if sys.argv[1:2] == ["test"]:
        import test_student224
        del sys.argv[1]
        test_student224.main()
    else:
        sys.argv += ["--model", "cnn5m", "--prefix", "size_match_"]
        base.main()
