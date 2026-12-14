"""YOLO-Attention detector: P1–P5 backbone, SPFF, C2f, SA, GAM, ECA, and a PANet head.

On the BRISC+GBM training folds (5,253 scans): 97.07% recall and 97.70%
top-1 classification accuracy. Those fold means exclude the 1,313-scan
internal test and the 394-scan SARTAJ test. Disabling attention reduced
classification accuracy to 93.00%. External SARTAJ hold-out: recall 96.4%
and accuracy 96.9% (internal cross-validation 97.6% and 98.1%).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import ECA, GAM, ShuffleAttention
from .blocks import C2f, Conv, SPFF
from .config import NUM_CLASSES
from .losses import _decode_xyxy


class MultiTaskHead(nn.Module):
    """PANet prediction head: objectness, class, and box at one scale."""

    def __init__(self, channels: int, num_classes: int):
        super().__init__()
        self.stem = Conv(channels, channels, 3, 1)
        self.objectness = nn.Conv2d(channels, 1, 1)
        self.classification = nn.Conv2d(channels, num_classes, 1)
        self.box = nn.Conv2d(channels, 4, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.stem(x)
        return {
            "obj": self.objectness(features),
            "cls": self.classification(features),
            "box": self.box(features),
        }


class YOLOAttention(nn.Module):
    """Upstream detector in Section 3.2.

    Backbone strides produce P1–P5. The neck applies Shuffle Attention and GAM,
    C2f fusion, SPFF on the deepest map, ECA, and a PANet multi-task head.
    """

    def __init__(self, in_channels: int = 3, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.num_classes = num_classes
        self.p1 = Conv(in_channels, 64, 3, 2)
        self.p2 = nn.Sequential(Conv(64, 128, 3, 2), C2f(128, 128, repeats=1))
        self.p3 = nn.Sequential(Conv(128, 256, 3, 2), C2f(256, 256, repeats=2))
        self.p4 = nn.Sequential(Conv(256, 512, 3, 2), C2f(512, 512, repeats=2))
        self.p5 = nn.Sequential(Conv(512, 1024, 3, 2), C2f(1024, 1024, repeats=1))
        self.spff = SPFF(1024, kernel=3)
        self.shuffle = ShuffleAttention(1024)
        self.gam = GAM(1024)
        self.fuse_p5 = C2f(2048, 1024, repeats=1)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.fuse_p4 = C2f(1024 + 512, 512, repeats=1)
        self.fuse_p3 = C2f(512 + 256, 256, repeats=1)
        self.down_p3 = Conv(256, 256, 3, 2)
        self.pan_p4 = C2f(256 + 512, 512, repeats=1)
        self.down_p4 = Conv(512, 512, 3, 2)
        self.pan_p5 = C2f(512 + 1024, 1024, repeats=1)
        self.eca_p3 = ECA(256)
        self.eca_p4 = ECA(512)
        self.eca_p5 = ECA(1024)
        self.head_p3 = MultiTaskHead(256, num_classes)
        self.head_p4 = MultiTaskHead(512, num_classes)
        self.head_p5 = MultiTaskHead(1024, num_classes)
        self.mask_head = nn.Sequential(
            Conv(256, 128, 3, 1),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            Conv(128, 64, 3, 1),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            Conv(64, 32, 3, 1),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> dict:
        if x.shape[-2] % 32 or x.shape[-1] % 32:
            raise ValueError("YOLO-Attention expects spatial size divisible by 32")
        scale_p1 = self.p1(x)
        scale_p2 = self.p2(scale_p1)
        scale_p3 = self.p3(scale_p2)
        scale_p4 = self.p4(scale_p3)
        scale_p5 = self.spff(self.p5(scale_p4))
        # Equation (4): Fa = σ(GAM(SA(Fb))), then Equation (5): C2f(Concat(Fb, Fa)).
        attended = torch.sigmoid(self.gam(self.shuffle(scale_p5)))
        fused_p5 = self.fuse_p5(torch.cat((scale_p5, attended), dim=1))
        top_p4 = self.fuse_p4(torch.cat((self.up(fused_p5), scale_p4), dim=1))
        top_p3 = self.fuse_p3(torch.cat((self.up(top_p4), scale_p3), dim=1))
        bottom_p4 = self.pan_p4(torch.cat((self.down_p3(top_p3), top_p4), dim=1))
        bottom_p5 = self.pan_p5(torch.cat((self.down_p4(bottom_p4), fused_p5), dim=1))
        out_p3 = self.eca_p3(top_p3)
        out_p4 = self.eca_p4(bottom_p4)
        out_p5 = self.eca_p5(bottom_p5)
        heads = []
        for features, head, stride in (
            (out_p3, self.head_p3, 8),
            (out_p4, self.head_p4, 16),
            (out_p5, self.head_p5, 32),
        ):
            prediction = head(features)
            prediction["stride"] = stride
            prediction["boxes"] = _decode_xyxy(prediction["box"], stride)
            heads.append(prediction)
        return {
            "pyramid": {"P1": scale_p1, "P2": scale_p2, "P3": scale_p3, "P4": scale_p4, "P5": scale_p5},
            "heads": heads,
            "mask": self.mask_head(out_p3),
        }
