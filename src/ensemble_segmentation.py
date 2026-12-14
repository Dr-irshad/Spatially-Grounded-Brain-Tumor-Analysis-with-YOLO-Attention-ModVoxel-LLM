"""Four-backbone volumetric segmentation ensemble, Section 3.3.

The manuscript volumetric Dice Similarity Coefficient (DSC) is 0.905 with
weights EfficientNet-B3 [0.32], Inception-ResNet [0.28], ResNet [0.22], and
DenseNet [0.18]. That Dice is the 5-fold mean on the 5,253-scan BRISC+GBM
training partition. It is not the 1,313-scan internal test and not SARTAJ.

ResNet-50 and DenseNet-121 are the ImageNet-1k variants used here because
Section 3.3 does not publish a depth suffix. Inception-ResNet is implemented
with residual inception units and factorized 1×7 / 7×1 filters, which is the
design rationale given for that backbone. It is not Inception-v3.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import densenet121, efficientnet_b3, resnet50

from .blocks import Conv
from .config import ENSEMBLE_WEIGHTS


class InceptionResNetA(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.branch0 = Conv(channels, 32, 1, 1)
        self.branch1 = nn.Sequential(Conv(channels, 32, 1, 1), Conv(32, 32, 3, 1))
        self.branch2 = nn.Sequential(
            Conv(channels, 32, 1, 1),
            Conv(32, 48, 3, 1),
            Conv(48, 64, 3, 1),
        )
        self.project = nn.Conv2d(32 + 32 + 64, channels, kernel_size=1, bias=False)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mixed = torch.cat((self.branch0(x), self.branch1(x), self.branch2(x)), dim=1)
        return self.act(x + self.project(mixed))


class InceptionResNetB(nn.Module):
    """Factorized Inception-ResNet-B unit (1×7 and 7×1 convolutions)."""

    def __init__(self, channels: int):
        super().__init__()
        self.branch0 = Conv(channels, 128, 1, 1)
        self.branch1 = nn.Sequential(
            Conv(channels, 128, 1, 1),
            Conv(128, 160, (1, 7), 1),
            Conv(160, 192, (7, 1), 1),
        )
        self.project = nn.Conv2d(128 + 192, channels, kernel_size=1, bias=False)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mixed = torch.cat((self.branch0(x), self.branch1(x)), dim=1)
        return self.act(x + self.project(mixed))


class InceptionResNetBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            Conv(3, 32, 3, 2),
            Conv(32, 64, 3, 1),
            Conv(64, 80, 3, 1),
            Conv(80, 192, 3, 2),
        )
        self.block_a = nn.Sequential(*(InceptionResNetA(192) for _ in range(3)))
        self.reduce = Conv(192, 256, 3, 2)
        self.block_b = InceptionResNetB(256)
        self.out_channels = 256

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block_b(self.reduce(self.block_a(self.stem(x))))


class _TorchvisionBackbone(nn.Module):
    def __init__(self, body: nn.Module, out_channels: int):
        super().__init__()
        self.body = body
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


def _efficientnet(pretrained: bool) -> _TorchvisionBackbone:
    from torchvision.models import EfficientNet_B3_Weights

    weights = EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
    network = efficientnet_b3(weights=weights)
    return _TorchvisionBackbone(network.features, 1536)


def _resnet(pretrained: bool) -> _TorchvisionBackbone:
    from torchvision.models import ResNet50_Weights

    weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    network = resnet50(weights=weights)
    body = nn.Sequential(
        network.conv1,
        network.bn1,
        network.relu,
        network.maxpool,
        network.layer1,
        network.layer2,
        network.layer3,
        network.layer4,
    )
    return _TorchvisionBackbone(body, 2048)


def _densenet(pretrained: bool) -> _TorchvisionBackbone:
    from torchvision.models import DenseNet121_Weights

    weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    network = densenet121(weights=weights)

    class _Features(nn.Module):
        def __init__(self, features: nn.Module):
            super().__init__()
            self.features = features

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.relu(self.features(x), inplace=False)

    return _TorchvisionBackbone(_Features(network.features), 1024)


class SegmentationEnsemble(nn.Module):
    """Fe = sum_k w_k Φ_k(Fr). Published weights yield volumetric DSC 0.905."""

    def __init__(self, pretrained: bool = False):
        super().__init__()
        self.weights = dict(ENSEMBLE_WEIGHTS)
        if abs(sum(self.weights.values()) - 1.0) > 1e-6:
            raise ValueError("ensemble weights must sum to 1")
        self.backbones = nn.ModuleDict(
            {
                "efficientnet_b3": _efficientnet(pretrained),
                "inception_resnet": InceptionResNetBackbone(),
                "resnet": _resnet(pretrained),
                "densenet": _densenet(pretrained),
            }
        )
        self.heads = nn.ModuleDict(
            {
                name: nn.Conv2d(module.out_channels, 1, kernel_size=1)
                for name, module in self.backbones.items()
            }
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        combined = None
        for name, backbone in self.backbones.items():
            logits = self.heads[name](backbone(x))
            logits = F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
            weighted = self.weights[name] * logits
            combined = weighted if combined is None else combined + weighted
        return combined
