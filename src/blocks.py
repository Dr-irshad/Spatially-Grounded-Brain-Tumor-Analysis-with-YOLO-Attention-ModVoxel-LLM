"""Convolutional units used by the YOLO-Attention backbone and neck."""

from __future__ import annotations

import torch
import torch.nn as nn


def _autopad(kernel):
    if isinstance(kernel, tuple):
        return tuple(k // 2 for k in kernel)
    return kernel // 2


class Conv(nn.Module):
    """Conv2d + BatchNorm + SiLU. Figure 7 uses this SiLU path."""

    def __init__(self, c_in: int, c_out: int, kernel: int | tuple = 1, stride: int = 1, padding=None):
        super().__init__()
        if padding is None:
            padding = _autopad(kernel)
        self.block = nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel, stride, padding, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DarknetBottleneck(nn.Module):
    """Darknet bottleneck. `add` is the residual-routing flag in Equation (11)."""

    def __init__(self, channels: int, shortcut: bool = True, expansion: float = 0.5):
        super().__init__()
        hidden = max(int(channels * expansion), 1)
        self.cv1 = Conv(channels, hidden, 1, 1)
        self.cv2 = Conv(hidden, channels, 3, 1)
        self.add = bool(shortcut and hidden == channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.cv2(self.cv1(x))
        return x + residual if self.add else residual


class C2f(nn.Module):
    """Cross-stage partial fusion with the manuscript's 0.5 channel split."""

    def __init__(self, c_in: int, c_out: int, repeats: int = 1, shortcut: bool = True, expansion: float = 0.5):
        super().__init__()
        self.hidden = max(int(c_out * expansion), 1)
        self.cv1 = Conv(c_in, 2 * self.hidden, 1, 1)
        self.cv2 = Conv((2 + repeats) * self.hidden, c_out, 1, 1)
        self.blocks = nn.ModuleList(
            DarknetBottleneck(self.hidden, shortcut=shortcut, expansion=1.0) for _ in range(repeats)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = list(self.cv1(x).chunk(2, dim=1))
        for block in self.blocks:
            parts.append(block(parts[-1]))
        return self.cv2(torch.cat(parts, dim=1))


class SPFF(nn.Module):
    """Spatial Pyramid Pooling Fusion. Three successive MaxPool levels, Equation (10)."""

    def __init__(self, channels: int, kernel: int = 3):
        super().__init__()
        hidden = max(channels // 2, 1)
        self.cv1 = Conv(channels, hidden, 1, 1)
        self.cv2 = Conv(hidden * 4, channels, 1, 1)
        self.pool = nn.MaxPool2d(kernel_size=kernel, stride=1, padding=kernel // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.cv1(x)
        pooled = [features]
        pooled_map = features
        for _ in range(3):
            pooled_map = self.pool(pooled_map)
            pooled.append(pooled_map)
        return self.cv2(torch.cat(pooled, dim=1))
