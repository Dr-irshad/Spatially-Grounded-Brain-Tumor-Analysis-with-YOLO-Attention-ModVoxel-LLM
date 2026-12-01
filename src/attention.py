"""Shuffle Attention, Global Attention Mechanism, and Efficient Channel Attention."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def _shuffle_groups(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        branch = channels // (2 * groups) if groups else 0
        if groups > 0 and channels % (2 * groups) == 0 and branch > 0:
            return groups
    return 1


class ShuffleAttention(nn.Module):
    """Shuffle Attention (SA). Channel and spatial branches, then channel shuffle."""

    def __init__(self, channels: int):
        super().__init__()
        self.groups = _shuffle_groups(channels)
        branch = channels // (2 * self.groups)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.norm = nn.GroupNorm(branch, branch)
        self.channel_weight = nn.Parameter(torch.zeros(1, branch, 1, 1))
        self.channel_bias = nn.Parameter(torch.ones(1, branch, 1, 1))
        self.spatial_weight = nn.Parameter(torch.zeros(1, branch, 1, 1))
        self.spatial_bias = nn.Parameter(torch.ones(1, branch, 1, 1))
        self.gate = nn.Sigmoid()

    @staticmethod
    def _channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:
        batch, channels, height, width = x.shape
        x = x.view(batch, groups, channels // groups, height, width)
        x = x.transpose(1, 2).contiguous()
        return x.view(batch, channels, height, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        grouped = x.view(batch * self.groups, channels // self.groups, height, width)
        channel_branch, spatial_branch = grouped.chunk(2, dim=1)
        channel_context = self.pool(channel_branch)
        channel_branch = channel_branch * self.gate(channel_context * self.channel_weight + self.channel_bias)
        spatial_context = self.norm(spatial_branch)
        spatial_branch = spatial_branch * self.gate(spatial_context * self.spatial_weight + self.spatial_bias)
        merged = torch.cat((channel_branch, spatial_branch), dim=1)
        merged = merged.view(batch, channels, height, width)
        return self._channel_shuffle(merged, 2)


class GAM(nn.Module):
    """Global Attention Mechanism (GAM): channel MLP followed by spatial convolution."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.channel = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        channel_in = x.permute(0, 2, 3, 1).reshape(batch, height * width, channels)
        channel_weight = self.gate(self.channel(channel_in)).reshape(batch, height, width, channels)
        x = x * channel_weight.permute(0, 3, 1, 2)
        return x * self.gate(self.spatial(x))


class ECA(nn.Module):
    """Efficient Channel Attention. Local cross-channel interaction without dimensionality reduction."""

    def __init__(self, channels: int, gamma: int = 2, bias: int = 1):
        super().__init__()
        width = int(abs((math.log2(max(channels, 2)) + bias) / gamma))
        kernel = width if width % 2 else width + 1
        kernel = max(kernel, 3)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel, padding=kernel // 2, bias=False)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        context = self.pool(x).squeeze(-1).transpose(-1, -2)
        weight = self.conv(context).transpose(-1, -2).unsqueeze(-1)
        return x * self.gate(weight)
