# src/models/yolo12/c3k2_blocks.py
# YOLO12 C3k2 模块实现
# 目标：基于 CSP 架构的高效特征提取块
# RELEVANT FILES: src/models/yolo12/model.py

from typing import Optional
import torch
import torch.nn as nn


class ConvBNAct(nn.Module):
    """Conv-BatchNorm-Activation block with SiLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1
    ) -> None:
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    """Bottleneck block with optional residual connection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        shortcut: bool = True,
        groups: int = 1,
        kernel_size: tuple = (3, 3),
        expansion: float = 0.5
    ) -> None:
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.conv1 = ConvBNAct(in_channels, hidden_channels, kernel_size=kernel_size[0])
        self.conv2 = ConvBNAct(hidden_channels, out_channels, kernel_size=kernel_size[1], groups=groups)
        self.add = shortcut and in_channels == out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.conv1(x)) if self.add else self.conv2(self.conv1(x))


class C3k2(nn.Module):
    """
    C3k2 block from YOLO12.
    CSP Bottleneck with 2 convolutions and configurable kernel sizes.

    Args:
        in_channels: Input channels
        out_channels: Output channels
        num_blocks: Number of Bottleneck blocks
        shortcut: Whether to use shortcut in Bottleneck
        groups: Groups for convolution
        expansion: Channel expansion ratio
        kernel_size: Kernel size for Bottleneck convolutions
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int = 1,
        shortcut: bool = False,
        groups: int = 1,
        expansion: float = 0.5,
        kernel_size: int = 3
    ) -> None:
        super().__init__()
        hidden_channels = int(out_channels * expansion)

        # Split input channels
        self.conv1 = ConvBNAct(in_channels, hidden_channels, kernel_size=1)
        self.conv2 = ConvBNAct(in_channels, hidden_channels, kernel_size=1)

        # Bottleneck blocks
        self.bottlenecks = nn.Sequential(
            *[
                Bottleneck(
                    hidden_channels,
                    hidden_channels,
                    shortcut=shortcut,
                    groups=groups,
                    kernel_size=(kernel_size, kernel_size),
                    expansion=1.0
                )
                for _ in range(num_blocks)
            ]
        )

        # Concat and output
        self.conv3 = ConvBNAct(2 * hidden_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through C3k2 block.

        Input shape: [B, in_channels, H, W]
        Output shape: [B, out_channels, H, W]
        """
        x1 = self.conv1(x)
        x2 = self.bottlenecks(self.conv2(x))
        return self.conv3(torch.cat([x1, x2], dim=1))


class C3k2Stage(nn.Module):
    """
    C3k2 stage with downsampling.
    Combines Conv downsampling + C3k2 block.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int = 1,
        kernel_size: int = 3
    ) -> None:
        super().__init__()
        # Downsampling conv
        self.down = ConvBNAct(in_channels, out_channels, kernel_size=3, stride=2)

        # C3k2 block
        self.c3k2 = C3k2(
            out_channels,
            out_channels,
            num_blocks=num_blocks,
            kernel_size=kernel_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with downsampling.

        Input shape: [B, in_channels, H, W]
        Output shape: [B, out_channels, H/2, W/2]
        """
        x = self.down(x)
        return self.c3k2(x)