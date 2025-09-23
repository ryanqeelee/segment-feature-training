# src/models/yolo11/model.py
# YOLO11m-seg 主干 + 原型掩码实现
# 目标：在低算力设备上提供分割与特征提取一体化模型
# RELEVANT FILES:src/models/yolo11/feature_head.py,src/models/instance/yolo11_seg_model.py

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .feature_head import MaskedPoolingProjector


def _make_padding(kernel_size: int) -> int:
    return (kernel_size - 1) // 2


class ConvBNAct(nn.Module):
    """Conv-Norm-Activation block with SiLU."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=_make_padding(kernel_size),
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ResidualBlock(nn.Module):
    """YOLO-style residual block."""

    def __init__(self, channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(channels, hidden_channels, kernel_size=1)
        self.conv2 = ConvBNAct(hidden_channels, channels, kernel_size=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.conv1(x))


class CSPStage(nn.Module):
    """Simplified CSP stack with down-sampling."""

    def __init__(self, in_channels: int, out_channels: int, blocks: int) -> None:
        super().__init__()
        self.down = ConvBNAct(in_channels, out_channels, kernel_size=3, stride=2)
        hidden = max(out_channels // 2, 32)
        self.blocks = nn.Sequential(*[ResidualBlock(out_channels, hidden) for _ in range(blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.down(x)
        return self.blocks(x)


class FPNNeck(nn.Module):
    """Top-down FPN neck."""

    def __init__(self, c3: int, c4: int, c5: int, out_channels: int) -> None:
        super().__init__()
        self.lat_c5 = ConvBNAct(c5, out_channels, kernel_size=1, stride=1)
        self.lat_c4 = ConvBNAct(c4, out_channels, kernel_size=1, stride=1)
        self.lat_c3 = ConvBNAct(c3, out_channels, kernel_size=1, stride=1)
        self.smooth4 = ConvBNAct(out_channels, out_channels, kernel_size=3, stride=1)
        self.smooth3 = ConvBNAct(out_channels, out_channels, kernel_size=3, stride=1)

    def forward(self, features: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c3, c4, c5 = features
        p5 = self.lat_c5(c5)
        p4 = self.lat_c4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="nearest")
        p4 = self.smooth4(p4)
        p3 = self.lat_c3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p3 = self.smooth3(p3)
        return p3, p4, p5


class YOLO11Backbone(nn.Module):
    """Lightweight backbone for YOLO11m-seg style models."""

    def __init__(self, width_mult: float = 0.75) -> None:
        super().__init__()
        base = 64
        c1 = int(base * width_mult // 2)
        c2 = int(base * width_mult)
        c3 = int(base * 2 * width_mult)
        c4 = int(base * 3 * width_mult)
        c5 = int(base * 4 * width_mult)

        self.stem = ConvBNAct(3, c1, kernel_size=3, stride=2)
        self.stage1 = CSPStage(c1, c2, blocks=2)
        self.stage2 = CSPStage(c2, c3, blocks=3)
        self.stage3 = CSPStage(c3, c4, blocks=3)
        self.stage4 = CSPStage(c4, c5, blocks=1)

        self.out_channels = (c3, c4, c5)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        x = self.stage1(x)
        c3 = self.stage2(x)
        c4 = self.stage3(c3)
        c5 = self.stage4(c4)
        return c3, c4, c5


class YOLO11SegCore(nn.Module):
    """Core YOLO11m-seg network with feature extraction."""

    def __init__(
        self,
        num_classes: int = 60,
        num_queries: int = 100,
        proto_channels: int = 32,
        width_mult: float = 0.75,
        embedding_dim: int = 256,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.proto_channels = proto_channels

        self.backbone = YOLO11Backbone(width_mult=width_mult)
        c3, c4, c5 = self.backbone.out_channels
        fusion_channels = max(int(192 * width_mult), 128)
        self.neck = FPNNeck(c3, c4, c5, fusion_channels)

        self.prototype_net = nn.Sequential(
            ConvBNAct(fusion_channels, fusion_channels, kernel_size=3, stride=1),
            nn.Conv2d(fusion_channels, proto_channels, kernel_size=1),
        )
        self.query_attention = nn.Conv2d(fusion_channels, num_queries, kernel_size=1)
        self.query_norm = nn.LayerNorm(fusion_channels)
        self.class_head = nn.Linear(fusion_channels, num_classes + 1)
        self.mask_head = nn.Linear(fusion_channels, proto_channels)
        self.feature_projector = MaskedPoolingProjector(
            in_channels=fusion_channels,
            hidden_dim=fusion_channels,
            embedding_dim=embedding_dim,
        )
        self.retrieval_head = nn.Linear(embedding_dim, num_classes)

    def _build_queries(self, feature_map: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feature_map.shape
        attention_logits = self.query_attention(feature_map).view(b, self.num_queries, -1)
        attention = torch.softmax(attention_logits, dim=-1)
        spatial = feature_map.view(b, c, -1).transpose(1, 2)  # [B, HW, C]
        queries = torch.bmm(attention, spatial)  # [B, Q, C]
        queries = self.query_norm(queries)
        return queries

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        c3, c4, c5 = self.backbone(images)
        p3, _, _ = self.neck((c3, c4, c5))
        queries = self._build_queries(p3)

        class_logits = self.class_head(queries)
        mask_coeff = self.mask_head(queries)
        proto = self.prototype_net(p3)
        mask_logits = torch.einsum("bqc,bcHW->bqHW", mask_coeff, proto)

        retrieval, retrieval_raw = self.feature_projector(p3, mask_logits)
        retrieval_logits = self.retrieval_head(retrieval_raw)

        return {
            "class_logits": class_logits,
            "mask_logits": mask_logits,
            "query_features": retrieval,
            "retrieval_logits": retrieval_logits,
        }
