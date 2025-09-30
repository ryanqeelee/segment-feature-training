# src/models/yolo12/model.py
# YOLO12 核心模型实现
# 目标：基于 C3k2 + Area Attention 的分割模型，复用 YOLO11 的特征提取
# RELEVANT FILES:src/models/yolo11/model.py,src/models/instance/yolo12_seg_model.py

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .c3k2_blocks import ConvBNAct, C3k2Stage
from .area_attention import AreaAttentionBlock
from ..yolo11.model import FPNNeck  # 复用 YOLO11 的 FPN
from ..yolo11.feature_head import MaskedPoolingProjector  # 复用特征提取头


class YOLO12Backbone(nn.Module):
    """
    YOLO12 Backbone with C3k2 blocks and optional Area Attention.

    Args:
        width_mult: Width multiplier for channels
        use_attention: Whether to use Area Attention (default: True)
        attention_at_stage: Which stage to add attention (default: 3)
    """

    def __init__(
        self,
        width_mult: float = 0.75,
        use_attention: bool = True,
        attention_at_stage: int = 3
    ) -> None:
        super().__init__()

        # Channel configuration (same as YOLO11 for compatibility)
        base = 64
        c1 = int(base * width_mult // 2)
        c2 = int(base * width_mult)
        c3 = int(base * 2 * width_mult)
        c4 = int(base * 3 * width_mult)
        c5 = int(base * 4 * width_mult)

        # Stem: Initial convolution
        self.stem = ConvBNAct(3, c1, kernel_size=3, stride=2)

        # Stage 1: C3k2 block
        self.stage1 = C3k2Stage(c1, c2, num_blocks=2, kernel_size=3)

        # Stage 2: C3k2 block
        self.stage2 = C3k2Stage(c2, c3, num_blocks=3, kernel_size=3)

        # Stage 3: C3k2 block + optional attention
        self.stage3 = C3k2Stage(c3, c4, num_blocks=3, kernel_size=3)
        self.attention3 = AreaAttentionBlock(c4, num_heads=4) if (use_attention and attention_at_stage == 3) else nn.Identity()

        # Stage 4: C3k2 block
        self.stage4 = C3k2Stage(c4, c5, num_blocks=1, kernel_size=3)

        self.out_channels = (c3, c4, c5)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through YOLO12 backbone.

        Input shape: [B, 3, H, W] (e.g., [B, 3, 640, 640])
        Output:
            c3: [B, c3, H/8, W/8]   (e.g., [B, 96, 80, 80])
            c4: [B, c4, H/16, W/16] (e.g., [B, 144, 40, 40])
            c5: [B, c5, H/32, W/32] (e.g., [B, 192, 20, 20])
        """
        x = self.stem(x)          # [B, c1, H/2, W/2]
        x = self.stage1(x)        # [B, c2, H/4, W/4]
        c3 = self.stage2(x)       # [B, c3, H/8, W/8]
        c4 = self.stage3(c3)      # [B, c4, H/16, W/16]
        c4 = self.attention3(c4)  # Apply attention if enabled
        c5 = self.stage4(c4)      # [B, c5, H/32, W/32]

        return c3, c4, c5


class YOLO12SegCore(nn.Module):
    """
    YOLO12 Core for instance segmentation + feature extraction.

    Combines:
    - YOLO12Backbone (C3k2 + Area Attention)
    - FPN Neck (reused from YOLO11)
    - Prototype mask generation (reused from YOLO11)
    - Feature extraction (reused from YOLO11)

    Args:
        num_classes: Number of object classes (不包含背景)
        num_queries: Number of instance queries
        proto_channels: Prototype mask channels
        width_mult: Width multiplier for backbone
        embedding_dim: Feature embedding dimension for retrieval
        use_attention: Whether to use Area Attention
    """

    def __init__(
        self,
        num_classes: int = 60,
        num_queries: int = 100,
        proto_channels: int = 32,
        width_mult: float = 0.75,
        embedding_dim: int = 256,
        use_attention: bool = True
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.proto_channels = proto_channels

        # YOLO12 Backbone
        self.backbone = YOLO12Backbone(
            width_mult=width_mult,
            use_attention=use_attention
        )
        c3, c4, c5 = self.backbone.out_channels

        # FPN Neck (复用 YOLO11)
        fusion_channels = max(int(192 * width_mult), 128)
        self.neck = FPNNeck(c3, c4, c5, fusion_channels)

        # Prototype network (复用 YOLO11 设计)
        self.prototype_net = nn.Sequential(
            ConvBNAct(fusion_channels, fusion_channels, kernel_size=3, stride=1),
            nn.Conv2d(fusion_channels, proto_channels, kernel_size=1)
        )

        # Query generation (复用 YOLO11 设计)
        self.query_attention = nn.Conv2d(fusion_channels, num_queries, kernel_size=1)
        self.query_norm = nn.LayerNorm(fusion_channels)

        # Classification head
        self.class_head = nn.Linear(fusion_channels, num_classes + 1)

        # Mask coefficient head
        self.mask_head = nn.Linear(fusion_channels, proto_channels)

        # Feature extraction head (复用 YOLO11)
        self.feature_projector = MaskedPoolingProjector(
            in_channels=fusion_channels,
            hidden_dim=fusion_channels,
            embedding_dim=embedding_dim
        )

        # Retrieval head (辅助损失)
        self.retrieval_head = nn.Linear(embedding_dim, num_classes)

    def _build_queries(self, feature_map: torch.Tensor) -> torch.Tensor:
        """
        Build instance queries from feature map using attention.

        Args:
            feature_map: [B, C, H, W]

        Returns:
            queries: [B, num_queries, C]
        """
        b, c, h, w = feature_map.shape

        # Generate attention weights for each query
        attention_logits = self.query_attention(feature_map).view(b, self.num_queries, -1)  # [B, Q, HW]
        attention = torch.softmax(attention_logits, dim=-1)  # [B, Q, HW]

        # Pool features using attention
        spatial = feature_map.view(b, c, -1).transpose(1, 2)  # [B, HW, C]
        queries = torch.bmm(attention, spatial)  # [B, Q, C]

        # Layer normalization
        queries = self.query_norm(queries)  # [B, Q, C]

        return queries

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through YOLO12 segmentation model.

        Args:
            images: [B, 3, H, W] Input images

        Returns:
            dict with keys:
                - class_logits: [B, num_queries, num_classes+1] Classification logits
                - mask_logits: [B, num_queries, H/4, W/4] Instance mask logits
                - query_features: [B, num_queries, embedding_dim] Retrieval features
                - retrieval_logits: [B, num_queries, num_classes] Auxiliary classification
        """
        # Backbone: Multi-scale features
        c3, c4, c5 = self.backbone(images)

        # Neck: Fuse features
        p3, _, _ = self.neck((c3, c4, c5))  # Use P3 for high-resolution segmentation

        # Generate instance queries
        queries = self._build_queries(p3)  # [B, num_queries, C]

        # Classification logits
        class_logits = self.class_head(queries)  # [B, num_queries, num_classes+1]

        # Mask coefficients
        mask_coeff = self.mask_head(queries)  # [B, num_queries, proto_channels]

        # Prototype masks
        proto = self.prototype_net(p3)  # [B, proto_channels, H/8, W/8]

        # Generate instance masks using einsum (TensorRT-safe)
        mask_logits = torch.einsum("bqc,bcHW->bqHW", mask_coeff, proto)  # [B, num_queries, H/8, W/8]

        # Feature extraction for retrieval
        retrieval, retrieval_raw = self.feature_projector(p3, mask_logits)  # [B, num_queries, embedding_dim]

        # Retrieval logits (auxiliary loss)
        retrieval_logits = self.retrieval_head(retrieval_raw)  # [B, num_queries, num_classes]

        return {
            "class_logits": class_logits,
            "mask_logits": mask_logits,
            "query_features": retrieval,
            "retrieval_logits": retrieval_logits
        }