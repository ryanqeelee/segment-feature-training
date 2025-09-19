# src/models/yolo11/feature_head.py
# YOLO11 掩码池化特征投影模块
# 目标：将实例掩码加权特征映射到检索向量空间
# RELEVANT FILES:src/models/yolo11/model.py,src/models/instance/yolo11_seg_model.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedPoolingProjector(nn.Module):
    """Project mask-weighted features into retrieval embeddings."""

    def __init__(self, in_channels: int, hidden_dim: int = 256, embedding_dim: int = 256, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.projector = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, feature_map: torch.Tensor, mask_logits: torch.Tensor) -> torch.Tensor:
        """Pool features with soft masks then project."""

        b, c, h, w = feature_map.shape
        _, q, mh, mw = mask_logits.shape
        masks = mask_logits
        if (mh, mw) != (h, w):
            masks = F.interpolate(masks, size=(h, w), mode="bilinear", align_corners=False)
        masks = masks.sigmoid()
        masks = masks.view(b, q, -1)
        feature_map = feature_map.view(b, c, -1)
        weights = masks / masks.sum(-1, keepdim=True).clamp_min(self.eps)
        pooled = torch.bmm(weights, feature_map.transpose(1, 2))  # [B, Q, C]
        embeddings = self.projector(pooled)
        return F.normalize(embeddings, p=2, dim=-1)
