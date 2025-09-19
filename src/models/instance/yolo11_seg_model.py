# src/models/instance/yolo11_seg_model.py
# YOLO11 实例分割模型封装
# 目标：复用统一训练管线并输出检索特征
# RELEVANT FILES:src/models/yolo11/model.py,scripts/train_segmentation.py

from typing import Dict, List

import torch
import torch.nn as nn

from ..yolo11.model import YOLO11SegCore


class YOLO11SegInstanceModel(nn.Module):
    """Instance segmentation wrapper for YOLO11m-seg."""

    def __init__(
        self,
        num_classes: int = 60,
        num_queries: int = 100,
        proto_channels: int = 32,
        width_mult: float = 0.75,
        embedding_dim: int = 256,
    ) -> None:
        super().__init__()
        self.core = YOLO11SegCore(
            num_classes=num_classes,
            num_queries=num_queries,
            proto_channels=proto_channels,
            width_mult=width_mult,
            embedding_dim=embedding_dim,
        )
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.head_type = "yolo11_seg"

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        outputs = self.core(images)
        return outputs

    def get_parameter_groups(self, base_lr: float = 1e-4) -> List[Dict]:
        return [{"params": self.parameters(), "lr": base_lr, "name": "yolo11"}]

    def get_model_info(self) -> Dict:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "model_name": "YOLO11-Instance-Seg",
            "version": "0.1",
            "num_classes": self.num_classes,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "head_parameters": total_params,
            "lightweight_target_achieved": total_params <= 20_000_000,
            "head_params_k": f"{total_params / 1000:.1f}K",
        }
