# src/models/instance/yolo12_seg_model.py
# YOLO12 实例分割模型封装
# 目标：复用统一训练管线并输出检索特征，集成 C3k2 + Area Attention
# RELEVANT FILES:src/models/yolo12/model.py,scripts/train_segmentation.py

from typing import Dict, List, Optional
import torch
import torch.nn as nn

from ..yolo12.model import YOLO12SegCore
from .yolo11_seg_model import YOLO11InstanceCriterion  # 复用 YOLO11 的损失函数


class YOLO12SegInstanceModel(nn.Module):
    """
    Instance segmentation wrapper for YOLO12 with C3k2 blocks and Area Attention.

    与 YOLO11SegInstanceModel 保持相同的接口，以便无缝集成到训练管线。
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

        self.core = YOLO12SegCore(
            num_classes=num_classes,
            num_queries=num_queries,
            proto_channels=proto_channels,
            width_mult=width_mult,
            embedding_dim=embedding_dim,
            use_attention=use_attention
        )

        self.num_classes = num_classes
        self.num_queries = num_queries
        self.head_type = "yolo12_seg"

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through YOLO12 segmentation model.

        Args:
            images: [B, 3, H, W] Input images

        Returns:
            dict with keys:
                - class_logits: [B, num_queries, num_classes+1]
                - mask_logits: [B, num_queries, H/4, W/4]
                - query_features: [B, num_queries, embedding_dim]
                - retrieval_logits: [B, num_queries, num_classes]
        """
        outputs = self.core(images)
        return outputs

    def get_parameter_groups(self, base_lr: float = 1e-4) -> List[Dict]:
        """
        Get parameter groups for optimizer with differential learning rates.

        Args:
            base_lr: Base learning rate

        Returns:
            List of parameter groups
        """
        return [{"params": self.parameters(), "lr": base_lr, "name": "yolo12"}]

    def get_model_info(self) -> Dict:
        """
        Get model information for logging.

        Returns:
            Dictionary with model statistics
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            "model_name": "YOLO12-Instance-Seg",
            "version": "0.1",
            "architecture": "C3k2 + Area Attention",
            "num_classes": self.num_classes,
            "num_queries": self.num_queries,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "head_parameters": total_params,
            "lightweight_target_achieved": total_params <= 20_000_000,
            "head_params_k": f"{total_params / 1000:.1f}K",
            "params_m": f"{total_params / 1_000_000:.2f}M",
        }

    def get_loss_function(self, loss_weights: Optional[Dict[str, float]] = None) -> nn.Module:
        """
        Get loss function for training.

        复用 YOLO11 的损失函数，保持训练策略一致。

        Args:
            loss_weights: Dictionary of loss weights

        Returns:
            Loss function module
        """
        weights = loss_weights or {}
        min_iou = float(weights.get("matching_min_iou", 0.1))
        cpu_threshold = int(weights.get("matching_cpu_threshold", 2048))

        return YOLO11InstanceCriterion(
            num_classes=self.num_classes,
            cls_weight=float(weights.get("loss_ce", 1.0)),
            mask_weight=float(weights.get("loss_mask", 5.0)),
            dice_weight=float(weights.get("loss_dice", 5.0)),
            retrieval_weight=float(weights.get("loss_retrieval", 0.5)),
            background_class=self.num_classes,  # 背景类 ID
            min_iou=min_iou,
            cpu_hungarian_threshold=cpu_threshold,
        )