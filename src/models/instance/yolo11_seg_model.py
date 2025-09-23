# src/models/instance/yolo11_seg_model.py
# YOLO11 实例分割模型封装
# 目标：复用统一训练管线并输出检索特征
# RELEVANT FILES:src/models/yolo11/model.py,scripts/train_segmentation.py

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..yolo11.model import YOLO11SegCore
from scipy.optimize import linear_sum_assignment


class YOLO11InstanceCriterion(nn.Module):
    """YOLO11 专用实例分割损失：含背景监督与检索特征约束。"""

    expects_full_outputs = True

    def __init__(
        self,
        num_classes: int,
        cls_weight: float = 1.0,
        mask_weight: float = 5.0,
        dice_weight: float = 5.0,
        retrieval_weight: float = 0.5,
        background_class: Optional[int] = None,
        min_iou: float = 0.1,
        cpu_hungarian_threshold: int = 2048,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.cls_weight = cls_weight
        self.mask_weight = mask_weight
        self.dice_weight = dice_weight
        self.retrieval_weight = retrieval_weight
        self.background_class = background_class
        self.min_iou = float(max(0.0, min_iou))
        self.cpu_hungarian_threshold = max(1, int(cpu_hungarian_threshold))

        self.cls_loss = nn.CrossEntropyLoss(reduction="none")
        self.bce_loss = nn.BCEWithLogitsLoss(reduction="mean")
        self.retrieval_loss = (
            nn.CrossEntropyLoss(reduction="none") if retrieval_weight > 0 else None
        )
        self._eps = 1e-8

    def _hungarian_match(self, iou_mat: torch.Tensor, limit: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if iou_mat.numel() == 0 or limit == 0:
            empty = torch.empty(0, device=iou_mat.device, dtype=torch.long)
            return empty, empty

        cost = (1.0 - iou_mat).clamp_min(0.0)
        size = cost.shape[0] * cost.shape[1]
        if size <= self.cpu_hungarian_threshold:
            row_ind, col_ind = linear_sum_assignment(cost.detach().cpu().numpy())
        else:
            # Fallback保持在CPU实现；未来可替换为GPU版本
            row_ind, col_ind = linear_sum_assignment(cost.detach().cpu().numpy())

        matched_pairs: List[Tuple[int, int]] = []
        for r, c in zip(row_ind.tolist(), col_ind.tolist()):
            if len(matched_pairs) >= limit:
                break
            if iou_mat[r, c].item() < self.min_iou:
                continue
            matched_pairs.append((r, c))

        if not matched_pairs:
            empty = torch.empty(0, device=iou_mat.device, dtype=torch.long)
            return empty, empty

        gt_idx = torch.tensor([p[0] for p in matched_pairs], device=iou_mat.device, dtype=torch.long)
        pred_idx = torch.tensor([p[1] for p in matched_pairs], device=iou_mat.device, dtype=torch.long)
        return gt_idx, pred_idx

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, List[torch.Tensor]],
    ) -> torch.Tensor:
        class_logits = outputs["class_logits"]
        mask_logits = outputs["mask_logits"]
        retrieval_logits = outputs.get("retrieval_logits")

        device = class_logits.device
        batch_size, num_queries, _ = class_logits.shape

        masks_list = targets["masks"]
        labels_list = targets["labels"]

        cls_sum = class_logits.new_tensor(0.0)
        cls_count = 0
        mask_sum = class_logits.new_tensor(0.0)
        mask_count = 0
        dice_sum = class_logits.new_tensor(0.0)
        dice_count = 0
        retrieval_sum = class_logits.new_tensor(0.0)
        retrieval_count = 0

        for b in range(batch_size):
            labels = labels_list[b].to(device)
            gt_masks = masks_list[b].to(device).float()
            num_gt = int(labels.numel())

            pred_masks = mask_logits[b]
            if num_gt > 0 and pred_masks.shape[-2:] != gt_masks.shape[-2:]:
                pred_masks = F.interpolate(
                    pred_masks.unsqueeze(0),
                    size=gt_masks.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)

            if num_gt > 0:
                pred_probs = torch.sigmoid(pred_masks)
                pred_expanded = pred_probs.unsqueeze(1)
                gt_expanded = gt_masks.unsqueeze(0)

                inter = (pred_expanded * gt_expanded).flatten(2).sum(-1)
                pred_sum = pred_probs.flatten(1).sum(-1).unsqueeze(1)
                gt_sum = gt_masks.flatten(1).sum(-1).unsqueeze(0)
                union = pred_sum + gt_sum - inter

                iou_mat = torch.where(
                    union > self._eps,
                    inter / torch.clamp_min(union, self._eps),
                    torch.zeros_like(inter),
                ).t()

                limit = min(num_queries, num_gt)
                mk, mq = self._hungarian_match(iou_mat, limit)
            else:
                mq = torch.empty(0, device=device, dtype=torch.long)
                mk = torch.empty(0, device=device, dtype=torch.long)

            matched_count = int(mq.numel())
            if matched_count > 0:
                matched_logits = class_logits[b, mq]
                matched_labels = labels[mk]
                cls_vals = self.cls_loss(matched_logits, matched_labels)
                cls_sum = cls_sum + cls_vals.sum()
                cls_count += matched_count

                selected_masks = pred_masks[mq]
                selected_gt = gt_masks[mk]
                mask_sum = mask_sum + self.bce_loss(selected_masks, selected_gt)
                mask_count += 1

                probs = torch.sigmoid(selected_masks)
                inter = (probs * selected_gt).flatten(1).sum(-1)
                union = probs.flatten(1).sum(-1) + selected_gt.flatten(1).sum(-1)
                dice_per = 1.0 - (2.0 * inter + self._eps) / (union + self._eps)
                dice_sum = dice_sum + dice_per.mean()
                dice_count += 1

                if self.retrieval_loss is not None and retrieval_logits is not None:
                    retrieval_vals = self.retrieval_loss(
                        retrieval_logits[b, mq], matched_labels
                    )
                    retrieval_sum = retrieval_sum + retrieval_vals.sum()
                    retrieval_count += matched_count

            if self.background_class is not None:
                if matched_count > 0:
                    mask_flags = torch.ones(num_queries, device=device, dtype=torch.bool)
                    mask_flags[mq] = False
                    unmatched_idx = torch.arange(num_queries, device=device)[mask_flags]
                else:
                    unmatched_idx = torch.arange(num_queries, device=device)

                if unmatched_idx.numel() > 0:
                    bg_target = torch.full(
                        (int(unmatched_idx.numel()),),
                        self.background_class,
                        device=device,
                        dtype=torch.long,
                    )
                    bg_vals = self.cls_loss(class_logits[b, unmatched_idx], bg_target)
                    cls_sum = cls_sum + bg_vals.sum()
                    cls_count += int(unmatched_idx.numel())

        cls_loss = cls_sum / cls_count if cls_count > 0 else class_logits.sum() * 0.0
        mask_loss = mask_sum / mask_count if mask_count > 0 else class_logits.sum() * 0.0
        dice_loss = dice_sum / dice_count if dice_count > 0 else class_logits.sum() * 0.0
        retrieval_loss = (
            retrieval_sum / retrieval_count if retrieval_count > 0 else class_logits.sum() * 0.0
        )

        total_loss = (
            self.cls_weight * cls_loss
            + self.mask_weight * mask_loss
            + self.dice_weight * dice_loss
            + self.retrieval_weight * retrieval_loss
        )

        return total_loss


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

    def get_loss_function(self, loss_weights: Optional[Dict[str, float]] = None) -> nn.Module:
        weights = loss_weights or {}
        min_iou = float(weights.get("matching_min_iou", 0.1))
        cpu_threshold = int(weights.get("matching_cpu_threshold", 2048))
        return YOLO11InstanceCriterion(
            num_classes=self.num_classes,
            cls_weight=float(weights.get("loss_ce", 1.0)),
            mask_weight=float(weights.get("loss_mask", 5.0)),
            dice_weight=float(weights.get("loss_dice", 5.0)),
            retrieval_weight=float(weights.get("loss_retrieval", 0.5)),
            background_class=self.num_classes,
            min_iou=min_iou,
            cpu_hungarian_threshold=cpu_threshold,
        )
