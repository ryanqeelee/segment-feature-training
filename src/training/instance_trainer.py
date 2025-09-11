from __future__ import annotations

import os
import time
from collections import defaultdict
from typing import Dict, List, Optional, Any

import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from torch.utils.data import DataLoader

from eval.coco_instance_eval import evaluate_coco_instance
from pycocotools.mask import encode as mask_encode
import numpy as np


class InstanceLoss(nn.Module):
    def __init__(self, cls_weight: float = 1.0, dice_weight: float = 1.0, bce_weight: float = 1.0):
        super().__init__()
        self.cls_loss = nn.CrossEntropyLoss()
        self.bce = nn.BCEWithLogitsLoss()
        self.cls_weight = cls_weight
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight

    def forward(self, class_logits: torch.Tensor, mask_logits: torch.Tensor, targets: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Greedy IoU matching between queries and GT instances for loss computation."""
        B, Q, C = class_logits.shape
        total = []
        for b in range(B):
            labels = targets['labels'][b].to(class_logits.device)  # [K]
            gt_masks = targets['masks'][b].to(mask_logits.device).float()  # [K,H,W]
            K = int(labels.shape[0])
            if K == 0:
                continue
            # Upsample predicted mask logits to GT size
            pred_ml = mask_logits[b]
            if pred_ml.shape[-2:] != gt_masks.shape[-2:]:
                pred_ml = torch.nn.functional.interpolate(pred_ml.unsqueeze(0), size=gt_masks.shape[-2:], mode='bilinear', align_corners=False).squeeze(0)
            pred_probs = torch.sigmoid(pred_ml)  # [Q,H,W]
            # Compute soft IoU matrix between predicted probabilities and GT masks
            ious = []
            for k in range(K):
                g = gt_masks[k]
                inter = (pred_probs * g).flatten(1).sum(dim=1)  # [Q]
                union = pred_probs.flatten(1).sum(dim=1) + g.flatten().sum() - inter
                iou = torch.where(union>0, inter/torch.clamp_min(union, 1e-6), torch.zeros_like(inter))
                ious.append(iou)
            iou_mat = torch.stack(ious, dim=0) if K>0 else torch.zeros(0, Q, device=mask_logits.device)
            # Greedy matching
            matched_q = []
            matched_k = []
            iou_copy = iou_mat.clone()
            for _ in range(min(Q, K)):
                k_idx, q_idx = torch.nonzero(iou_copy==iou_copy.max(), as_tuple=True)
                if iou_copy.numel()==0:
                    break
                k0 = int(k_idx[0].item())
                q0 = int(q_idx[0].item())
                if iou_copy[k0, q0] <= 0:
                    break
                matched_q.append(q0)
                matched_k.append(k0)
                iou_copy[k0, :] = -1
                iou_copy[:, q0] = -1
            if len(matched_q) == 0:
                # fallback: take top-K queries
                matched_q = list(range(min(Q, K)))
                matched_k = list(range(min(Q, K)))
            mq = torch.tensor(matched_q, device=class_logits.device, dtype=torch.long)
            mk = torch.tensor(matched_k, device=class_logits.device, dtype=torch.long)
            # Classification loss on matched pairs
            cls = self.cls_loss(class_logits[b, mq], labels[mk])
            # Mask losses on matched pairs
            ml_sel = pred_ml[mq]
            g_sel = gt_masks[mk]
            bce = self.bce(ml_sel, g_sel)
            probs = torch.sigmoid(ml_sel)
            smooth = 1e-6
            inter = (probs * g_sel).sum(dim=(1,2))
            union = probs.sum(dim=(1,2)) + g_sel.sum(dim=(1,2))
            # Fixed: Compute dice loss per sample, then average
            dice_per_sample = 1 - (2*inter + smooth) / (union + smooth)
            dice = dice_per_sample.mean()
            total.append(self.cls_weight*cls + self.bce_weight*bce + self.dice_weight*dice)
        if len(total) == 0:
            return class_logits.sum() * 0
        return torch.stack(total).mean()


class InstanceTrainer:
    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device, scaler: Optional[GradScaler] = None, scheduler=None):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.scaler = scaler or GradScaler(enabled=True)
        self.scheduler = scheduler  # Fixed: Add scheduler support
        self.criterion = InstanceLoss()
        # Optional: set by external controller if available
        self.max_grad_norm: Optional[float] = None

    def train_one_epoch(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        steps = 0
        pbar = tqdm(loader, desc=f"Train Epoch {epoch+1}", leave=False)
        for batch in pbar:
            images = batch['image'].to(self.device, non_blocking=True)
            masks_list = batch['masks']  # list of [K_i,H,W] tensors
            labels_list = batch['labels']  # list of [K_i] tensors
            # Ensure dtype/device for targets lazily in loss
            targets = {'masks': masks_list, 'labels': labels_list}
            self.optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=True):
                outputs = self.model(images)
                loss = self.criterion(outputs['class_logits'], outputs['mask_logits'], targets)
            # NaN/Inf guard
            if not torch.isfinite(loss):
                import logging
                logging.getLogger('training').warning("Non-finite loss encountered; skipping step")
                self.optimizer.zero_grad(set_to_none=True)
                continue
            self.scaler.scale(loss).backward()
            # Unscale immediately after backward
            self.scaler.unscale_(self.optimizer)
            # Gradient clipping if configured
            if self.max_grad_norm is not None and self.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=float(self.max_grad_norm))
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            # Fixed: Step scheduler if available
            if self.scheduler is not None:
                self.scheduler.step()
            
            step_loss = float(loss.detach().item())
            total_loss += step_loss
            steps += 1
            # per-step loss display
            pbar.set_postfix({ 'loss': f"{step_loss:.4f}" }, refresh=False)
        return { 'loss': total_loss/max(steps,1) }

    def _to_coco_results(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, Any], image_ids: List[int]) -> List[Dict[str, Any]]:
        class_probs = outputs['class_logits'].softmax(-1)   # [B,Q,C]
        mask_logits = outputs['mask_logits']                # [B,Q,h,w]
        results: List[Dict[str, Any]] = []
        B, Q, h, w = mask_logits.shape
        for b in range(B):
            probs, cls_ids = class_probs[b].max(dim=-1)  # [Q]
            # Upsample masks to original image size for accurate COCO eval
            if 'orig_size' in batch and isinstance(batch['orig_size'], list) and len(batch['orig_size']) > b:
                img_h, img_w = batch['orig_size'][b]
            else:
                img_h, img_w = batch['image'].shape[-2:]
            ml = mask_logits[b]
            if (h, w) != (img_h, img_w):
                ml = torch.nn.functional.interpolate(ml.unsqueeze(0), size=(img_h, img_w), mode='bilinear', align_corners=False).squeeze(0)
            sigm = torch.sigmoid(ml)  # [Q,H,W]
            # Fixed: Tighter filtering parameters for better precision
            score_thresh = 0.5  # Increased from 0.30 to reduce noise
            top_k = min(50, Q)  # Reduced from 100 to 50 for cleaner predictions
            mask_bin_thresh = 0.5  # Increased from 0.30 for sharper masks
            min_area_ratio = 0.001  # Increased from 0.0005 to filter tiny masks

            # Rank queries by classification confidence
            scores = probs
            top_idx = torch.topk(scores, k=top_k).indices.tolist()

            kept_masks: List[np.ndarray] = []
            kept_cats: List[int] = []
            kept_scores: List[float] = []

            # Precompute binary masks lazily per query when needed
            for q in top_idx:
                score = float(scores[q].cpu().item())
                if score < score_thresh:
                    continue
                m = (sigm[q] > mask_bin_thresh).float().cpu().numpy().astype(np.uint8)
                area = int(m.sum())
                if area == 0:
                    continue
                if area / float(img_h * img_w) < min_area_ratio:
                    continue
                # Robust category id mapping: support both 'catid_map' and 'idx_to_catid'
                cat_map = batch.get('catid_map') or batch.get('idx_to_catid') or {}
                cls_idx = int(cls_ids[q].cpu().item())
                cat_id = int(cat_map.get(cls_idx, cls_idx))
                # Simple same-class mask NMS by IoU
                suppress = False
                for i in range(len(kept_masks)):
                    if kept_cats[i] != cat_id:
                        continue
                    inter = (kept_masks[i] & m).sum()
                    if inter == 0:
                        continue
                    union = kept_masks[i].sum() + m.sum() - inter
                    iou = inter / max(union, 1)
                    if iou > 0.7:
                        suppress = True
                        break
                if suppress:
                    continue
                # keep
                kept_masks.append(m)
                kept_cats.append(cat_id)
                kept_scores.append(score)

            # Encode kept masks
            for m, cat_id, score in zip(kept_masks, kept_cats, kept_scores):
                rle = mask_encode(np.asfortranarray(m))
                rle['counts'] = rle['counts'].decode('ascii')
                results.append({
                    'image_id': int(image_ids[b]),
                    'category_id': cat_id,
                    'segmentation': rle,
                    'score': float(score)
                })
        return results

    def validate(self, loader: DataLoader, coco_gt) -> Dict[str, float]:
        self.model.eval()
        all_results: List[Dict[str, Any]] = []
        kept_counts: List[int] = []
        with torch.no_grad():
            for batch in tqdm(loader, desc="Validating", leave=False):
                images = batch['image'].to(self.device, non_blocking=True)
                image_ids = batch['image_id'] if isinstance(batch['image_id'], list) else batch['image_id'].tolist()
                outputs = self.model(images)
                res = self._to_coco_results(outputs, batch, image_ids)
                all_results.extend(res)
                # track kept predictions per image (rough estimate)
                kept_counts.append(len(res) // max(len(image_ids), 1))
        if len(kept_counts) > 0:
            import logging
            logging.getLogger('training').info(f"Validation: avg kept predictions per image ~ {sum(kept_counts)/len(kept_counts):.2f}")
        metrics = evaluate_coco_instance(coco_gt, all_results)
        return metrics


