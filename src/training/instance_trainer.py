# src/training/instance_trainer.py
# 训练循环：统一封装 DINOv3 与 EoMT/Mask2Former 损失与评估
# 目标：保持论文级 EoMT 行为，同时兼容现有日志与推理接口
# RELEVANT FILES:scripts/train_segmentation.py,src/models/instance/eomt_head.py,src/models/instance/model.py

from __future__ import annotations

import os
import time
from collections import defaultdict, deque
import logging
from typing import Dict, List, Optional, Any

import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from torch.utils.data import DataLoader

from eval.coco_instance_eval import evaluate_coco_instance
from pycocotools.mask import encode as mask_encode
import numpy as np
from models.instance.eomt_head import EoMTLoss
import math


class InstanceLoss(nn.Module):
    expects_full_outputs = False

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
            # Fix: Vectorized IoU matrix computation for better performance
            if K > 0:
                # Expand tensors for vectorized computation [Q, 1, H, W] and [1, K, H, W]
                pred_expanded = pred_probs.unsqueeze(1)  # [Q, 1, H, W]
                gt_expanded = gt_masks.unsqueeze(0)      # [1, K, H, W]

                # Vectorized intersection and union computation
                inter = (pred_expanded * gt_expanded).flatten(2).sum(-1)  # [Q, K]
                pred_sum = pred_probs.flatten(1).sum(-1).unsqueeze(1)      # [Q, 1]
                gt_sum = gt_masks.flatten(1).sum(-1).unsqueeze(0)          # [1, K]
                union = pred_sum + gt_sum - inter                          # [Q, K]

                # Vectorized IoU calculation with epsilon protection
                eps = 1e-8
                iou_mat = torch.where(union > eps, inter / torch.clamp_min(union, eps),
                                    torch.zeros_like(inter)).t()  # [K, Q] to match original
            else:
                iou_mat = torch.zeros(0, Q, device=mask_logits.device)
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
            # Fix: Improved epsilon protection for Dice calculation
            eps = 1e-8
            inter = (probs * g_sel).sum(dim=(1,2))
            union = probs.sum(dim=(1,2)) + g_sel.sum(dim=(1,2))
            # Fixed: Compute dice loss per sample, then average with better stability
            dice_per_sample = 1 - (2*inter + eps) / torch.clamp_min(union + eps, eps)
            dice = dice_per_sample.mean()
            total.append(self.cls_weight*cls + self.bce_weight*bce + self.dice_weight*dice)
        if len(total) == 0:
            return class_logits.sum() * 0
        return torch.stack(total).mean()


class InstanceTrainer:
    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer, device: torch.device, scaler: Optional[GradScaler] = None, scheduler=None, config: Optional[Dict] = None):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        training_cfg: Dict[str, Any] = config.get('training', {}) if config else {}
        self.use_mixed_precision = bool(training_cfg.get('use_mixed_precision', True)) and torch.cuda.is_available()
        self.scaler = scaler or GradScaler(enabled=self.use_mixed_precision)
        self.scheduler = scheduler  # Fixed: Add scheduler support
        self.param_groups_by_name: Dict[str, List[Dict[str, Any]]] = {}
        for group in self.optimizer.param_groups:
            name = group.get('name', 'default')
            self.param_groups_by_name.setdefault(name, []).append(group)
        self.base_lr = float(training_cfg.get('learning_rate', 1e-4))
        self.max_grad_norm: Optional[float] = None
        if 'gradient_clipping' in training_cfg:
            try:
                clip_val = float(training_cfg.get('gradient_clipping', 0.0))
                if clip_val > 0:
                    self.max_grad_norm = clip_val
            except (TypeError, ValueError):
                self.max_grad_norm = None

        self.use_ema = bool(training_cfg.get('use_ema', True))
        self.ema_decay = float(training_cfg.get('ema_decay', 0.999))
        self.ema_state: Dict[str, torch.Tensor] = {}
        self._ema_backup: Optional[Dict[str, torch.Tensor]] = None
        if self.use_ema:
            self._init_ema()

        # 从配置文件读取损失权重
        loss_weights: Dict[str, float] = {}
        if 'loss_weights' in training_cfg:
            loss_config = training_cfg['loss_weights']
            loss_weights = {
                'loss_ce': loss_config.get('loss_ce', 2.0),
                'loss_mask': loss_config.get('loss_mask', 5.0),
                'loss_dice': loss_config.get('loss_dice', 5.0)
            }
            eos_coef = loss_config.get('eos_coef', 0.1)
        else:
            loss_weights = {'loss_ce': 2.0, 'loss_mask': 5.0, 'loss_dice': 5.0}
            eos_coef = 0.1

        # 🔧 专家建议：从配置文件加载推理参数，便于调优
        self.mask_annealing_cfg: Dict[str, Any] = {}
        if isinstance(training_cfg.get('mask_annealing'), dict):
            self.mask_annealing_cfg = training_cfg['mask_annealing']

        if 'inference' in training_cfg:
            inference_config = training_cfg['inference']
            self.objectness_threshold = float(inference_config.get('objectness_threshold', 0.1))
            self.top_k_queries = inference_config.get('top_k_queries', 100)
            self.mask_binary_threshold = float(inference_config.get('mask_binary_threshold', 0.3))
            self.min_area_ratio = float(inference_config.get('min_area_ratio', 0.0005))
        else:
            # 默认推理参数
            self.objectness_threshold = 0.1
            self.top_k_queries = 100
            self.mask_binary_threshold = 0.3
            self.min_area_ratio = 0.0005

        # 默认开启 objectness 监控，可在配置中关闭
        self.monitor_objectness = True
        metrics_cfg = training_cfg.get('metrics', {})
        if isinstance(metrics_cfg, dict):
            self.monitor_objectness = bool(metrics_cfg.get('monitor_objectness', True))

        auto_adjust_cfg = training_cfg.get('auto_adjust', {}) if isinstance(training_cfg.get('auto_adjust'), dict) else {}
        self.auto_adjust_enabled = bool(auto_adjust_cfg.get('enabled', False))
        self.auto_adjust_cfg = auto_adjust_cfg
        self.auto_target_conf = float(auto_adjust_cfg.get('target_mean_conf', 0.2))
        self.auto_ce_max = float(auto_adjust_cfg.get('ce_weight_max', 3.5))
        self.auto_mask_min = float(auto_adjust_cfg.get('mask_weight_min', 3.0))
        self.auto_mask_max = float(auto_adjust_cfg.get('mask_weight_max', 6.0))
        self.auto_lr_decay = float(auto_adjust_cfg.get('lr_decay', 0.7))
        self.auto_min_head_lr = float(auto_adjust_cfg.get('min_head_lr', self.base_lr * 0.3))
        self.auto_min_kept = float(auto_adjust_cfg.get('min_kept_queries', 3.0))
        self.auto_max_kept = float(auto_adjust_cfg.get('max_kept_queries', 8.0))
        self.auto_enable_mask_anneal = bool(auto_adjust_cfg.get('enable_mask_annealing', True))
        self.auto_enable_mask_anneal_conf = float(auto_adjust_cfg.get('enable_mask_anneal_conf', 0.25))
        self.auto_mask_anneal_span = int(auto_adjust_cfg.get('mask_anneal_span', 50))
        self.auto_mask_loss_patience = int(auto_adjust_cfg.get('mask_loss_patience', 4))
        self.min_objectness_threshold = float(auto_adjust_cfg.get('min_objectness_threshold', 0.0))
        self.min_mask_threshold = float(auto_adjust_cfg.get('min_mask_threshold', 0.0))
        self.objectness_threshold = max(self.min_objectness_threshold, float(self.objectness_threshold))
        self.mask_binary_threshold = max(self.min_mask_threshold, float(self.mask_binary_threshold))

        self.auto_state: Dict[str, Any] = {
            'mask_loss_history': deque(maxlen=max(3, self.auto_mask_loss_patience + 1)),
            'mean_conf_history': deque(maxlen=5),
            'kept_history': deque(maxlen=5),
            'mask_anneal_active': False,
            'mask_anneal_start_epoch': None,
        }

        validation_cfg = training_cfg.get('validation', {}) if isinstance(training_cfg.get('validation'), dict) else {}
        max_batches_cfg = validation_cfg.get('max_batches')
        self.max_val_batches: Optional[int] = None
        if max_batches_cfg is not None:
            try:
                max_batches_val = int(max_batches_cfg)
                self.max_val_batches = max_batches_val if max_batches_val > 0 else None
            except (TypeError, ValueError):
                self.max_val_batches = None

        retrieval_cfg = training_cfg.get('retrieval_monitor', {}) if isinstance(training_cfg.get('retrieval_monitor'), dict) else {}
        self.enable_retrieval_monitor = bool(retrieval_cfg.get('enabled', False))
        self.retrieval_fuse_mode = str(retrieval_cfg.get('fuse', 'concat'))

        # 根据模型类型选择损失函数
        self.loss_requires_full_outputs: bool = False

        if (hasattr(model, 'head_type') and model.head_type == 'eomt') or hasattr(model, 'use_eomt_wrapper'):
            layer_weights = None
            if 'loss_weights' in training_cfg:
                layer_weights = training_cfg['loss_weights'].get('layer_weights')

            self.criterion = model.head.get_loss_function(layer_weights=layer_weights)
            if isinstance(self.criterion, EoMTLoss):
                self.criterion.weight_dict.update(loss_weights)
            self.use_eomt_loss = True
            print(f"✓ 真正EoMT多层损失配置: {self.criterion.weight_dict}")
            if layer_weights:
                print(f"✓ Layer权重: {layer_weights}")
        else:
            if hasattr(model, 'head_type') and model.head_type == 'mask2former':
                self.criterion = model.get_loss_function(loss_weights=loss_weights)
                self.loss_requires_full_outputs = True
            elif hasattr(model, 'get_loss_function'):
                try:
                    self.criterion = model.get_loss_function(loss_weights=loss_weights)
                except NotImplementedError:
                    self.criterion = InstanceLoss(
                        cls_weight=float(loss_weights.get('loss_ce', 2.0)),
                        dice_weight=float(loss_weights.get('loss_dice', 5.0)),
                        bce_weight=float(loss_weights.get('loss_mask', 5.0)),
                    )
                self.loss_requires_full_outputs = bool(
                    getattr(self.criterion, 'expects_full_outputs', False)
                )
            else:
                self.criterion = InstanceLoss(
                    cls_weight=float(loss_weights.get('loss_ce', 2.0)),
                    dice_weight=float(loss_weights.get('loss_dice', 5.0)),
                    bce_weight=float(loss_weights.get('loss_mask', 5.0)),
                )
                self.loss_requires_full_outputs = bool(
                    getattr(self.criterion, 'expects_full_outputs', False)
                )
            self.use_eomt_loss = False

        # Optional: set by external controller if available

    def train_one_epoch(self, loader: DataLoader, epoch: int, total_epochs: Optional[int] = None) -> Dict[str, float]:
        self.model.train()

        data_logger = logging.getLogger('training')

        if hasattr(self.model, 'head_type') and self.model.head_type == 'eomt':
            if self.auto_adjust_enabled and self.auto_state.get('mask_anneal_active'):
                self._apply_auto_mask_annealing(epoch)
            elif total_epochs is not None and self.mask_annealing_cfg.get('enabled', False):
                if hasattr(self.model.head, 'set_mask_annealing'):
                    strategy = self.mask_annealing_cfg.get('strategy', 'linear')
                    start_epoch = int(self.mask_annealing_cfg.get('start_epoch', 0))
                    end_epoch = self.mask_annealing_cfg.get('end_epoch', total_epochs)
                    self.model.head.set_mask_annealing(
                        epoch,
                        total_epochs,
                        annealing_type=strategy,
                        start_epoch=start_epoch,
                        end_epoch=end_epoch,
                    )

        total_loss = 0.0
        steps = 0
        logging_loss_ce = 0.0
        logging_loss_mask = 0.0
        logging_loss_dice = 0.0
        pbar = tqdm(loader, desc=f"Train Epoch {epoch+1}", leave=False)

        for batch in pbar:
            images = batch['image'].to(self.device, non_blocking=True)
            masks_list = batch['masks']  # list of [K_i,H,W] tensors
            labels_list = batch['labels']  # list of [K_i] tensors

            if not torch.isfinite(images).all():
                data_logger.warning(
                    "NaN/Inf detected in input images at epoch %d step %d; skipping batch",
                    epoch,
                    steps,
                )
                continue

            invalid_targets = False
            for m, l in zip(masks_list, labels_list):
                if isinstance(m, torch.Tensor) and not torch.isfinite(m.float()).all():
                    invalid_targets = True
                    break
                if isinstance(l, torch.Tensor) and not torch.isfinite(l.float()).all():
                    invalid_targets = True
                    break
            if invalid_targets:
                data_logger.warning(
                    "NaN/Inf detected in target masks or labels at epoch %d step %d; skipping batch",
                    epoch,
                    steps,
                )
                continue

            self.optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=self.use_mixed_precision):
                outputs = self.model(images)

            outputs_valid = True
            if isinstance(outputs, dict):
                for key, value in outputs.items():
                    tensors = []
                    if isinstance(value, torch.Tensor):
                        tensors.append(value)
                    elif isinstance(value, (list, tuple)):
                        tensors.extend([v for v in value if isinstance(v, torch.Tensor)])
                    for tensor in tensors:
                        if not torch.isfinite(tensor).all():
                            data_logger.warning(
                                "NaN/Inf detected in model outputs (%s) at epoch %d step %d; skipping batch",
                                key,
                                epoch,
                                steps,
                            )
                            outputs_valid = False
                            break
                    if not outputs_valid:
                        break
            elif isinstance(outputs, torch.Tensor) and not torch.isfinite(outputs).all():
                data_logger.warning(
                    "NaN/Inf detected in model outputs at epoch %d step %d; skipping batch",
                    epoch,
                    steps,
                )
                outputs_valid = False

            if not outputs_valid:
                self.optimizer.zero_grad(set_to_none=True)
                continue

            with autocast(enabled=self.use_mixed_precision):
                if self.use_eomt_loss:
                    targets = []
                    for i in range(len(masks_list)):
                        targets.append({
                            'labels': labels_list[i].to(self.device),
                            'masks': masks_list[i].to(self.device)
                        })
                    loss_dict = self.criterion(outputs, targets)
                    loss = loss_dict['total_loss']

                    if steps % 10 == 0:
                        for loss_name, loss_value in loss_dict.items():
                            if loss_name != 'total_loss' and torch.isfinite(loss_value):
                                print(f"      - {loss_name}: {loss_value.item():.6f}")
                    logging_loss_ce += float(loss_dict.get('loss_ce', 0.0))
                    logging_loss_mask += float(loss_dict.get('loss_mask', 0.0))
                    logging_loss_dice += float(loss_dict.get('loss_dice', 0.0))
                else:
                    if self.loss_requires_full_outputs:
                        targets_list = []
                        for i in range(len(masks_list)):
                            targets_list.append({
                                'labels': labels_list[i].to(self.device),
                                'masks': masks_list[i].to(self.device)
                            })
                        loss_dict = self.criterion(outputs, targets_list)
                        loss = loss_dict['loss_total']
                        logging_loss_ce += float(loss_dict.get('loss_ce', 0.0))
                        logging_loss_mask += float(loss_dict.get('loss_mask', 0.0))
                        logging_loss_dice += float(loss_dict.get('loss_dice', 0.0))
                    else:
                        targets = {'masks': masks_list, 'labels': labels_list}
                        loss = self.criterion(outputs['class_logits'], outputs['mask_logits'], targets)
                        logging_loss_ce += float(loss.detach().item())

            # NaN/Inf guard
            if not torch.isfinite(loss):
                logging.getLogger('training').warning("Non-finite loss encountered; skipping step")
                self.optimizer.zero_grad(set_to_none=True)
                continue

            self.scaler.scale(loss).backward()

            # Unscale immediately after backward
            self.scaler.unscale_(self.optimizer)

            grad_norm = None
            raw_grad_norm = None
            # Gradient clipping if configured
            if self.max_grad_norm is not None and self.max_grad_norm > 0:
                grad_norm_tensor = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=float(self.max_grad_norm)
                )
                if torch.isfinite(grad_norm_tensor):
                    raw_grad_norm = float(grad_norm_tensor)
                    grad_norm = min(raw_grad_norm, float(self.max_grad_norm))

            if grad_norm is None:
                grads = [p.grad.detach().norm(2) for p in self.model.parameters() if p.grad is not None]
                if grads:
                    grad_norm = torch.norm(torch.stack(grads), 2).item()
                    raw_grad_norm = grad_norm

            if grad_norm is not None:
                logger_grad = logging.getLogger('training')
                base = float(self.max_grad_norm) if self.max_grad_norm else 5.0
                threshold = base * 5.0
                severe_threshold = base * 10.0
                # Log clipping status at the configured interval
                if raw_grad_norm is not None and self.max_grad_norm and steps % 1000 == 0:
                    logger_grad.info(
                        "Grad norm status @ step %d: raw=%.3f, clipped=%.3f",
                        steps,
                        raw_grad_norm,
                        grad_norm,
                    )
                if grad_norm > severe_threshold:
                    logger_grad.warning(
                        "Grad norm spike: %.3f at step %d", grad_norm, steps
                    )
                elif grad_norm > threshold and steps % 500 == 0:
                    logger_grad.info(
                        "Grad norm elevated: %.3f (step %d)", grad_norm, steps
                    )

            self.scaler.step(self.optimizer)
            self.scaler.update()

            if self.use_ema:
                self._update_ema()

            # Fixed: Step scheduler if available
            if self.scheduler is not None:
                self.scheduler.step()

            step_loss = float(loss.detach().item())
            total_loss += step_loss
            steps += 1

            # No additional grad norm logging here to avoid duplicate entries

            # Enhanced per-step loss display - Fix: Clear intermediate tensors for memory
            postfix = {'loss': f"{step_loss:.4f}"}
            if self.use_eomt_loss and hasattr(self.model, 'head') and hasattr(self.model.head, 'mask_controller'):
                postfix['mask_str'] = f"{self.model.head.mask_controller.strength:.2f}"
            pbar.set_postfix(postfix, refresh=False)

            # Fix: Clear GPU cache periodically to prevent memory buildup
            if steps % 1000 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

        avg_loss = total_loss / max(steps, 1)
        head_lr = next((group['lr'] for group in self.optimizer.param_groups if group.get('name') == 'head'), self.optimizer.param_groups[-1]['lr'])

        logger = logging.getLogger('training')
        avg_loss_ce = float('nan')
        avg_loss_mask = float('nan')
        avg_loss_dice = float('nan')
        if self.use_eomt_loss:
            avg_loss_ce = logging_loss_ce / max(steps, 1)
            avg_loss_mask = logging_loss_mask / max(steps, 1)
            avg_loss_dice = logging_loss_dice / max(steps, 1)
            logger.info(
                f"Epoch {epoch+1}: train_loss={avg_loss:.4f} "
                f"(ce={avg_loss_ce:.4f}, mask={avg_loss_mask:.4f}, dice={avg_loss_dice:.4f}) "
                f"lr_head={head_lr:.6f}"
            )
        else:
            logger.info(f"Epoch {epoch+1}: train_loss={avg_loss:.4f} lr_head={head_lr:.6f}")

        epoch_stats = {'loss': avg_loss}
        if self.use_eomt_loss:
            epoch_stats.update({
                'loss_ce': avg_loss_ce,
                'loss_mask': avg_loss_mask,
                'loss_dice': avg_loss_dice,
            })
        return epoch_stats

    def auto_adjust_after_epoch(self, train_stats: Dict[str, float], val_metrics: Dict[str, float], epoch: int, total_epochs: int) -> None:
        if not self.auto_adjust_enabled:
            return

        logger = logging.getLogger('training')
        mask_loss = train_stats.get('loss_mask')
        if mask_loss is not None and math.isfinite(mask_loss):
            self.auto_state['mask_loss_history'].append(float(mask_loss))

        mean_conf = val_metrics.get('mean_conf')
        if mean_conf is not None and math.isfinite(mean_conf):
            self.auto_state['mean_conf_history'].append(float(mean_conf))

        avg_kept = val_metrics.get('avg_kept')
        if avg_kept is not None and math.isfinite(avg_kept):
            self.auto_state['kept_history'].append(float(avg_kept))

        # Learning rate decay when mask loss keeps rising
        mask_hist = self.auto_state['mask_loss_history']
        if len(mask_hist) >= self.auto_mask_loss_patience:
            if all(mask_hist[-i] > mask_hist[-i - 1] for i in range(1, self.auto_mask_loss_patience)):
                if self._decay_learning_rates():
                    logger.info("AutoAdjust: mask loss rising, decayed learning rates")
                    mask_hist.clear()

        # Adjust classification weight if confidence too low
        if self.use_eomt_loss and mean_conf is not None and math.isfinite(mean_conf):
            current_ce = float(self.criterion.weight_dict.get('loss_ce', 2.0))
            ce_adjust_active = self.auto_adjust_cfg.get('enable_ce_adjust', True)
            rebalancing_active = self.auto_adjust_cfg.get('enable_rebalance', True)
            if ce_adjust_active and mean_conf < self.auto_target_conf - 0.05 and current_ce < self.auto_ce_max:
                new_ce = min(self.auto_ce_max, current_ce + 0.2)
                if new_ce > current_ce:
                    self.criterion.weight_dict['loss_ce'] = new_ce
                    logger.info(f"AutoAdjust: increased loss_ce weight to {new_ce:.2f} (mean_conf={mean_conf:.3f})")
            elif (
                rebalancing_active
                and mean_conf > self.auto_target_conf + 0.1
                and mask_loss is not None
                and math.isfinite(mask_loss)
                and mask_loss > 1.0
            ):
                mask_w = float(self.criterion.weight_dict.get('loss_mask', 4.0))
                dice_w = float(self.criterion.weight_dict.get('loss_dice', 4.0))
                if mask_w < self.auto_mask_max:
                    new_mask = min(self.auto_mask_max, mask_w + 0.2)
                    self.criterion.weight_dict['loss_mask'] = new_mask
                    logger.info(f"AutoAdjust: increased loss_mask weight to {new_mask:.2f}")
                if dice_w < self.auto_mask_max:
                    new_dice = min(self.auto_mask_max, dice_w + 0.2)
                    self.criterion.weight_dict['loss_dice'] = new_dice
                    logger.info(f"AutoAdjust: increased loss_dice weight to {new_dice:.2f}")

        # Adjust inference thresholds for next validation
        if avg_kept is not None and math.isfinite(avg_kept):
            current_obj = float(getattr(self, 'objectness_threshold', 0.02))
            current_mask = float(getattr(self, 'mask_binary_threshold', 0.08))
            current_map = float(val_metrics.get('mAP') or 0.0)

            if current_map < 0.01:
                new_obj = max(self.min_objectness_threshold, current_obj - 0.01)
                new_mask = max(self.min_mask_threshold, current_mask - 0.02)
                if new_obj < current_obj or new_mask < current_mask:
                    self.objectness_threshold = new_obj
                    self.mask_binary_threshold = new_mask
                    logger.info(
                        f"AutoAdjust: mAP={current_map:.3f}, relaxed thresholds -> objectness={new_obj:.3f}, mask={new_mask:.3f}"
                    )
            else:
                if avg_kept < self.auto_min_kept and current_obj > self.min_objectness_threshold:
                    new_obj = max(self.min_objectness_threshold, current_obj - 0.005)
                    new_mask = max(self.min_mask_threshold, current_mask - 0.005)
                    self.objectness_threshold = new_obj
                    self.mask_binary_threshold = new_mask
                    logger.info(
                        f"AutoAdjust: relaxed thresholds -> objectness={new_obj:.3f}, mask={new_mask:.3f}"
                    )
                elif avg_kept > self.auto_max_kept and current_obj < 0.2:
                    new_obj = min(0.2, max(self.min_objectness_threshold, current_obj + 0.005))
                    new_mask = min(0.3, max(self.min_mask_threshold, current_mask + 0.005))
                    self.objectness_threshold = new_obj
                    self.mask_binary_threshold = new_mask
                    logger.info(
                        f"AutoAdjust: tightened thresholds -> objectness={new_obj:.3f}, mask={new_mask:.3f}"
                    )

        # Consider enabling mask annealing automatically
        if (
            self.use_eomt_loss
            and self.auto_enable_mask_anneal
            and not self.auto_state.get('mask_anneal_active')
            and mean_conf is not None
            and mean_conf >= self.auto_enable_mask_anneal_conf
            and mask_loss is not None
            and math.isfinite(mask_loss)
            and mask_loss < 1.2
        ):
            self.auto_state['mask_anneal_active'] = True
            self.auto_state['mask_anneal_start_epoch'] = epoch
            logger.info(
                f"AutoAdjust: enabling mask annealing from epoch {epoch+1} with span {self.auto_mask_anneal_span}"
            )

    def _decay_learning_rates(self) -> bool:
        updated = False
        for name, groups in self.param_groups_by_name.items():
            for group in groups:
                current_lr = group['lr']
                if name == 'head':
                    new_lr = max(self.auto_min_head_lr, current_lr * self.auto_lr_decay)
                elif name == 'backbone':
                    new_lr = max(self.auto_min_head_lr * 0.1, current_lr * self.auto_lr_decay)
                else:
                    new_lr = max(self.auto_min_head_lr * 0.5, current_lr * self.auto_lr_decay)
                if new_lr < current_lr - 1e-9:
                    group['lr'] = new_lr
                    group['initial_lr'] = new_lr
                    updated = True
        return updated

    def _apply_auto_mask_annealing(self, epoch: int) -> None:
        if not hasattr(self.model.head, 'mask_controller'):
            return
        start_epoch = self.auto_state.get('mask_anneal_start_epoch', epoch)
        progress = max(0.0, (epoch - start_epoch) / max(1, self.auto_mask_anneal_span))
        progress = min(progress, 1.0)
        strength = 0.5 * (1.0 + math.cos(math.pi * progress))
        self.model.head.mask_controller.set_mask_strength(float(strength))
        if progress >= 1.0:
            self.auto_state['mask_anneal_active'] = False

    def _to_coco_results(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, Any],
        image_ids: List[int],
        debug_accumulator: Optional[Dict[str, Any]] = None,
        retrieval_features: Optional[torch.Tensor] = None,
        retrieval_store: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        # 处理EoMT多层输出：使用最后一层进行验证
        # 🔥 处理Class-Agnostic版本 (专家建议)
        if isinstance(outputs['class_logits'], list):
            class_logits = outputs['class_logits'][-1]
            mask_logits = outputs['mask_logits'][-1]
        else:
            class_logits = outputs['class_logits']
            mask_logits = outputs['mask_logits']

        class_probs = class_logits.softmax(-1)
        fg_probs = class_probs[..., :-1]
        results: List[Dict[str, Any]] = []
        B, Q, h, w = mask_logits.shape
        cat_maps = batch.get('catid_map') or batch.get('idx_to_catid') or {}
        if retrieval_features is not None and retrieval_features.dim() == 3:
            retrieval_features = retrieval_features.detach().cpu()
        for b in range(B):
            probs, cls_ids = fg_probs[b].max(dim=-1)
            # 🚀 验证加速：限制mask尺寸，避免大图上采样开销
            if 'orig_size' in batch and isinstance(batch['orig_size'], list) and len(batch['orig_size']) > b:
                img_h, img_w = batch['orig_size'][b]
            else:
                img_h, img_w = batch['image'].shape[-2:]
            ml = mask_logits[b]
            if (h, w) != (img_h, img_w):
                ml = torch.nn.functional.interpolate(ml.unsqueeze(0), size=(img_h, img_w), mode='bilinear', align_corners=False).squeeze(0)
            sigm = torch.sigmoid(ml)  # [Q,H,W]
            # 🔧 专家建议：使用配置文件中的推理阈值，便于调优
            score_thresh = max(self.min_objectness_threshold, float(getattr(self, 'objectness_threshold', 0.02)))
            top_k = getattr(self, 'top_k_queries', min(100, Q))         # 从配置加载或默认100
            mask_bin_thresh = max(self.min_mask_threshold, float(getattr(self, 'mask_binary_threshold', 0.08)))
            min_area_ratio = getattr(self, 'min_area_ratio', 0.0005)     # 从配置加载或默认0.0005

            # Rank queries by classification confidence
            scores = probs
            k = min(top_k, scores.numel())
            if k <= 0:
                continue
            top_idx = torch.topk(scores, k=k).indices.tolist()

            kept_masks: List[np.ndarray] = []
            kept_cats: List[int] = []
            kept_scores: List[float] = []

            debug_this_batch = (b < 3)
            filtered_counts = {'score': 0, 'area_zero': 0, 'area_small': 0, 'background': 0, 'nms': 0}

            # Precompute binary masks lazily per query when needed
            for q in top_idx:
                score = float(scores[q].cpu().item())
                if score < score_thresh:
                    filtered_counts['score'] += 1
                    continue
                m = (sigm[q] > mask_bin_thresh).float().cpu().numpy().astype(np.uint8)
                area = int(m.sum())
                if area == 0:
                    filtered_counts['area_zero'] += 1
                    # 🔍 调试：检查mask为零的原因
                    if debug_this_batch and filtered_counts['area_zero'] <= 3:
                        sigmoid_max = float(sigm[q].max().cpu())
                        sigmoid_mean = float(sigm[q].mean().cpu())
                        print(f"   ❌ Mask{q}为空: sigmoid范围[{sigmoid_mean:.3f}, {sigmoid_max:.3f}], 阈值={mask_bin_thresh}")
                    continue
                if area / float(img_h * img_w) < min_area_ratio:
                    filtered_counts['area_small'] += 1
                    continue
                cls_idx = int(cls_ids[q].cpu().item())
                cat_map = {}
                if isinstance(cat_maps, (list, tuple)):
                    if b < len(cat_maps):
                        cat_map = cat_maps[b]
                elif isinstance(cat_maps, dict):
                    cat_map = cat_maps
                if cls_idx not in cat_map:
                    filtered_counts['background'] += 1
                    continue
                cat_id = int(cat_map.get(cls_idx, cls_idx))
                # 🚀 快速NMS优化：限制比较数量，避免O(N²)复杂度
                suppress = False
                max_nms_checks = 20  # 最多检查20个已保留的mask
                check_count = 0
                for i in range(len(kept_masks)):
                    if kept_cats[i] != cat_id:
                        continue
                    check_count += 1
                    if check_count > max_nms_checks:
                        break  # 避免过多NMS计算
                    inter = (kept_masks[i] & m).sum()
                    if inter == 0:
                        continue
                    union = kept_masks[i].sum() + m.sum() - inter
                    # Fix: Add epsilon protection for IoU calculation
                    eps = 1e-8
                    iou = inter / max(union, eps)
                    if iou > 0.7:
                        suppress = True
                        break
                if suppress:
                    filtered_counts['nms'] += 1
                    continue
                # keep
                kept_masks.append(m)
                kept_cats.append(cat_id)
                kept_scores.append(score)
                if retrieval_features is not None and retrieval_store is not None:
                    try:
                        feat_vec = retrieval_features[b, q]
                        retrieval_store.append({
                            'category_id': cat_id,
                            'feature': feat_vec.clone(),
                            'score': score,
                        })
                    except Exception:
                        pass

            kept_count = len(kept_masks)

            # 🔍 简化验证统计信息
            if debug_this_batch:
                total_filtered = sum(filtered_counts.values())
                print(f"🔍 验证 - 图像{b}: 置信度[{scores.min():.3f}-{scores.max():.3f}] 保留={kept_count} 过滤={total_filtered}")
                if kept_count > 0:
                    print(f"  保留预测: 分数{min(kept_scores):.3f}-{max(kept_scores):.3f}, 类别{set(kept_cats)}")
                else:
                    print(f"  过滤原因: 背景类{filtered_counts['background']}, 区域问题{filtered_counts['area_zero']+filtered_counts['area_small']}")

            if debug_accumulator is not None:
                debug_accumulator['kept_per_image'].append(kept_count)
                debug_accumulator['filtered_score'] += filtered_counts['score']
                debug_accumulator['filtered_area'] += filtered_counts['area_zero'] + filtered_counts['area_small']
                debug_accumulator['filtered_background'] += filtered_counts['background']
                debug_accumulator['filtered_nms'] += filtered_counts['nms']
                if kept_scores:
                    debug_accumulator['fg_conf_sum'] += sum(kept_scores)
                    debug_accumulator['fg_conf_count'] += len(kept_scores)
                debug_accumulator['bg_prob_sum'] += float(class_probs[b, :, -1].mean().item())
                debug_accumulator['image_count'] += 1
                debug_accumulator['total_predictions'] += kept_count

            # Encode kept masks
            for m, cat_id, score in zip(kept_masks, kept_cats, kept_scores):
                rle = mask_encode(np.asfortranarray(m))
                rle['counts'] = rle['counts'].decode('ascii')
                result_entry = {
                    'image_id': int(image_ids[b]),
                    'category_id': cat_id,
                    'segmentation': rle,
                    'score': float(score)
                }
                results.append(result_entry)

                # 🔍 调试COCO结果格式和mask质量
                if debug_this_batch and len(results) <= 3:
                    mask_area = m.sum()
                    mask_ratio = mask_area / (img_h * img_w)
                    print(f"🔍 COCO结果样例: image_id={result_entry['image_id']}, category_id={result_entry['category_id']}, score={result_entry['score']:.3f}")
                    print(f"   Mask质量: 面积={mask_area} 像素 ({mask_ratio:.4f}%), 尺寸={img_h}x{img_w}")
        return results

    def validate(self, loader: DataLoader, coco_gt, epoch: int = 0) -> Dict[str, float]:
        self.model.eval()
        ema_swapped = False
        if self.use_ema:
            self._swap_to_ema()
            ema_swapped = True
        all_results: List[Dict[str, Any]] = []
        objectness_probs_all: List[torch.Tensor] = []
        should_monitor_objectness = bool(getattr(self, 'monitor_objectness', False))
        debug_stats = {
            'kept_per_image': [],
            'filtered_score': 0,
            'filtered_area': 0,
            'filtered_background': 0,
            'filtered_nms': 0,
            'fg_conf_sum': 0.0,
            'fg_conf_count': 0,
            'bg_prob_sum': 0.0,
            'image_count': 0,
            'total_predictions': 0,
        }
        retrieval_samples: Optional[List[Dict[str, Any]]] = None

        try:
            with torch.no_grad():
                # 🚀 验证优化：允许通过配置限制验证batch数
                max_val_batches = self.max_val_batches
                retrieval_samples = [] if self.enable_retrieval_monitor else None
                for batch_idx, batch in enumerate(tqdm(loader, desc="Validating", leave=False)):
                    if max_val_batches is not None and batch_idx >= max_val_batches:
                        print(f"⚠️ 验证优化：仅评估前 {max_val_batches} 个batch以控制时长")
                        break
                    images = batch['image'].to(self.device, non_blocking=True)
                    image_ids = batch['image_id'] if isinstance(batch['image_id'], list) else batch['image_id'].tolist()
                    outputs = self.model(images)

                    retrieval_feats = None
                    if retrieval_samples is not None and hasattr(self.model, 'head') and hasattr(self.model.head, 'get_retrieval_features'):
                        try:
                            retrieval_feats = self.model.head.get_retrieval_features(outputs, fuse=self.retrieval_fuse_mode)
                        except Exception:
                            retrieval_feats = None

                    res = self._to_coco_results(
                        outputs,
                        batch,
                        image_ids,
                        debug_accumulator=debug_stats,
                        retrieval_features=retrieval_feats,
                        retrieval_store=retrieval_samples,
                    )
                    all_results.extend(res)

                    if should_monitor_objectness:
                        logits = outputs['class_logits'][-1] if isinstance(outputs['class_logits'], list) else outputs['class_logits']
                        probs = torch.softmax(logits, dim=-1)
                        fg_probs, bg_probs = probs[..., :-1], probs[..., -1]
                        max_fg = fg_probs.max(dim=-1).values
                        objectness_probs_all.append(torch.stack([max_fg, bg_probs], dim=-1).detach().cpu())
        finally:
            if ema_swapped:
                self._restore_from_ema()
        kept_counts = debug_stats['kept_per_image']
        logger = logging.getLogger('training')
        if len(kept_counts) > 0:
            logger.info(f"Validation: avg kept predictions per image ~ {sum(kept_counts)/len(kept_counts):.2f}")

        # 🔍 专家建议：分析objectness分布 (检查是否为理想的双峰分布)
        if should_monitor_objectness and objectness_probs_all:
            stats_tensor = torch.cat(objectness_probs_all, dim=0)  # [N*B*Q, 2] -> [max_fg, bg]
            max_fg = stats_tensor[:, 0]
            bg_prob = stats_tensor[:, 1]

            mean_fg = max_fg.mean().item()
            std_fg = max_fg.std().item()
            low_conf_ratio = (max_fg < 0.3).float().mean().item()
            high_conf_ratio = (max_fg > 0.7).float().mean().item()
            middle_conf_ratio = ((max_fg >= 0.3) & (max_fg <= 0.7)).float().mean().item()

            mean_bg = bg_prob.mean().item()
            std_bg = bg_prob.std().item()

            logger.info(f"🔍 Objectness分布分析 (Epoch {epoch}):")
            logger.info(f"   - 前景最大置信度: {mean_fg:.3f} ± {std_fg:.3f}")
            logger.info(f"   - 背景平均概率: {mean_bg:.3f} ± {std_bg:.3f}")
            logger.info(f"   - 低置信度 (<0.3): {low_conf_ratio:.1%}")
            logger.info(f"   - 中等置信度 (0.3-0.7): {middle_conf_ratio:.1%}")
            logger.info(f"   - 高置信度 (>0.7): {high_conf_ratio:.1%}")

            # 判断分布健康状况
            if middle_conf_ratio > 0.6:
                logger.warning("   ⚠️ 大部分预测在中等置信度范围，模型可能仍然'困惑'")
            elif low_conf_ratio > 0.6 and high_conf_ratio > 0.2:
                logger.info("   ✅ 发现双峰分布趋势，模型学习良好")
            elif high_conf_ratio < 0.1:
                logger.info("   📈 模型还在学习中，置信度偏低是正常的")

        retrieval_metrics: Dict[str, float] = {}
        if self.enable_retrieval_monitor and retrieval_samples:
            features = torch.stack([item['feature'] for item in retrieval_samples], dim=0)
            norms = features.norm(dim=-1)
            norm_mean = float(norms.mean().item())
            norm_std = float(norms.std(unbiased=False).item()) if norms.numel() > 1 else 0.0

            class_to_feats: Dict[int, List[torch.Tensor]] = defaultdict(list)
            for sample in retrieval_samples:
                class_to_feats[sample['category_id']].append(sample['feature'])

            intra_values: List[float] = []
            centroids: Dict[int, torch.Tensor] = {}
            for cat_id, feat_list in class_to_feats.items():
                stacked = torch.stack(feat_list, dim=0)
                centroid = stacked.mean(dim=0)
                centroids[cat_id] = centroid
                if stacked.size(0) > 1:
                    intra = (stacked - centroid).norm(dim=-1).mean().item()
                    intra_values.append(intra)
            intra_mean = float(sum(intra_values) / len(intra_values)) if intra_values else 0.0

            inter_dist = 0.0
            if len(centroids) > 1:
                centroid_stack = torch.stack(list(centroids.values()), dim=0)
                centroid_stack = torch.nn.functional.normalize(centroid_stack, dim=-1)
                similarity = centroid_stack @ centroid_stack.t()
                mask = ~torch.eye(similarity.size(0), dtype=torch.bool)
                off_diag = similarity[mask]
                inter_dist = float((1.0 - off_diag).mean().item()) if off_diag.numel() > 0 else 0.0

            retrieval_metrics = {
                'retrieval_samples': len(retrieval_samples),
                'retrieval_norm_mean': norm_mean,
                'retrieval_norm_std': norm_std,
                'retrieval_intra_mean': intra_mean,
                'retrieval_inter_dist': inter_dist,
            }
            logger.info(
                "Retrieval monitor: samples=%d, norm=%.3f±%.3f, intra=%.3f, inter=%.3f",
                len(retrieval_samples),
                norm_mean,
                norm_std,
                intra_mean,
                inter_dist,
            )

        # 🔍 关键诊断：检查COCO评估输入
        print(f"🔍 COCO评估诊断:")
        print(f"   - 总预测数量: {len(all_results)}")

        if len(all_results) > 0:
            # 检查预测的类别ID分布
            pred_cat_ids = [r['category_id'] for r in all_results]
            pred_cat_count = {cat_id: pred_cat_ids.count(cat_id) for cat_id in set(pred_cat_ids)}
            print(f"   - 预测类别分布: {pred_cat_count}")

            # 检查置信度分布
            pred_scores = [r['score'] for r in all_results]
            score_stats = f"[{min(pred_scores):.3f}-{max(pred_scores):.3f}] 平均={sum(pred_scores)/len(pred_scores):.3f}"
            print(f"   - 置信度分布: {score_stats}")

            # 🔍 关键诊断：检查mask覆盖度
            sample_masks = all_results[:5]  # 前5个mask样例
            print(f"   - Mask样例分析:")
            for i, result in enumerate(sample_masks):
                # 解码RLE计算mask面积
                rle = result['segmentation']
                try:
                    # 简单估算：counts字符串长度反映复杂度
                    counts_len = len(rle['counts']) if 'counts' in rle else 0
                    print(f"     Mask{i}: score={result['score']:.3f}, RLE_size={counts_len}")
                except:
                    print(f"     Mask{i}: score={result['score']:.3f}, RLE解析失败")

            # 🔍 深度类别匹配分析
            # 检查验证集中每张图的GT分布
            val_images = set(r['image_id'] for r in all_results[:100])  # 前100张图
            gt_per_image = {}
            pred_per_image = {}

            # 统计每张图的GT类别
            for ann in coco_gt.anns.values():
                img_id = ann['image_id']
                if img_id in val_images:
                    if img_id not in gt_per_image:
                        gt_per_image[img_id] = set()
                    gt_per_image[img_id].add(ann['category_id'])

            # 统计每张图的预测类别
            for result in all_results:
                img_id = result['image_id']
                if img_id in val_images:
                    if img_id not in pred_per_image:
                        pred_per_image[img_id] = set()
                    pred_per_image[img_id].add(result['category_id'])

            # 检查图像级别的类别匹配
            image_matches = 0
            total_images = len(val_images)
            for img_id in val_images:
                gt_cats = gt_per_image.get(img_id, set())
                pred_cats = pred_per_image.get(img_id, set())
                if len(gt_cats.intersection(pred_cats)) > 0:
                    image_matches += 1

            print(f"   - 图像级别类别匹配: {image_matches}/{total_images} ({100*image_matches/max(total_images,1):.1f}%)")

            # 全局GT类别统计
            gt_cat_ids = set()
            gt_count = 0
            for ann in coco_gt.anns.values():
                gt_cat_ids.add(ann['category_id'])
                gt_count += 1
            print(f"   - GT统计: {gt_count}个标注, {len(gt_cat_ids)}个类别")

            # 检查全局类别匹配
            pred_cats = set(pred_cat_ids)
            overlap = pred_cats.intersection(gt_cat_ids)
            print(f"   - 全局类别匹配: {len(overlap)}/{len(pred_cats)} (预测类别与GT重叠)")
            print(f"   - 预测类别: {sorted(list(pred_cats))}")
            print(f"   - GT类别: {sorted(list(gt_cat_ids))[:10]}...")

            if len(overlap) == 0:
                print(f"   ❌ 严重问题：预测类别与GT类别完全不匹配！")
            elif image_matches < total_images * 0.5:  # 少于50%图像匹配
                print(f"   ⚠️ Class-Agnostic策略问题：图像级别匹配率过低 ({100*image_matches/max(total_images,1):.1f}%)")
                print(f"   🔧 建议：考虑使用更智能的类别分配策略")
            else:
                print(f"   🔍 类别匹配良好，mAP为0可能因为IoU不足或mask质量问题")

        metrics = evaluate_coco_instance(coco_gt, all_results)
        if should_monitor_objectness and objectness_probs_all:
            stats_tensor = torch.cat(objectness_probs_all, dim=0)
            metrics['mean_conf'] = float(stats_tensor[:, 0].mean().item())
            metrics['avg_bg_prob'] = float(stats_tensor[:, 1].mean().item())
        metrics['avg_kept'] = float(sum(kept_counts) / len(kept_counts)) if kept_counts else 0.0
        logger.info(
            f"Validation debug: preds={debug_stats['total_predictions']} "
            f"filtered(score={debug_stats['filtered_score']}, background={debug_stats['filtered_background']}, "
            f"area={debug_stats['filtered_area']}, nms={debug_stats['filtered_nms']}) "
            f"mean_conf={metrics.get('mean_conf', float('nan')):.3f}, mean_bg={metrics.get('avg_bg_prob', float('nan')):.3f}"
        )
        self.model.train()
        if retrieval_metrics:
            metrics.update(retrieval_metrics)
        del all_results
        torch.cuda.empty_cache()
        return metrics

    def _init_ema(self) -> None:
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    self.ema_state[name] = param.detach().clone().to(self.device)

    def _update_ema(self) -> None:
        if not self.use_ema:
            return
        decay = self.ema_decay
        one_minus_decay = 1.0 - decay
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                current = param.detach()
                ema_param = self.ema_state.get(name)
                if ema_param is None:
                    self.ema_state[name] = current.clone()
                else:
                    ema_param.mul_(decay).add_(current, alpha=one_minus_decay)

    def _swap_to_ema(self) -> None:
        if not self.use_ema:
            return
        self._ema_backup = {}
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                ema_param = self.ema_state.get(name)
                if ema_param is None:
                    continue
                self._ema_backup[name] = param.data.detach().clone()
                param.data.copy_(ema_param)

    def _restore_from_ema(self) -> None:
        if not self.use_ema or self._ema_backup is None:
            return
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                backup = self._ema_backup.get(name)
                if backup is not None:
                    param.data.copy_(backup)
        self._ema_backup = None

    def load_ema_state(self, ema_state_dict: Dict[str, torch.Tensor]) -> None:
        if not self.use_ema:
            return
        self.ema_state = {name: tensor.to(self.device) for name, tensor in ema_state_dict.items()}
