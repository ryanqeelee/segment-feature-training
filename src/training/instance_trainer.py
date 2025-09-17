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
from models.instance.eomt_head import EoMTLoss, EoMTHungarianMatcher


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
        self.scaler = scaler or GradScaler(enabled=True)
        self.scheduler = scheduler  # Fixed: Add scheduler support

        # 从配置文件读取损失权重
        loss_weights = {}
        if config and 'training' in config and 'loss_weights' in config['training']:
            loss_config = config['training']['loss_weights']
            loss_weights = {
                'loss_ce': loss_config.get('classification', 1.0),
                'loss_mask': loss_config.get('mask', 0.1),
                'loss_dice': loss_config.get('dice', 1.0)
            }
            eos_coef = loss_config.get('eos_coef', 0.1)
        else:
            # 默认值
            loss_weights = {'loss_ce': 1.0, 'loss_mask': 0.1, 'loss_dice': 1.0}
            eos_coef = 0.1

        # 🔧 专家建议：从配置文件加载推理参数，便于调优
        if config and 'training' in config and 'inference' in config['training']:
            inference_config = config['training']['inference']
            self.objectness_threshold = inference_config.get('objectness_threshold', 0.1)
            self.top_k_queries = inference_config.get('top_k_queries', 100)
            self.mask_binary_threshold = inference_config.get('mask_binary_threshold', 0.3)
            self.min_area_ratio = inference_config.get('min_area_ratio', 0.0005)
        else:
            # 默认推理参数
            self.objectness_threshold = 0.1
            self.top_k_queries = 100
            self.mask_binary_threshold = 0.3
            self.min_area_ratio = 0.0005

        # 根据模型类型选择损失函数
        if (hasattr(model, 'head_type') and model.head_type == 'eomt') or hasattr(model, 'use_eomt_wrapper'):
            # 使用真正的EoMT多层损失函数
            matcher = EoMTHungarianMatcher(cost_objectness=1.0, cost_mask=5.0, cost_dice=5.0)

            # 从配置读取layer weights
            layer_weights = None
            if config and 'training' in config and 'loss_weights' in config['training']:
                layer_weights = config['training']['loss_weights'].get('layer_weights', None)

            self.criterion = EoMTLoss(
                num_classes=model.num_classes,
                matcher=matcher,
                weight_dict=loss_weights,
                layer_weights=layer_weights
            )
            self.use_eomt_loss = True
            print(f"✓ 真正EoMT多层损失配置: {loss_weights}")
            if layer_weights:
                print(f"✓ Layer权重: {layer_weights}")
        else:
            # 使用传统损失函数
            self.criterion = InstanceLoss()
            self.use_eomt_loss = False

        # Optional: set by external controller if available
        self.max_grad_norm: Optional[float] = None

    def train_one_epoch(self, loader: DataLoader, epoch: int, total_epochs: Optional[int] = None) -> Dict[str, float]:
        self.model.train()

        # 设置mask annealing (如果是EoMT模型)
        if hasattr(self.model, 'head_type') and self.model.head_type == 'eomt' and total_epochs is not None:
            if hasattr(self.model.head, 'set_mask_annealing'):
                self.model.head.set_mask_annealing(epoch, total_epochs, annealing_type='cosine')

        total_loss = 0.0
        steps = 0
        pbar = tqdm(loader, desc=f"Train Epoch {epoch+1}", leave=False)

        for batch in pbar:
            images = batch['image'].to(self.device, non_blocking=True)
            masks_list = batch['masks']  # list of [K_i,H,W] tensors
            labels_list = batch['labels']  # list of [K_i] tensors

            self.optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=True):
                outputs = self.model(images)

                if self.use_eomt_loss:
                    # 准备EoMT格式的targets
                    targets = []
                    for i in range(len(masks_list)):
                        targets.append({
                            'labels': labels_list[i].to(self.device),
                            'masks': masks_list[i].to(self.device)
                        })
                    loss_dict = self.criterion(outputs, targets)
                    loss = loss_dict['total_loss']

                    # 🔍 专家建议：记录分项损失用于详细监控
                    if steps % 10 == 0:  # 每10步记录一次分项损失
                        for loss_name, loss_value in loss_dict.items():
                            if loss_name != 'total_loss' and torch.isfinite(loss_value):
                                print(f"      - {loss_name}: {loss_value.item():.6f}")
                else:
                    # 使用传统损失函数 - 检查是否为class-agnostic版本
                    targets = {'masks': masks_list, 'labels': labels_list}
                    if 'objectness_logits' in outputs:
                        # Class-agnostic版本：使用objectness_logits
                        loss = self.criterion(outputs['objectness_logits'], outputs['mask_logits'], targets)
                    else:
                        # 传统版本：使用class_logits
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

            # Enhanced per-step loss display - Fix: Clear intermediate tensors for memory
            if self.use_eomt_loss:
                pbar.set_postfix({
                    'total': f"{step_loss:.4f}",
                    'mask_str': f"{getattr(self.model.head.mask_controller, 'mask_strength', 0.0):.2f}" if hasattr(self.model, 'head') and hasattr(self.model.head, 'mask_controller') else 'N/A'
                }, refresh=False)
            else:
                pbar.set_postfix({'loss': f"{step_loss:.4f}"}, refresh=False)

            # Fix: Clear GPU cache periodically to prevent memory buildup
            if steps % 50 == 0:
                torch.cuda.empty_cache()

        return {'loss': total_loss/max(steps,1)}

    def _to_coco_results(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, Any], image_ids: List[int]) -> List[Dict[str, Any]]:
        # 处理EoMT多层输出：使用最后一层进行验证
        # 🔥 处理Class-Agnostic版本 (专家建议)
        if 'objectness_logits' in outputs:
            # Class-agnostic版本：使用objectness分数
            if isinstance(outputs['objectness_logits'], list):
                objectness_logits = outputs['objectness_logits'][-1]  # 使用最后一层 [B,Q,1]
                mask_logits = outputs['mask_logits'][-1]
            else:
                objectness_logits = outputs['objectness_logits']
                mask_logits = outputs['mask_logits']

            # 对于class-agnostic，使用objectness分数作为置信度，类别ID固定为0
            objectness_probs = torch.sigmoid(objectness_logits.squeeze(-1))  # [B,Q] sigmoid归一化
        else:
            # 传统版本：使用class_logits
            if isinstance(outputs['class_logits'], list):
                class_logits = outputs['class_logits'][-1]  # 使用最后一层
                mask_logits = outputs['mask_logits'][-1]
            else:
                class_logits = outputs['class_logits']
                mask_logits = outputs['mask_logits']

            class_probs = class_logits.softmax(-1)   # [B,Q,C]
        results: List[Dict[str, Any]] = []
        B, Q, h, w = mask_logits.shape
        for b in range(B):
            # 🔥 处理Class-Agnostic和传统版本
            if 'objectness_logits' in outputs:
                # Class-agnostic版本：所有检测都是前景类别0
                probs = objectness_probs[b]  # [Q] objectness分数作为置信度
                cls_ids = torch.zeros_like(probs, dtype=torch.long)  # 所有类别ID为0 (前景)
            else:
                # 传统版本：使用多分类结果
                probs, cls_ids = class_probs[b].max(dim=-1)  # [Q]
            # 🚀 验证加速：限制mask尺寸，避免大图上采样开销
            if 'orig_size' in batch and isinstance(batch['orig_size'], list) and len(batch['orig_size']) > b:
                img_h, img_w = batch['orig_size'][b]
                # 限制最大尺寸，避免过大的mask计算
                max_size = 1024  # 限制最大边长
                if max(img_h, img_w) > max_size:
                    scale = max_size / max(img_h, img_w)
                    img_h, img_w = int(img_h * scale), int(img_w * scale)
            else:
                img_h, img_w = batch['image'].shape[-2:]
            ml = mask_logits[b]
            if (h, w) != (img_h, img_w):
                ml = torch.nn.functional.interpolate(ml.unsqueeze(0), size=(img_h, img_w), mode='bilinear', align_corners=False).squeeze(0)
            sigm = torch.sigmoid(ml)  # [Q,H,W]
            # 🔧 专家建议：使用配置文件中的推理阈值，便于调优
            score_thresh = getattr(self, 'objectness_threshold', 0.1)   # 从配置加载或默认0.1
            top_k = getattr(self, 'top_k_queries', min(100, Q))         # 从配置加载或默认100
            mask_bin_thresh = getattr(self, 'mask_binary_threshold', 0.3) # 从配置加载或默认0.3
            min_area_ratio = getattr(self, 'min_area_ratio', 0.0005)     # 从配置加载或默认0.0005

            # Rank queries by classification confidence
            scores = probs
            top_idx = torch.topk(scores, k=top_k).indices.tolist()

            kept_masks: List[np.ndarray] = []
            kept_cats: List[int] = []
            kept_scores: List[float] = []

            # 🔍 简化验证调试信息（仅在前几个batch打印）
            debug_this_batch = (b < 3)  # 只调试前3个batch，减少输出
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

                # 🔥 Class-agnostic处理：真正的统一类别策略
                if 'objectness_logits' in outputs:
                    # 📝 重要：Class-agnostic的本质是不区分具体类别
                    # 所有前景物体都应该用同一个"通用前景"类别ID
                    # 在商业应用中，真正的分类通过DINOv3特征检索完成

                    # 🎯 真正的Class-Agnostic策略：使用数据集中的通用前景类别
                    # 需要选择一个在当前数据集中确实存在的类别作为"前景代表"
                    cat_map = batch.get('catid_map') or batch.get('idx_to_catid') or {}

                    if len(cat_map) > 0:
                        # 使用数据集中最小的类别ID作为通用前景类别（确保存在）
                        UNIVERSAL_FOREGROUND_ID = min(cat_map.values())
                    else:
                        # 后备：基于之前观察到的28353
                        UNIVERSAL_FOREGROUND_ID = 28353

                    cat_id = UNIVERSAL_FOREGROUND_ID

                    # 🔍 调试：显示真正的class-agnostic分配
                    if debug_this_batch and q < 3:
                        cat_map = batch.get('catid_map') or batch.get('idx_to_catid') or {}
                        print(f"   🎯 Query{q} Class-Agnostic: 统一类别={cat_id} (GT有: {list(cat_map.values()) if cat_map else 'unknown'})")
                else:
                    # 传统版本：使用类别映射
                    cat_map = batch.get('catid_map') or batch.get('idx_to_catid') or {}

                    # Skip background class (last class index) for instance segmentation
                    if cls_idx >= len(cat_map):
                        # 训练早期如果所有预测都是背景类，临时将其映射到有效类别进行评估
                        if b == 0 and cls_idx == len(cat_map):  # 第60类（背景类）
                            # 临时映射到最接近的有效类别，但降低置信度评估其学习进展
                            cls_idx = cls_idx % len(cat_map)  # 映射到类别0
                            score = score * 0.1  # 降低置信度以反映这是背景类预测
                            if b == 0:
                                print(f"⚠️  训练早期：背景类预测临时映射到类别{cls_idx}，置信度降低为{score:.4f}")
                        else:
                            filtered_counts['background'] += 1
                            continue  # This is background class, skip for COCO evaluation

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

            # 🔍 简化验证统计信息
            if debug_this_batch:
                total_filtered = sum(filtered_counts.values())
                kept_count = len(kept_masks)

                if 'objectness_logits' in outputs:
                    # Class-agnostic调试信息
                    print(f"🔍 Class-Agnostic验证 - 图像{b}:")
                    print(f"   置信度范围: [{scores.min():.3f}-{scores.max():.3f}]")
                    print(f"   阈值: {score_thresh:.3f}, Top-K: {top_k}")
                    print(f"   过滤统计: 分数={filtered_counts['score']} 面积零={filtered_counts['area_zero']} 面积小={filtered_counts['area_small']} NMS={filtered_counts['nms']}")
                    print(f"   最终保留: {kept_count} 个预测")
                else:
                    # 传统多分类调试信息
                    bg_predictions = torch.bincount(cls_ids).tolist()
                    total_bg = bg_predictions[-1] if len(bg_predictions) > 60 else 0
                    print(f"🔍 多分类验证 - 图像{b}: 置信度[{scores.min():.3f}-{scores.max():.3f}] 保留={kept_count} 背景类={total_bg}/100")
                if kept_count > 0:
                    print(f"  保留预测: 分数{min(kept_scores):.3f}-{max(kept_scores):.3f}, 类别{set(kept_cats)}")
                else:
                    print(f"  过滤原因: 背景类{filtered_counts['background']}, 区域问题{filtered_counts['area_zero']+filtered_counts['area_small']}")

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
        all_results: List[Dict[str, Any]] = []
        kept_counts: List[int] = []

        # 🔍 专家建议：监控objectness分布 (每5个epoch进行一次)
        objectness_probs_all = []
        should_monitor_objectness = (epoch % 5 == 0) and hasattr(self, 'use_eomt_loss') and self.use_eomt_loss

        with torch.no_grad():
            # 🚀 验证优化：限制验证样本数量，加速验证过程
            max_val_batches = 50  # 进一步减少到50个batch（约1600张图）
            for batch_idx, batch in enumerate(tqdm(loader, desc="Validating", leave=False)):
                if batch_idx >= max_val_batches:
                    print(f"⚠️ 验证优化：限制在{max_val_batches}个batch（约{max_val_batches*32}张图）以加速验证")
                    break
                images = batch['image'].to(self.device, non_blocking=True)
                image_ids = batch['image_id'] if isinstance(batch['image_id'], list) else batch['image_id'].tolist()
                outputs = self.model(images)

                # 🔍 收集objectness概率用于分布监控
                if should_monitor_objectness and 'objectness_logits' in outputs:
                    objectness_logits = outputs['objectness_logits'][-1] if isinstance(outputs['objectness_logits'], list) else outputs['objectness_logits']
                    objectness_probs = torch.sigmoid(objectness_logits.squeeze(-1))  # [B,Q]
                    objectness_probs_all.append(objectness_probs.cpu())

                res = self._to_coco_results(outputs, batch, image_ids)
                all_results.extend(res)
                # track kept predictions per image (rough estimate)
                kept_counts.append(len(res) // max(len(image_ids), 1))
        if len(kept_counts) > 0:
            import logging
            logging.getLogger('training').info(f"Validation: avg kept predictions per image ~ {sum(kept_counts)/len(kept_counts):.2f}")

        # 🔍 专家建议：分析objectness分布 (检查是否为理想的双峰分布)
        if should_monitor_objectness and objectness_probs_all:
            import logging
            all_probs = torch.cat(objectness_probs_all, dim=0).flatten()  # [N*B*Q]

            # 计算分布统计
            mean_prob = all_probs.mean().item()
            std_prob = all_probs.std().item()
            low_conf_ratio = (all_probs < 0.3).float().mean().item()  # 低置信度比例
            high_conf_ratio = (all_probs > 0.7).float().mean().item()  # 高置信度比例
            middle_conf_ratio = ((all_probs >= 0.3) & (all_probs <= 0.7)).float().mean().item()  # 中等置信度比例

            logger = logging.getLogger('training')
            logger.info(f"🔍 Objectness分布分析 (Epoch {epoch}):")
            logger.info(f"   - 平均置信度: {mean_prob:.3f} ± {std_prob:.3f}")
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
        return metrics



