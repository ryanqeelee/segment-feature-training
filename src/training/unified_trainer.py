"""
统一训练器

支持EoMT和传统模型的统一训练接口，自动适配不同的损失函数和参数组。

Author: AI Assistant
Date: 2025-09-09
"""

import os
import time
from collections import defaultdict
from typing import Dict, List, Optional, Any, Union
import warnings

import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from torch.utils.data import DataLoader

from eval.coco_instance_eval import evaluate_coco_instance
from pycocotools.mask import encode as mask_encode
import numpy as np

from ..config.eomt_config import UnifiedConfig, EoMTModelConfig
from ..models.instance.eomt_model import EoMTModel
from .instance_trainer import InstanceLoss  # 传统损失函数


class UnifiedTrainer:
    """
    统一训练器
    
    自动检测模型类型并使用相应的损失函数和优化策略。
    支持EoMT和传统模型的无缝切换。
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: UnifiedConfig,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        scaler: Optional[GradScaler] = None
    ):
        self.model = model
        self.config = config
        self.optimizer = optimizer
        self.device = device
        self.scaler = scaler or GradScaler(enabled=config.training.use_mixed_precision)
        
        # 检测模型类型并设置相应的处理器
        self.is_eomt_model = isinstance(model, EoMTModel)
        
        if self.is_eomt_model:
            # EoMT模型：使用内置损失函数
            self.criterion = None  # EoMT模型自带损失计算
            print("✅ Using EoMT model with integrated loss computation")
        else:
            # 传统模型：使用外部损失函数
            self.criterion = InstanceLoss()
            print("✅ Using legacy model with external loss computation")
        
        # 梯度裁剪配置
        self.max_grad_norm = config.training.gradient_clipping if config.training.gradient_clipping > 0 else None
        
        # 训练统计
        self.training_epoch = 0
    
    def train_one_epoch(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()
        self.training_epoch = epoch
        
        # 如果是EoMT模型，设置当前epoch（用于掩码退火）
        if self.is_eomt_model:
            self.model.set_training_epoch(epoch)
        
        total_losses = defaultdict(float)
        steps = 0
        
        pbar = tqdm(loader, desc=f"Train Epoch {epoch+1}", leave=False)
        
        for batch in pbar:
            images = batch['image'].to(self.device, non_blocking=True)
            
            # 准备目标数据
            if self.is_eomt_model:
                # EoMT模型需要标准格式的targets
                targets = self._prepare_eomt_targets(batch)
            else:
                # 传统模型使用原始格式
                targets = {
                    'masks': batch['masks'],
                    'labels': batch['labels']
                }
            
            self.optimizer.zero_grad(set_to_none=True)
            
            with autocast(enabled=self.config.training.use_mixed_precision):
                if self.is_eomt_model:
                    # EoMT模型自动计算损失
                    outputs = self.model(images, targets=targets)
                    
                    # 提取损失（EoMT模型在训练时自动添加损失到输出中）
                    total_loss = outputs.get('loss', None)
                    if total_loss is None:
                        # 如果没有总损失，尝试手动计算
                        loss_dict = {k: v for k, v in outputs.items() if k.startswith('loss_')}
                        if loss_dict:
                            total_loss = sum(loss_dict.values())
                        else:
                            raise RuntimeError("No loss found in EoMT model output")
                    
                    # 记录各项损失
                    for key, value in outputs.items():
                        if key.startswith('loss_'):
                            total_losses[key] += float(value.detach().item())
                    
                else:
                    # 传统模型使用外部损失计算
                    outputs = self.model(images)
                    total_loss = self.criterion(
                        outputs['class_logits'], 
                        outputs['mask_logits'], 
                        targets
                    )
                
                # 总损失记录
                total_losses['total_loss'] += float(total_loss.detach().item())
            
            # NaN/Inf检测
            if not torch.isfinite(total_loss):
                import logging
                logging.getLogger('training').warning("Non-finite loss encountered; skipping step")
                self.optimizer.zero_grad(set_to_none=True)
                continue
            
            # 反向传播
            self.scaler.scale(total_loss).backward()
            
            # 梯度裁剪
            if self.max_grad_norm is not None:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    max_norm=float(self.max_grad_norm)
                )
            
            # 优化器步进
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            steps += 1
            
            # 更新进度条
            step_loss = float(total_loss.detach().item())
            if self.is_eomt_model and 'loss_mask' in outputs:
                # EoMT模型显示主要损失组件
                mask_loss = float(outputs['loss_mask'].detach().item())
                cls_loss = float(outputs.get('loss_class', 0).detach().item())
                pbar.set_postfix({
                    'total': f"{step_loss:.4f}",
                    'mask': f"{mask_loss:.4f}",
                    'cls': f"{cls_loss:.4f}"
                }, refresh=False)
            else:
                pbar.set_postfix({'loss': f"{step_loss:.4f}"}, refresh=False)
        
        # 返回平均损失
        avg_losses = {k: v / max(steps, 1) for k, v in total_losses.items()}
        return avg_losses
    
    def _prepare_eomt_targets(self, batch: Dict[str, Any]) -> List[Dict[str, torch.Tensor]]:
        """为EoMT模型准备标准格式的targets"""
        batch_size = len(batch['masks'])
        targets = []
        
        for i in range(batch_size):
            masks = batch['masks'][i]  # [K, H, W]
            labels = batch['labels'][i]  # [K]
            
            # 转换为COCO格式
            target = {
                'labels': labels.to(self.device),
                'masks': masks.to(self.device)
            }
            
            # 添加其他可能需要的字段
            if 'boxes' in batch:
                target['boxes'] = batch['boxes'][i].to(self.device)
            
            targets.append(target)
        
        return targets
    
    def _to_coco_results(
        self, 
        outputs: Dict[str, torch.Tensor], 
        batch: Dict[str, Any], 
        image_ids: List[int]
    ) -> List[Dict[str, Any]]:
        """转换预测结果为COCO格式"""
        results = []
        
        if self.is_eomt_model:
            # EoMT模型的输出格式
            if 'pred_logits' in outputs and 'pred_masks' in outputs:
                # 标准EoMT输出格式
                class_probs = outputs['pred_logits'].softmax(-1)  # [B, Q, C]
                mask_logits = outputs['pred_masks']  # [B, Q, H, W]
            else:
                # 兼容旧格式
                class_probs = outputs.get('class_logits', outputs.get('pred_logits')).softmax(-1)
                mask_logits = outputs.get('mask_logits', outputs.get('pred_masks'))
        else:
            # 传统模型格式
            class_probs = outputs['class_logits'].softmax(-1)
            mask_logits = outputs['mask_logits']
        
        B, Q, *_ = mask_logits.shape
        
        for b in range(B):
            probs, cls_ids = class_probs[b].max(dim=-1)  # [Q]
            
            # 获取原始图像尺寸
            if 'orig_size' in batch and isinstance(batch['orig_size'], list) and len(batch['orig_size']) > b:
                img_h, img_w = batch['orig_size'][b]
            else:
                img_h, img_w = batch['image'].shape[-2:]
            
            # 调整掩码尺寸
            ml = mask_logits[b]
            if ml.shape[-2:] != (img_h, img_w):
                ml = torch.nn.functional.interpolate(
                    ml.unsqueeze(0), 
                    size=(img_h, img_w), 
                    mode='bilinear', 
                    align_corners=False
                ).squeeze(0)
            
            masks = (torch.sigmoid(ml) > 0.3).float().cpu().numpy()
            
            for q in range(Q):
                score = float(probs[q].cpu().item())
                if score < 0.01:
                    continue
                
                mask = masks[q].astype(np.uint8)
                if mask.sum() == 0:
                    continue
                
                rle = mask_encode(np.asfortranarray(mask))
                rle['counts'] = rle['counts'].decode('ascii')
                
                # 类别ID映射
                cat_map = batch.get('catid_map') or batch.get('idx_to_catid') or {}
                cls_idx = int(cls_ids[q].cpu().item())
                
                results.append({
                    'image_id': int(image_ids[b]),
                    'category_id': int(cat_map.get(cls_idx, cls_idx)),
                    'segmentation': rle,
                    'score': score
                })
        
        return results
    
    def validate(self, loader: DataLoader, coco_gt) -> Dict[str, float]:
        """验证模型"""
        self.model.eval()
        all_results = []
        kept_counts = []
        
        with torch.no_grad():
            for batch in tqdm(loader, desc="Validating", leave=False):
                images = batch['image'].to(self.device, non_blocking=True)
                image_ids = batch['image_id'] if isinstance(batch['image_id'], list) else batch['image_id'].tolist()
                
                # 推理
                if self.is_eomt_model:
                    # EoMT模型推理时不需要targets
                    outputs = self.model(images)
                else:
                    outputs = self.model(images)
                
                # 转换结果
                results = self._to_coco_results(outputs, batch, image_ids)
                all_results.extend(results)
                kept_counts.append(len(results) // max(len(image_ids), 1))
        
        # 记录验证统计
        if kept_counts:
            import logging
            avg_kept = sum(kept_counts) / len(kept_counts)
            logging.getLogger('training').info(f"Validation: avg kept predictions per image ~ {avg_kept:.2f}")
        
        # COCO评估
        metrics = evaluate_coco_instance(coco_gt, all_results)
        return metrics
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        if hasattr(self.model, 'get_model_info'):
            model_info = self.model.get_model_info()
        else:
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            model_info = {
                'model_name': 'Unknown',
                'total_parameters': total_params,
                'trainable_parameters': trainable_params
            }
        
        # 添加训练器信息
        model_info.update({
            'trainer_type': 'UnifiedTrainer',
            'model_type': 'EoMT' if self.is_eomt_model else 'Legacy',
            'mixed_precision': self.config.training.use_mixed_precision,
            'gradient_clipping': self.max_grad_norm,
            'architecture': self.config.architecture
        })
        
        return model_info


# 向后兼容的训练器创建函数
def create_trainer(
    model: nn.Module,
    config: Union[UnifiedConfig, Dict[str, Any]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[GradScaler] = None
) -> UnifiedTrainer:
    """
    创建统一训练器
    
    Args:
        model: 模型实例
        config: 配置对象或字典
        optimizer: 优化器
        device: 设备
        scaler: 混合精度scaler
        
    Returns:
        训练器实例
    """
    if isinstance(config, dict):
        # 如果是字典，转换为UnifiedConfig
        from ..config.eomt_config import ConfigManager
        config = ConfigManager._parse_yaml_config(config)
    
    return UnifiedTrainer(model, config, optimizer, device, scaler)


def create_legacy_compatible_trainer(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[GradScaler] = None,
    gradient_clipping: float = 0.5,
    use_mixed_precision: bool = True
):
    """
    创建向后兼容的训练器（用于替换原有的InstanceTrainer）
    
    Args:
        model: 模型实例
        optimizer: 优化器
        device: 设备
        scaler: 混合精度scaler
        gradient_clipping: 梯度裁剪阈值
        use_mixed_precision: 是否使用混合精度
        
    Returns:
        训练器实例
    """
    from ..config.eomt_config import UnifiedConfig, TrainingConfig
    
    # 创建最小配置
    config = UnifiedConfig()
    config.training = TrainingConfig(
        gradient_clipping=gradient_clipping,
        use_mixed_precision=use_mixed_precision
    )
    
    # 检测模型类型
    if isinstance(model, EoMTModel):
        config.architecture = 'eomt'
    else:
        config.architecture = 'legacy'
    
    return UnifiedTrainer(model, config, optimizer, device, scaler)


# 导出
__all__ = [
    'UnifiedTrainer',
    'create_trainer',
    'create_legacy_compatible_trainer'
]