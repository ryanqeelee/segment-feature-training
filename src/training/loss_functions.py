"""
Loss Functions for Semantic Segmentation

This module implements a comprehensive set of loss functions optimized for
62-class product segmentation using the DINOv3+UPerNet+FPN architecture.

Key Components:
- CrossEntropy Loss (主损失，处理类别不平衡)
- Dice Loss (边界优化，提升分割精度)  
- Focal Loss (困难样本聚焦，处理样本不平衡)
- Combined Loss (自动权重平衡的组合损失)

Performance Features:
- GPU加速计算，支持混合精度训练
- 类别权重自动计算，处理62类不平衡
- 内存高效实现，支持大批量训练
- 稳定的梯度计算，避免数值问题
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Tuple, Union
import numpy as np
import logging

logger = logging.getLogger(__name__)


class WeightedCrossEntropyLoss(nn.Module):
    """
    加权交叉熵损失，处理类别不平衡问题
    
    专门为MVTec-D2S 62类商品分割设计，支持：
    - 自动类别权重计算
    - 忽略特定类别 (如background)
    - 标签平滑减少过拟合
    
    Args:
        num_classes: 类别数量 (default: 62)
        class_weights: 预定义类别权重，若None则自动计算
        ignore_index: 忽略的类别索引 (default: -100)
        label_smoothing: 标签平滑参数 (default: 0.0)
        reduction: 损失缩减方式 ('mean', 'sum', 'none')
    """
    
    def __init__(self,
                 num_classes: int = 62,
                 class_weights: Optional[torch.Tensor] = None,
                 ignore_index: int = -100,
                 label_smoothing: float = 0.0,
                 reduction: str = 'mean'):
        super().__init__()
        
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing
        self.reduction = reduction
        
        # 注册类别权重
        if class_weights is not None:
            self.register_buffer('class_weights', class_weights)
        else:
            self.class_weights = None
            
        # 创建交叉熵损失
        self.ce_loss = nn.CrossEntropyLoss(
            weight=self.class_weights,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
            reduction=reduction
        )
    
    def update_class_weights(self, class_counts: torch.Tensor) -> None:
        """
        根据类别统计更新权重
        
        Args:
            class_counts: 每个类别的样本数量 [num_classes]
        """
        if class_counts.sum() == 0:
            logger.warning("All class counts are zero, using uniform weights")
            weights = torch.ones(self.num_classes)
        else:
            # 计算逆频率权重
            total_samples = class_counts.sum().float()
            weights = total_samples / (class_counts.float() + 1e-6)
            
            # 归一化权重
            weights = weights / weights.mean()
        
        self.register_buffer('class_weights', weights)
        
        # 更新交叉熵损失的权重
        self.ce_loss.weight = self.class_weights
        
        logger.info(f"Updated class weights: min={weights.min():.3f}, max={weights.max():.3f}")
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            predictions: 模型预测 [B, C, H, W]
            targets: 真实标签 [B, H, W]
            
        Returns:
            交叉熵损失值
        """
        return self.ce_loss(predictions, targets)


class DiceLoss(nn.Module):
    """
    Dice Loss for精确的边界分割
    
    特别适用于医学图像和精细物体分割，通过最大化Dice系数
    来优化分割边界的准确性。支持多类别计算。
    
    Args:
        smooth: 平滑因子，避免除零错误 (default: 1.0)
        ignore_background: 是否忽略背景类别 (default: True)
        class_weights: 各类别权重 (default: None)
        reduction: 损失缩减方式 ('mean', 'sum', 'none')
    """
    
    def __init__(self,
                 smooth: float = 1.0,
                 ignore_background: bool = True,
                 class_weights: Optional[torch.Tensor] = None,
                 reduction: str = 'mean'):
        super().__init__()
        
        self.smooth = smooth
        self.ignore_background = ignore_background
        self.reduction = reduction
        
        if class_weights is not None:
            self.register_buffer('class_weights', class_weights)
        else:
            self.class_weights = None
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        计算Dice Loss
        
        Args:
            predictions: 模型预测logits [B, C, H, W]
            targets: 真实标签 [B, H, W]
            
        Returns:
            Dice损失值 (1 - Dice系数)
        """
        # 将predictions转换为概率
        probs = F.softmax(predictions, dim=1)
        
        # 将targets转换为one-hot编码
        num_classes = predictions.shape[1]
        targets_one_hot = F.one_hot(targets, num_classes=num_classes)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()  # [B, C, H, W]
        
        # 确定要计算的类别范围
        start_class = 1 if self.ignore_background else 0
        
        dice_scores = []
        
        for c in range(start_class, num_classes):
            # 获取当前类别的预测和真实值
            pred_c = probs[:, c, :, :]  # [B, H, W]
            target_c = targets_one_hot[:, c, :, :]  # [B, H, W]
            
            # 计算交集和并集
            intersection = (pred_c * target_c).sum(dim=(1, 2))
            pred_sum = pred_c.sum(dim=(1, 2))
            target_sum = target_c.sum(dim=(1, 2))
            
            # 计算Dice系数
            dice_score = (2.0 * intersection + self.smooth) / (pred_sum + target_sum + self.smooth)
            
            # 应用类别权重
            if self.class_weights is not None:
                dice_score = dice_score * self.class_weights[c]
            
            dice_scores.append(dice_score)
        
        # 合并所有类别的Dice分数
        if len(dice_scores) > 0:
            dice_scores = torch.stack(dice_scores, dim=1)  # [B, num_valid_classes]
            
            # 计算平均Dice分数
            if self.reduction == 'mean':
                dice_loss = 1.0 - dice_scores.mean()
            elif self.reduction == 'sum':
                dice_loss = (1.0 - dice_scores).sum()
            else:  # 'none'
                dice_loss = 1.0 - dice_scores
        else:
            # 没有有效类别时返回零损失
            dice_loss = torch.tensor(0.0, device=predictions.device, requires_grad=True)
        
        return dice_loss


class FocalLoss(nn.Module):
    """
    Focal Loss for困难样本聚焦
    
    通过降低易分类样本的权重，让模型更专注于学习困难样本。
    特别适用于类别严重不平衡的场景。
    
    Args:
        alpha: 类别平衡参数，可以是标量或类别权重张量
        gamma: 聚焦参数，控制困难样本的权重 (default: 2.0)
        ignore_index: 忽略的类别索引 (default: -100)
        reduction: 损失缩减方式 ('mean', 'sum', 'none')
    """
    
    def __init__(self,
                 alpha: Union[float, torch.Tensor] = 1.0,
                 gamma: float = 2.0,
                 ignore_index: int = -100,
                 reduction: str = 'mean'):
        super().__init__()
        
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.reduction = reduction
        
        # 处理alpha参数
        if isinstance(alpha, (float, int)):
            self.alpha = alpha
        else:
            self.register_buffer('alpha', alpha)
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        计算Focal Loss
        
        Args:
            predictions: 模型预测logits [B, C, H, W]
            targets: 真实标签 [B, H, W]
            
        Returns:
            Focal损失值
        """
        # 计算交叉熵损失 (不进行reduction)
        ce_loss = F.cross_entropy(predictions, targets, 
                                 ignore_index=self.ignore_index, 
                                 reduction='none')
        
        # 计算预测概率
        pt = torch.exp(-ce_loss)
        
        # 计算alpha权重
        if hasattr(self, 'alpha') and isinstance(self.alpha, torch.Tensor):
            # 使用类别特定的alpha
            alpha_t = self.alpha.gather(0, targets.view(-1)).view_as(targets).float()
            alpha_t = alpha_t * (targets != self.ignore_index).float()
        else:
            # 使用统一的alpha
            alpha_t = self.alpha
        
        # 计算focal权重
        focal_weight = alpha_t * (1 - pt) ** self.gamma
        
        # 应用focal权重
        focal_loss = focal_weight * ce_loss
        
        # 处理忽略的像素
        valid_mask = (targets != self.ignore_index).float()
        focal_loss = focal_loss * valid_mask
        
        # 应用reduction
        if self.reduction == 'mean':
            return focal_loss.sum() / (valid_mask.sum() + 1e-6)
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:  # 'none'
            return focal_loss


class CombinedSegmentationLoss(nn.Module):
    """
    组合分割损失函数
    
    结合CrossEntropy、Dice和Focal Loss的优势：
    - CrossEntropy: 基础分类损失，处理类别不平衡
    - Dice Loss: 优化分割边界精度  
    - Focal Loss: 聚焦困难样本学习
    
    自动权重平衡确保训练稳定性和最优性能。
    
    Args:
        num_classes: 类别数量 (default: 62)
        ce_weight: CrossEntropy权重 (default: 1.0)
        dice_weight: Dice Loss权重 (default: 0.3) 
        focal_weight: Focal Loss权重 (default: 0.1)
        class_weights: 类别权重，若None则自动计算
        auto_weight_balance: 是否自动平衡各损失权重
    """
    
    def __init__(self,
                 num_classes: int = 62,
                 ce_weight: float = 1.0,
                 dice_weight: float = 0.3,
                 focal_weight: float = 0.1,
                 class_weights: Optional[torch.Tensor] = None,
                 auto_weight_balance: bool = True,
                 label_smoothing: float = 0.0):
        super().__init__()
        
        self.num_classes = num_classes
        self.auto_weight_balance = auto_weight_balance
        
        # 初始化权重
        self.register_buffer('ce_weight', torch.tensor(ce_weight))
        self.register_buffer('dice_weight', torch.tensor(dice_weight))
        self.register_buffer('focal_weight', torch.tensor(focal_weight))
        
        # 创建各个损失函数
        self.ce_loss = WeightedCrossEntropyLoss(
            num_classes=num_classes,
            class_weights=class_weights,
            label_smoothing=label_smoothing
        )
        
        self.dice_loss = DiceLoss(
            ignore_background=True,
            class_weights=class_weights
        )
        
        self.focal_loss = FocalLoss(
            alpha=class_weights if class_weights is not None else 1.0,
            gamma=2.0
        )
        
        # 用于自动权重平衡的历史损失值
        self.register_buffer('loss_history', torch.zeros(3, 100))  # 存储最近100次的损失值
        self.history_idx = 0
        
    def update_class_weights(self, class_counts: torch.Tensor) -> None:
        """更新所有损失函数的类别权重"""
        self.ce_loss.update_class_weights(class_counts)
        
        # 更新Focal Loss的alpha参数
        if class_counts.sum() > 0:
            total_samples = class_counts.sum().float()
            weights = total_samples / (class_counts.float() + 1e-6)
            weights = weights / weights.mean()
            self.focal_loss.register_buffer('alpha', weights)
    
    def _update_loss_weights(self, ce_val: float, dice_val: float, focal_val: float) -> None:
        """自动调整损失函数权重以保持平衡"""
        if not self.auto_weight_balance:
            return
        
        # 更新历史记录
        self.loss_history[0, self.history_idx % 100] = ce_val
        self.loss_history[1, self.history_idx % 100] = dice_val  
        self.loss_history[2, self.history_idx % 100] = focal_val
        self.history_idx += 1
        
        # 需要足够的历史数据才开始自动平衡
        if self.history_idx < 10:
            return
        
        # 计算各损失的平均值
        recent_steps = min(self.history_idx, 100)
        ce_mean = self.loss_history[0, :recent_steps].mean()
        dice_mean = self.loss_history[1, :recent_steps].mean()
        focal_mean = self.loss_history[2, :recent_steps].mean()
        
        # 避免除零
        if ce_mean == 0 or dice_mean == 0 or focal_mean == 0:
            return
        
        # 计算相对权重 (使损失值相近)
        base_loss = ce_mean
        dice_ratio = base_loss / dice_mean
        focal_ratio = base_loss / focal_mean
        
        # 平滑更新权重 (momentum=0.9)
        momentum = 0.9
        self.dice_weight = momentum * self.dice_weight + (1 - momentum) * dice_ratio * 0.3
        self.focal_weight = momentum * self.focal_weight + (1 - momentum) * focal_ratio * 0.1
        
        # 限制权重范围防止不稳定
        self.dice_weight = torch.clamp(self.dice_weight, 0.1, 1.0)
        self.focal_weight = torch.clamp(self.focal_weight, 0.05, 0.5)
    
    def forward(self, 
                predictions: torch.Tensor, 
                targets: torch.Tensor,
                return_components: bool = False,
                **kwargs) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        计算组合损失
        
        Args:
            predictions: 模型预测 [B, C, H, W] 或 tuple(main_pred, aux_pred)
            targets: 真实标签 [B, H, W]
            return_components: 是否返回各组件损失值
            
        Returns:
            总损失值 或 包含各组件损失的字典
        """
        # 兼容调用方：将 return_individual_losses 作为别名映射到 return_components
        if 'return_individual_losses' in kwargs:
            ril = kwargs.get('return_individual_losses')
            if isinstance(ril, bool):
                return_components = return_components or ril
        # 处理辅助预测（用于训练时的辅助损失）
        if isinstance(predictions, (tuple, list)):
            main_pred, aux_pred = predictions[0], predictions[1]
            # 辅助损失只使用交叉熵
            aux_loss = self.ce_loss(aux_pred, targets) * 0.4
        else:
            main_pred = predictions
            aux_loss = 0.0
        
        # 计算主要损失组件
        ce_loss = self.ce_loss(main_pred, targets)
        dice_loss = self.dice_loss(main_pred, targets)
        focal_loss = self.focal_loss(main_pred, targets)
        
        # 自动权重平衡
        self._update_loss_weights(ce_loss.item(), dice_loss.item(), focal_loss.item())
        
        # 计算总损失
        total_loss = (self.ce_weight * ce_loss + 
                     self.dice_weight * dice_loss + 
                     self.focal_weight * focal_loss +
                     aux_loss)
        
        if return_components:
            return {
                'total_loss': total_loss,
                'ce_loss': ce_loss,
                'dice_loss': dice_loss,
                'focal_loss': focal_loss,
                'aux_loss': aux_loss if isinstance(aux_loss, torch.Tensor) else torch.tensor(aux_loss),
                'ce_weight': self.ce_weight,
                'dice_weight': self.dice_weight,
                'focal_weight': self.focal_weight
            }
        
        return total_loss


def create_segmentation_loss(loss_type: str = "combined",
                           num_classes: int = 62,
                           class_weights: Optional[torch.Tensor] = None,
                           **kwargs) -> nn.Module:
    """
    损失函数工厂
    
    Args:
        loss_type: 损失类型 ('ce', 'dice', 'focal', 'combined')
        num_classes: 类别数量
        class_weights: 类别权重
        **kwargs: 额外参数
        
    Returns:
        配置好的损失函数
    """
    if loss_type == "ce":
        return WeightedCrossEntropyLoss(num_classes=num_classes, class_weights=class_weights, **kwargs)
    elif loss_type == "dice":
        return DiceLoss(class_weights=class_weights, **kwargs)
    elif loss_type == "focal":
        return FocalLoss(alpha=class_weights, **kwargs)
    elif loss_type == "combined":
        return CombinedSegmentationLoss(num_classes=num_classes, class_weights=class_weights, **kwargs)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


# Test and validation code
if __name__ == "__main__":
    # Test loss functions
    print("Testing Segmentation Loss Functions")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create test data
    batch_size, num_classes, height, width = 2, 62, 128, 128
    
    # Simulate model predictions and targets
    predictions = torch.randn(batch_size, num_classes, height, width).to(device)
    targets = torch.randint(0, num_classes, (batch_size, height, width)).to(device)
    
    # Test individual loss functions
    print("\n=== Testing Individual Loss Functions ===")
    
    # CrossEntropy Loss
    ce_loss_fn = WeightedCrossEntropyLoss(num_classes=num_classes).to(device)
    ce_loss = ce_loss_fn(predictions, targets)
    print(f"CrossEntropy Loss: {ce_loss.item():.4f}")
    
    # Dice Loss
    dice_loss_fn = DiceLoss().to(device)
    dice_loss = dice_loss_fn(predictions, targets)
    print(f"Dice Loss: {dice_loss.item():.4f}")
    
    # Focal Loss
    focal_loss_fn = FocalLoss().to(device)
    focal_loss = focal_loss_fn(predictions, targets)
    print(f"Focal Loss: {focal_loss.item():.4f}")
    
    # Combined Loss
    print("\n=== Testing Combined Loss Function ===")
    combined_loss_fn = CombinedSegmentationLoss(num_classes=num_classes).to(device)
    
    # Test with main predictions only
    total_loss = combined_loss_fn(predictions, targets)
    print(f"Combined Loss (main only): {total_loss.item():.4f}")
    
    # Test with main + auxiliary predictions
    aux_predictions = torch.randn(batch_size, num_classes, height, width).to(device)
    loss_components = combined_loss_fn((predictions, aux_predictions), targets, return_components=True)
    
    print(f"Combined Loss (with aux):")
    for key, value in loss_components.items():
        print(f"  {key}: {value.item():.4f}")
    
    # Test class weight updates
    print("\n=== Testing Class Weight Updates ===")
    class_counts = torch.randint(10, 1000, (num_classes,)).float()
    combined_loss_fn.update_class_weights(class_counts)
    
    updated_loss = combined_loss_fn(predictions, targets)
    print(f"Loss after weight update: {updated_loss.item():.4f}")
    
    # Test factory function
    print("\n=== Testing Loss Factory ===")
    factory_loss = create_segmentation_loss("combined", num_classes=num_classes).to(device)
    factory_result = factory_loss(predictions, targets)
    print(f"Factory-created loss: {factory_result.item():.4f}")
    
    print("\n✅ Loss functions test completed successfully!")
    
    # Performance test
    print("\n=== Performance Test ===")
    import time
    
    num_iterations = 100
    start_time = time.time()
    
    for _ in range(num_iterations):
        loss = combined_loss_fn(predictions, targets)
        loss.backward(retain_graph=True)
    
    elapsed_time = time.time() - start_time
    print(f"Average time per iteration: {elapsed_time/num_iterations*1000:.2f}ms")
    
    if device.type == 'cuda':
        memory_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
        print(f"Peak GPU memory usage: {memory_mb:.1f}MB")