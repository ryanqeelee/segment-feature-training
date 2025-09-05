"""
Patch Consistency Loss for DINOv3

基于官方研究发现的patch一致性损失实现：
- 监控patch级别的特征一致性
- 防止微调过程中patch表示质量下降
- 保持DINOv3强大的密集特征能力
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union
import numpy as np


class PatchConsistencyLoss(nn.Module):
    """
    Patch一致性损失
    
    核心思想：
    1. 确保相邻patch的特征表示保持合理的一致性
    2. 防止过度微调导致patch级别表示质量下降
    3. 基于DINOv3原始设计保持密集特征的质量
    """
    
    def __init__(
        self,
        consistency_type: str = "cosine",  # cosine, l2, kl
        temperature: float = 0.1,
        patch_size: int = 16,
        neighbor_type: str = "spatial",  # spatial, semantic
        ignore_boundary: bool = True,
        reduction: str = "mean"
    ):
        super().__init__()
        
        self.consistency_type = consistency_type
        self.temperature = temperature
        self.patch_size = patch_size
        self.neighbor_type = neighbor_type
        self.ignore_boundary = ignore_boundary
        self.reduction = reduction
        
    def forward(
        self, 
        features: torch.Tensor,
        predictions: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        计算patch一致性损失
        
        Args:
            features: [B, D, H, W] backbone特征图
            predictions: [B, C, H, W] 分割预测（可选，用于语义一致性）
            
        Returns:
            一致性损失值
        """
        if self.neighbor_type == "spatial":
            return self._compute_spatial_consistency(features)
        elif self.neighbor_type == "semantic":
            if predictions is None:
                raise ValueError("Semantic consistency requires predictions")
            return self._compute_semantic_consistency(features, predictions)
        else:
            raise ValueError(f"Unknown neighbor_type: {self.neighbor_type}")
    
    def _compute_spatial_consistency(self, features: torch.Tensor) -> torch.Tensor:
        """计算空间邻域的patch一致性"""
        B, D, H, W = features.shape
        
        # 归一化特征
        features_norm = F.normalize(features, p=2, dim=1)
        
        if self.consistency_type == "cosine":
            return self._cosine_spatial_consistency(features_norm)
        elif self.consistency_type == "l2":
            return self._l2_spatial_consistency(features)
        else:
            raise ValueError(f"Unsupported consistency type: {self.consistency_type}")
    
    def _cosine_spatial_consistency(self, features: torch.Tensor) -> torch.Tensor:
        """基于余弦相似度的空间一致性"""
        B, D, H, W = features.shape
        
        # 计算水平和垂直邻域的相似度
        consistency_losses = []
        
        # 水平邻域 (左-右)
        if W > 1:
            left_features = features[:, :, :, :-1]   # [B, D, H, W-1]
            right_features = features[:, :, :, 1:]   # [B, D, H, W-1]
            
            # 计算余弦相似度
            cosine_sim = F.cosine_similarity(
                left_features, right_features, dim=1
            )  # [B, H, W-1]
            
            # 转换为损失（1 - similarity）
            horizontal_loss = 1.0 - cosine_sim
            consistency_losses.append(horizontal_loss)
        
        # 垂直邻域 (上-下)
        if H > 1:
            top_features = features[:, :, :-1, :]    # [B, D, H-1, W]
            bottom_features = features[:, :, 1:, :]  # [B, D, H-1, W]
            
            cosine_sim = F.cosine_similarity(
                top_features, bottom_features, dim=1
            )  # [B, H-1, W]
            
            vertical_loss = 1.0 - cosine_sim
            consistency_losses.append(vertical_loss)
        
        # 对角邻域 (可选)
        if H > 1 and W > 1:
            # 左上-右下
            top_left = features[:, :, :-1, :-1]      # [B, D, H-1, W-1]
            bottom_right = features[:, :, 1:, 1:]    # [B, D, H-1, W-1]
            
            cosine_sim = F.cosine_similarity(top_left, bottom_right, dim=1)
            diagonal_loss = 1.0 - cosine_sim
            consistency_losses.append(diagonal_loss)
        
        # 合并所有损失
        if consistency_losses:
            total_loss = torch.cat([loss.flatten() for loss in consistency_losses])
            
            if self.reduction == "mean":
                return total_loss.mean()
            elif self.reduction == "sum":
                return total_loss.sum()
            else:
                return total_loss
        else:
            return torch.tensor(0.0, device=features.device)
    
    def _l2_spatial_consistency(self, features: torch.Tensor) -> torch.Tensor:
        """基于L2距离的空间一致性"""
        B, D, H, W = features.shape
        consistency_losses = []
        
        # 水平邻域
        if W > 1:
            left_features = features[:, :, :, :-1]
            right_features = features[:, :, :, 1:]
            horizontal_loss = F.mse_loss(left_features, right_features, reduction='none')
            consistency_losses.append(horizontal_loss.mean(dim=1))  # [B, H, W-1]
        
        # 垂直邻域
        if H > 1:
            top_features = features[:, :, :-1, :]
            bottom_features = features[:, :, 1:, :]
            vertical_loss = F.mse_loss(top_features, bottom_features, reduction='none')
            consistency_losses.append(vertical_loss.mean(dim=1))  # [B, H-1, W]
        
        if consistency_losses:
            total_loss = torch.cat([loss.flatten() for loss in consistency_losses])
            
            if self.reduction == "mean":
                return total_loss.mean()
            elif self.reduction == "sum":
                return total_loss.sum()
            else:
                return total_loss
        else:
            return torch.tensor(0.0, device=features.device)
    
    def _compute_semantic_consistency(
        self, 
        features: torch.Tensor, 
        predictions: torch.Tensor
    ) -> torch.Tensor:
        """计算语义一致性（同类别patch的特征应该相似）"""
        B, D, H, W = features.shape
        B, C, H, W = predictions.shape
        
        # 获取预测的类别
        pred_classes = predictions.argmax(dim=1)  # [B, H, W]
        
        consistency_losses = []
        
        for b in range(B):
            batch_features = features[b]  # [D, H, W]
            batch_classes = pred_classes[b]  # [H, W]
            
            # 为每个类别计算内部一致性
            unique_classes = torch.unique(batch_classes)
            
            for cls in unique_classes:
                if cls == -1:  # 忽略ignore_index
                    continue
                
                # 找到属于该类别的所有patch
                class_mask = (batch_classes == cls)
                if class_mask.sum() <= 1:  # 至少需要2个patch
                    continue
                
                class_features = batch_features[:, class_mask]  # [D, N]
                
                if class_features.size(1) > 1:
                    # 计算类内特征的方差作为不一致性度量
                    feature_mean = class_features.mean(dim=1, keepdim=True)
                    feature_var = ((class_features - feature_mean) ** 2).mean()
                    consistency_losses.append(feature_var)
        
        if consistency_losses:
            total_loss = torch.stack(consistency_losses)
            return total_loss.mean()
        else:
            return torch.tensor(0.0, device=features.device)


class AdaptivePatchConsistencyLoss(nn.Module):
    """
    自适应Patch一致性损失
    
    根据训练进度动态调整一致性约束的强度
    """
    
    def __init__(
        self,
        base_loss: PatchConsistencyLoss,
        warmup_epochs: int = 10,
        max_weight: float = 1.0,
        decay_factor: float = 0.95
    ):
        super().__init__()
        
        self.base_loss = base_loss
        self.warmup_epochs = warmup_epochs
        self.max_weight = max_weight
        self.decay_factor = decay_factor
        
        self.current_epoch = 0
        self.current_weight = 0.0
    
    def update_epoch(self, epoch: int):
        """更新当前epoch，调整损失权重"""
        self.current_epoch = epoch
        
        if epoch < self.warmup_epochs:
            # 线性增长阶段
            self.current_weight = (epoch / self.warmup_epochs) * self.max_weight
        else:
            # 指数衰减阶段
            decay_epochs = epoch - self.warmup_epochs
            self.current_weight = self.max_weight * (self.decay_factor ** decay_epochs)
    
    def forward(
        self, 
        features: torch.Tensor,
        predictions: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """计算加权的patch一致性损失"""
        base_loss_value = self.base_loss(features, predictions)
        return self.current_weight * base_loss_value
    
    def get_current_weight(self) -> float:
        """获取当前损失权重"""
        return self.current_weight


class PatchConsistencyMonitor:
    """
    Patch一致性监控器
    
    跟踪训练过程中patch特征质量的变化
    """
    
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.consistency_history = []
        self.feature_quality_history = []
    
    def update(
        self, 
        features: torch.Tensor, 
        consistency_loss: float,
        epoch: int
    ):
        """更新监控数据"""
        # 计算特征质量指标
        feature_quality = self._compute_feature_quality(features)
        
        self.consistency_history.append({
            'epoch': epoch,
            'consistency_loss': consistency_loss,
            'feature_quality': feature_quality
        })
        
        # 保持窗口大小
        if len(self.consistency_history) > self.window_size:
            self.consistency_history.pop(0)
    
    def _compute_feature_quality(self, features: torch.Tensor) -> Dict[str, float]:
        """计算特征质量指标"""
        with torch.no_grad():
            B, D, H, W = features.shape
            
            # 特征多样性（标准差）
            feature_std = features.std(dim=[2, 3]).mean().item()
            
            # 特征分离度（不同patch间的差异）
            features_flat = features.view(B, D, -1)  # [B, D, HW]
            features_norm = F.normalize(features_flat, p=2, dim=1)
            
            # 计算patch间的平均余弦距离
            similarity_matrix = torch.bmm(
                features_norm.transpose(1, 2), 
                features_norm
            )  # [B, HW, HW]
            
            # 排除对角线（自相似）
            mask = torch.eye(similarity_matrix.size(1), device=features.device)
            masked_sim = similarity_matrix.masked_fill(mask.bool(), 0)
            avg_similarity = masked_sim.mean().item()
            
            return {
                'feature_diversity': feature_std,
                'inter_patch_similarity': avg_similarity,
                'feature_norm': features.norm(dim=1).mean().item()
            }
    
    def get_degradation_alert(self, threshold: float = 0.1) -> Optional[str]:
        """检查特征质量是否下降"""
        if len(self.consistency_history) < 10:
            return None
        
        # 计算最近的变化趋势
        recent_quality = [
            h['feature_quality']['feature_diversity'] 
            for h in self.consistency_history[-10:]
        ]
        
        if len(recent_quality) >= 2:
            trend = (recent_quality[-1] - recent_quality[0]) / len(recent_quality)
            
            if abs(trend) > threshold:
                if trend < 0:
                    return f"⚠️ Feature quality declining: {trend:.4f}"
                else:
                    return f"✅ Feature quality improving: {trend:.4f}"
        
        return None


def create_patch_consistency_loss(
    consistency_type: str = "cosine",
    use_adaptive: bool = True,
    warmup_epochs: int = 10
) -> Union[PatchConsistencyLoss, AdaptivePatchConsistencyLoss]:
    """
    创建patch一致性损失的工厂函数
    
    Args:
        consistency_type: 一致性计算类型
        use_adaptive: 是否使用自适应权重
        warmup_epochs: 预热轮数
        
    Returns:
        配置好的patch一致性损失
    """
    base_loss = PatchConsistencyLoss(
        consistency_type=consistency_type,
        neighbor_type="spatial",
        reduction="mean"
    )
    
    if use_adaptive:
        return AdaptivePatchConsistencyLoss(
            base_loss=base_loss,
            warmup_epochs=warmup_epochs,
            max_weight=0.1  # 较小的权重，避免影响主要训练
        )
    else:
        return base_loss


# 测试代码
if __name__ == "__main__":
    print("Testing Patch Consistency Loss...")
    
    # 创建虚拟数据
    features = torch.randn(2, 768, 40, 40)  # DINOv3 features
    predictions = torch.randn(2, 62, 40, 40)  # Segmentation predictions
    
    # 测试不同类型的一致性损失
    loss_types = ["cosine", "l2"]
    
    for loss_type in loss_types:
        print(f"\nTesting {loss_type} consistency loss:")
        
        # 空间一致性
        spatial_loss = PatchConsistencyLoss(
            consistency_type=loss_type,
            neighbor_type="spatial"
        )
        
        spatial_loss_value = spatial_loss(features)
        print(f"  Spatial consistency loss: {spatial_loss_value.item():.6f}")
        
        # 语义一致性
        semantic_loss = PatchConsistencyLoss(
            consistency_type=loss_type,
            neighbor_type="semantic"
        )
        
        semantic_loss_value = semantic_loss(features, predictions)
        print(f"  Semantic consistency loss: {semantic_loss_value.item():.6f}")
    
    # 测试自适应损失
    print(f"\nTesting adaptive consistency loss:")
    adaptive_loss = create_patch_consistency_loss(use_adaptive=True)
    
    for epoch in [0, 5, 10, 20, 50]:
        adaptive_loss.update_epoch(epoch)
        loss_value = adaptive_loss(features)
        weight = adaptive_loss.get_current_weight()
        print(f"  Epoch {epoch}: loss={loss_value.item():.6f}, weight={weight:.4f}")
    
    print("\n✅ Patch Consistency Loss test completed!")