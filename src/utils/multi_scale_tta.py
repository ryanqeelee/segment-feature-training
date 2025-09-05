"""
Multi-Scale Testing and Test-Time Augmentation (TTA) for DINOv3

基于官方最佳实践的多尺度推理和测试时增强：
- 多尺度输入测试
- 翻转增强
- 旋转增强
- 结果融合策略
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict, Optional, Union
import numpy as np
from dataclasses import dataclass


@dataclass
class TTAConfig:
    """测试时增强配置"""
    # 多尺度配置
    scales: List[float] = None  # [0.8, 0.9, 1.0, 1.1, 1.2]
    
    # 翻转增强
    use_horizontal_flip: bool = True
    use_vertical_flip: bool = False
    
    # 旋转增强  
    use_rotation: bool = False
    rotation_angles: List[int] = None  # [0, 90, 180, 270]
    
    # 融合策略
    fusion_method: str = "mean"  # mean, max, weighted
    
    # 输出处理
    apply_softmax: bool = True
    
    def __post_init__(self):
        if self.scales is None:
            self.scales = [0.9, 1.0, 1.1]
        if self.rotation_angles is None:
            self.rotation_angles = [0]


class MultiScaleTTA:
    """
    多尺度测试时增强器
    
    实现DINOv3官方推荐的多尺度测试策略：
    - 支持任意尺度组合
    - 高效的内存管理
    - 多种融合策略
    """
    
    def __init__(self, config: TTAConfig):
        self.config = config
        
    def __call__(
        self, 
        model: nn.Module, 
        images: torch.Tensor,
        original_size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        """
        执行多尺度TTA推理
        
        Args:
            model: 分割模型
            images: [B, C, H, W] 输入图像
            original_size: 原始图像尺寸，用于最终resize
            
        Returns:
            [B, num_classes, H, W] 融合后的预测结果
        """
        model.eval()
        
        B, C, H, W = images.shape
        if original_size is None:
            original_size = (H, W)
        
        all_predictions = []
        
        with torch.no_grad():
            # 多尺度预测
            for scale in self.config.scales:
                scale_predictions = self._predict_at_scale(
                    model, images, scale, original_size
                )
                all_predictions.extend(scale_predictions)
        
        # 融合所有预测
        final_prediction = self._fuse_predictions(all_predictions)
        
        return final_prediction
    
    def _predict_at_scale(
        self, 
        model: nn.Module, 
        images: torch.Tensor, 
        scale: float,
        original_size: Tuple[int, int]
    ) -> List[torch.Tensor]:
        """在指定尺度下进行预测"""
        B, C, H, W = images.shape
        predictions = []
        
        # 缩放图像
        if scale != 1.0:
            scaled_h = int(H * scale)
            scaled_w = int(W * scale)
            # 确保尺寸是16的倍数（适配DINOv3的patch size）
            scaled_h = ((scaled_h + 15) // 16) * 16
            scaled_w = ((scaled_w + 15) // 16) * 16
            
            scaled_images = F.interpolate(
                images, 
                size=(scaled_h, scaled_w), 
                mode='bilinear', 
                align_corners=False
            )
        else:
            scaled_images = images
        
        # 基础预测
        base_pred = model(scaled_images)
        predictions.append(self._resize_prediction(base_pred, original_size))
        
        # 水平翻转增强
        if self.config.use_horizontal_flip:
            flipped_images = torch.flip(scaled_images, dims=[3])  # 水平翻转
            flipped_pred = model(flipped_images)
            # 翻转回来
            flipped_pred = torch.flip(flipped_pred, dims=[3])
            predictions.append(self._resize_prediction(flipped_pred, original_size))
        
        # 垂直翻转增强
        if self.config.use_vertical_flip:
            flipped_images = torch.flip(scaled_images, dims=[2])  # 垂直翻转
            flipped_pred = model(flipped_images)
            # 翻转回来
            flipped_pred = torch.flip(flipped_pred, dims=[2])
            predictions.append(self._resize_prediction(flipped_pred, original_size))
        
        # 旋转增强
        if self.config.use_rotation:
            for angle in self.config.rotation_angles:
                if angle == 0:
                    continue  # 跳过0度（已经在基础预测中）
                
                rotated_images = self._rotate_tensor(scaled_images, angle)
                rotated_pred = model(rotated_images)
                # 反向旋转
                rotated_pred = self._rotate_tensor(rotated_pred, -angle)
                predictions.append(self._resize_prediction(rotated_pred, original_size))
        
        return predictions
    
    def _resize_prediction(
        self, 
        prediction: torch.Tensor, 
        target_size: Tuple[int, int]
    ) -> torch.Tensor:
        """将预测结果resize到目标尺寸"""
        if prediction.shape[-2:] != target_size:
            prediction = F.interpolate(
                prediction,
                size=target_size,
                mode='bilinear',
                align_corners=False
            )
        return prediction
    
    def _rotate_tensor(self, tensor: torch.Tensor, angle: int) -> torch.Tensor:
        """旋转tensor"""
        if angle == 0:
            return tensor
        elif angle == 90:
            return torch.rot90(tensor, k=1, dims=[2, 3])
        elif angle == 180:
            return torch.rot90(tensor, k=2, dims=[2, 3])
        elif angle == 270:
            return torch.rot90(tensor, k=3, dims=[2, 3])
        elif angle == -90:
            return torch.rot90(tensor, k=-1, dims=[2, 3])
        elif angle == -180:
            return torch.rot90(tensor, k=-2, dims=[2, 3])
        elif angle == -270:
            return torch.rot90(tensor, k=-3, dims=[2, 3])
        else:
            raise ValueError(f"Unsupported rotation angle: {angle}")
    
    def _fuse_predictions(self, predictions: List[torch.Tensor]) -> torch.Tensor:
        """融合多个预测结果"""
        if not predictions:
            raise ValueError("No predictions to fuse")
        
        if len(predictions) == 1:
            result = predictions[0]
        else:
            # 堆叠所有预测
            stacked_preds = torch.stack(predictions, dim=0)  # [N, B, C, H, W]
            
            if self.config.fusion_method == "mean":
                result = torch.mean(stacked_preds, dim=0)
            elif self.config.fusion_method == "max":
                result = torch.max(stacked_preds, dim=0)[0]
            elif self.config.fusion_method == "weighted":
                # 简单的权重策略：基础预测权重更高
                weights = torch.tensor([2.0] + [1.0] * (len(predictions) - 1))
                weights = weights.view(-1, 1, 1, 1, 1).to(stacked_preds.device)
                weights = weights / weights.sum()
                result = torch.sum(stacked_preds * weights, dim=0)
            else:
                raise ValueError(f"Unsupported fusion method: {self.config.fusion_method}")
        
        # 应用softmax（如果需要）
        if self.config.apply_softmax:
            result = F.softmax(result, dim=1)
        
        return result


class AdaptiveScaleSelector:
    """
    自适应尺度选择器
    
    根据图像内容自动选择最优的测试尺度组合
    """
    
    def __init__(
        self,
        base_scales: List[float] = None,
        max_scales: int = 3,
        scale_step: float = 0.1
    ):
        self.base_scales = base_scales or [0.9, 1.0, 1.1]
        self.max_scales = max_scales
        self.scale_step = scale_step
    
    def select_scales(
        self, 
        images: torch.Tensor,
        complexity_threshold: float = 0.5
    ) -> List[float]:
        """
        基于图像复杂度选择测试尺度
        
        Args:
            images: 输入图像
            complexity_threshold: 复杂度阈值
            
        Returns:
            选择的尺度列表
        """
        # 计算图像复杂度（简化版本）
        complexity = self._compute_image_complexity(images)
        
        if complexity > complexity_threshold:
            # 复杂图像使用更多尺度
            return [0.8, 0.9, 1.0, 1.1, 1.2]
        else:
            # 简单图像使用基础尺度
            return self.base_scales
    
    def _compute_image_complexity(self, images: torch.Tensor) -> float:
        """
        计算图像复杂度
        基于梯度幅度的简单复杂度度量
        """
        # 转换为灰度
        if images.size(1) == 3:
            gray = 0.299 * images[:, 0] + 0.587 * images[:, 1] + 0.114 * images[:, 2]
        else:
            gray = images[:, 0]
        
        # 计算梯度
        grad_x = torch.diff(gray, dim=2)
        grad_y = torch.diff(gray, dim=1)
        
        # 计算梯度幅度
        grad_magnitude = torch.sqrt(
            F.pad(grad_x, (0, 0, 0, 1))**2 + 
            F.pad(grad_y, (0, 1, 0, 0))**2
        )
        
        # 返回平均梯度幅度作为复杂度
        complexity = grad_magnitude.mean().item()
        
        return complexity


def create_tta_predictor(
    scales: List[float] = None,
    use_horizontal_flip: bool = True,
    use_vertical_flip: bool = False,
    fusion_method: str = "mean"
) -> MultiScaleTTA:
    """
    创建TTA预测器的工厂函数
    
    Args:
        scales: 多尺度列表
        use_horizontal_flip: 是否使用水平翻转
        use_vertical_flip: 是否使用垂直翻转  
        fusion_method: 融合方法
        
    Returns:
        配置好的TTA预测器
    """
    if scales is None:
        scales = [0.9, 1.0, 1.1]  # 默认3尺度
    
    config = TTAConfig(
        scales=scales,
        use_horizontal_flip=use_horizontal_flip,
        use_vertical_flip=use_vertical_flip,
        fusion_method=fusion_method
    )
    
    return MultiScaleTTA(config)


def create_aggressive_tta_predictor() -> MultiScaleTTA:
    """创建激进的TTA预测器（更多尺度和增强）"""
    config = TTAConfig(
        scales=[0.8, 0.9, 1.0, 1.1, 1.2],
        use_horizontal_flip=True,
        use_vertical_flip=True,
        fusion_method="weighted"
    )
    
    return MultiScaleTTA(config)


def create_fast_tta_predictor() -> MultiScaleTTA:
    """创建快速TTA预测器（最少增强）"""
    config = TTAConfig(
        scales=[1.0],
        use_horizontal_flip=True,
        use_vertical_flip=False,
        fusion_method="mean"
    )
    
    return MultiScaleTTA(config)


# 测试代码
if __name__ == "__main__":
    print("Testing Multi-Scale TTA...")
    
    # 创建虚拟模型和数据
    class DummyModel(nn.Module):
        def forward(self, x):
            return torch.randn(x.size(0), 62, x.size(2), x.size(3))
    
    model = DummyModel()
    images = torch.randn(2, 3, 640, 640)
    
    # 测试不同的TTA配置
    configs = {
        "fast": create_fast_tta_predictor(),
        "standard": create_tta_predictor(),
        "aggressive": create_aggressive_tta_predictor()
    }
    
    for name, tta in configs.items():
        print(f"\nTesting {name} TTA:")
        result = tta(model, images)
        print(f"  Input: {images.shape}")
        print(f"  Output: {result.shape}")
        print(f"  Scales: {tta.config.scales}")
        print(f"  H-flip: {tta.config.use_horizontal_flip}")
    
    print("\n✅ Multi-Scale TTA test completed!")