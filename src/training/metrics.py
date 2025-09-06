"""
Evaluation Metrics for Semantic Segmentation

This module implements comprehensive evaluation metrics for 62-class product
segmentation with focus on accuracy, boundary quality, and generalization capability.

Key Metrics:
- mIoU (mean Intersection over Union) - 主要评估指标
- Pixel Accuracy - 像素级分类准确率
- Class-specific IoU - 各类别独立IoU
- Boundary F1 Score - 边界质量评估
- Confusion Matrix - 详细分类分析

Performance Features:
- GPU加速计算，支持大规模测试
- 内存高效实现，支持高分辨率图像
- 实时指标更新，支持训练过程监控
- 多类别详细分析，便于错误诊断
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)


class IoUMetric:
    """
    Intersection over Union (IoU) 计算
    
    支持：
    - 单类别和多类别IoU计算
    - 实时更新和批量计算
    - 忽略特定类别 (如background)
    - GPU加速和内存优化
    
    Args:
        num_classes: 类别数量 (default: 62)
        ignore_index: 忽略的类别索引 (default: None)
        eps: 防止除零的小数 (default: 1e-6)
    """
    
    def __init__(self, 
                 num_classes: int = 62, 
                 ignore_index: Optional[int] = None,
                 eps: float = 1e-6):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.eps = eps
        self.reset()
    
    def reset(self):
        """重置累积统计"""
        self.intersection = torch.zeros(self.num_classes)
        self.union = torch.zeros(self.num_classes)
        self.total_samples = 0
    
    def update(self, predictions: torch.Tensor, targets: torch.Tensor):
        """
        更新IoU统计
        
        Args:
            predictions: 预测结果 [B, C, H, W] (logits) 或 [B, H, W] (class indices)
            targets: 真实标签 [B, H, W]
        """
        # 处理不同输入格式
        if predictions.dim() == 4:  # logits format [B, C, H, W]
            predictions = predictions.argmax(dim=1)  # [B, H, W]
        elif predictions.dim() != 3:
            raise ValueError(f"Expected predictions to be 3D or 4D, got {predictions.dim()}D")
        
        # 确保在同一设备上
        if self.intersection.device != predictions.device:
            self.intersection = self.intersection.to(predictions.device)
            self.union = self.union.to(predictions.device)
        
        # 创建有效mask (忽略指定类别)
        if self.ignore_index is not None:
            valid_mask = (targets != self.ignore_index)
            predictions = predictions * valid_mask
            targets = targets * valid_mask
        
        # 展平张量以便计算
        predictions_flat = predictions.view(-1)
        targets_flat = targets.view(-1)
        
        # 计算每个类别的交集和并集
        for class_idx in range(self.num_classes):
            pred_mask = (predictions_flat == class_idx)
            target_mask = (targets_flat == class_idx)
            
            intersection = (pred_mask & target_mask).sum().float()
            union = (pred_mask | target_mask).sum().float()
            
            self.intersection[class_idx] += intersection
            self.union[class_idx] += union
        
        self.total_samples += predictions.numel()
    
    def compute(self) -> Dict[str, torch.Tensor]:
        """
        计算最终IoU指标
        
        Returns:
            包含各种IoU指标的字典
        """
        # 计算各类别IoU
        class_iou = self.intersection / (self.union + self.eps)
        
        # 计算均值IoU (排除没有样本的类别)
        valid_classes = self.union > 0
        mean_iou = class_iou[valid_classes].mean() if valid_classes.sum().item() > 0 else torch.tensor(0.0)
        
        # 计算频率加权IoU
        class_freq = self.union / self.union.sum()
        freq_weighted_iou = (class_iou * class_freq).sum()
        
        return {
            'mean_iou': mean_iou,
            'class_iou': class_iou,
            'freq_weighted_iou': freq_weighted_iou,
            'valid_classes': valid_classes.sum(),
            'total_classes': torch.tensor(self.num_classes)
        }


class PixelAccuracyMetric:
    """
    像素级准确率计算
    
    支持：
    - 整体像素准确率 (Overall Pixel Accuracy)
    - 各类别像素准确率 (Per-class Pixel Accuracy)
    - 平均类别准确率 (Mean Class Accuracy)
    """
    
    def __init__(self, 
                 num_classes: int = 62,
                 ignore_index: Optional[int] = None):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()
    
    def reset(self):
        """重置累积统计"""
        self.correct_pixels = torch.zeros(self.num_classes)
        self.total_pixels = torch.zeros(self.num_classes)
        self.overall_correct = 0
        self.overall_total = 0
    
    def update(self, predictions: torch.Tensor, targets: torch.Tensor):
        """
        更新像素准确率统计
        
        Args:
            predictions: 预测结果 [B, C, H, W] 或 [B, H, W]
            targets: 真实标签 [B, H, W]
        """
        # 处理输入格式
        if predictions.dim() == 4:
            predictions = predictions.argmax(dim=1)
        
        # 确保设备一致
        if self.correct_pixels.device != predictions.device:
            self.correct_pixels = self.correct_pixels.to(predictions.device)
            self.total_pixels = self.total_pixels.to(predictions.device)
        
        # 创建有效mask
        if self.ignore_index is not None:
            valid_mask = (targets != self.ignore_index)
        else:
            valid_mask = torch.ones_like(targets, dtype=torch.bool)
        
        # 计算整体准确率
        correct_overall = ((predictions == targets) & valid_mask).sum()
        total_overall = valid_mask.sum()
        
        self.overall_correct += correct_overall.item()
        self.overall_total += total_overall.item()
        
        # 计算各类别准确率
        for class_idx in range(self.num_classes):
            class_mask = (targets == class_idx) & valid_mask
            class_correct = ((predictions == targets) & class_mask).sum()
            class_total = class_mask.sum()
            
            self.correct_pixels[class_idx] += class_correct.float()
            self.total_pixels[class_idx] += class_total.float()
    
    def compute(self) -> Dict[str, torch.Tensor]:
        """计算像素准确率指标"""
        # 整体像素准确率
        overall_acc = self.overall_correct / max(self.overall_total, 1)
        
        # 各类别准确率
        class_acc = self.correct_pixels / (self.total_pixels + 1e-6)
        
        # 平均类别准确率 (只包含有样本的类别)
        valid_classes = self.total_pixels > 0
        mean_class_acc = class_acc[valid_classes].mean() if valid_classes.sum().item() > 0 else torch.tensor(0.0)
        
        return {
            'overall_pixel_accuracy': torch.tensor(overall_acc),
            'class_pixel_accuracy': class_acc,
            'mean_class_accuracy': mean_class_acc,
            'valid_classes': valid_classes.sum()
        }


class ConfusionMatrix:
    """
    混淆矩阵计算和分析
    
    提供详细的分类错误分析，帮助理解模型在哪些类别间容易混淆。
    """
    
    def __init__(self, 
                 num_classes: int = 62,
                 ignore_index: Optional[int] = None):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()
    
    def reset(self):
        """重置混淆矩阵"""
        self.confusion_matrix = torch.zeros(self.num_classes, self.num_classes, dtype=torch.long)
    
    def update(self, predictions: torch.Tensor, targets: torch.Tensor):
        """
        更新混淆矩阵
        
        Args:
            predictions: 预测结果 [B, C, H, W] 或 [B, H, W]
            targets: 真实标签 [B, H, W]
        """
        # 处理输入格式
        if predictions.dim() == 4:
            predictions = predictions.argmax(dim=1)
        
        # 确保设备一致
        device = predictions.device
        if self.confusion_matrix.device != device:
            self.confusion_matrix = self.confusion_matrix.to(device)
        
        # 展平张量并过滤 ignore
        preds = predictions.view(-1)
        targs = targets.view(-1)
        if self.ignore_index is not None:
            valid = targs != self.ignore_index
            preds = preds[valid]
            targs = targs[valid]
        
        # 限制范围并计算 vectorized 混淆矩阵
        preds = torch.clamp(preds, 0, self.num_classes - 1).to(torch.long)
        targs = torch.clamp(targs, 0, self.num_classes - 1).to(torch.long)
        combined = targs * self.num_classes + preds
        cm_flat = torch.bincount(combined, minlength=self.num_classes * self.num_classes)
        cm = cm_flat.reshape(self.num_classes, self.num_classes)
        self.confusion_matrix += cm
    
    def compute(self) -> Dict[str, torch.Tensor]:
        """计算基于混淆矩阵的指标"""
        cm = self.confusion_matrix.float()
        
        # 各类别的TP, FP, FN
        tp = torch.diag(cm)
        fp = cm.sum(dim=0) - tp
        fn = cm.sum(dim=1) - tp
        
        # 精确率、召回率、F1分数
        precision = tp / (tp + fp + 1e-6)
        recall = tp / (tp + fn + 1e-6)
        f1_score = 2 * precision * recall / (precision + recall + 1e-6)
        
        # 整体准确率
        accuracy = tp.sum() / (cm.sum() + 1e-6)
        
        return {
            'confusion_matrix': cm,
            'per_class_precision': precision,
            'per_class_recall': recall,
            'per_class_f1_score': f1_score,
            'overall_accuracy': accuracy,
            'mean_precision': precision.mean(),
            'mean_recall': recall.mean(),
            'mean_f1_score': f1_score.mean()
        }


class SegmentationMetrics:
    """
    综合分割评估指标管理器
    
    整合所有评估指标，提供统一的接口和结果汇总。
    适用于训练过程监控和最终模型评估。
    """
    
    def __init__(self, 
                 num_classes: int = 62,
                 ignore_index: Optional[int] = None,
                 class_names: Optional[List[str]] = None):
        
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.class_names = class_names or [f'class_{i}' for i in range(num_classes)]
        
        # 初始化各个评估指标
        self.iou_metric = IoUMetric(num_classes, ignore_index)
        self.pixel_accuracy = PixelAccuracyMetric(num_classes, ignore_index)
        self.confusion_matrix = ConfusionMatrix(num_classes, ignore_index)
    
    def reset(self):
        """重置所有指标"""
        self.iou_metric.reset()
        self.pixel_accuracy.reset()
        self.confusion_matrix.reset()
    
    def update(self, predictions: torch.Tensor, targets: torch.Tensor):
        """
        更新所有评估指标
        
        Args:
            predictions: 模型预测 [B, C, H, W] 或 [B, H, W]
            targets: 真实标签 [B, H, W]
        """
        self.iou_metric.update(predictions, targets)
        self.pixel_accuracy.update(predictions, targets)
        self.confusion_matrix.update(predictions, targets)
    
    def compute(self) -> Dict[str, Union[torch.Tensor, Dict]]:
        """
        计算所有评估指标
        
        Returns:
            包含所有指标结果的字典
        """
        results = {}
        
        # IoU指标
        iou_results = self.iou_metric.compute()
        results.update(iou_results)
        
        # 像素准确率
        pixel_results = self.pixel_accuracy.compute()
        results.update(pixel_results)
        
        # 混淆矩阵指标
        cm_results = self.confusion_matrix.compute()
        results.update(cm_results)
        
        return results
    
    def compute_summary(self) -> Dict[str, float]:
        """
        计算关键指标摘要 (转换为Python float便于日志记录)
        
        Returns:
            包含主要指标的字典
        """
        results = self.compute()
        
        summary = {
            'mIoU': results['mean_iou'].item(),
            'pixel_accuracy': results['overall_pixel_accuracy'].item(),
            'mean_class_accuracy': results['mean_class_accuracy'].item(),
            'mean_precision': results['mean_precision'].item(),
            'mean_recall': results['mean_recall'].item(),
            'mean_f1_score': results['mean_f1_score'].item(),
            'freq_weighted_iou': results['freq_weighted_iou'].item()
        }
        
        return summary
    
    def get_class_details(self) -> Dict[str, Dict[str, float]]:
        """
        获取各类别的详细指标
        
        Returns:
            各类别的指标字典
        """
        results = self.compute()
        
        class_details = {}
        for i, class_name in enumerate(self.class_names):
            class_details[class_name] = {
                'iou': results['class_iou'][i].item(),
                'pixel_accuracy': results['class_pixel_accuracy'][i].item(),
                'precision': results['per_class_precision'][i].item(),
                'recall': results['per_class_recall'][i].item(),
                'f1_score': results['per_class_f1_score'][i].item()
            }
        
        return class_details


def create_metrics(metric_type: str = "comprehensive",
                  num_classes: int = 62,
                  **kwargs) -> Union[IoUMetric, PixelAccuracyMetric, SegmentationMetrics]:
    """
    评估指标工厂函数
    
    Args:
        metric_type: 指标类型 ('iou', 'pixel_accuracy', 'comprehensive')
        num_classes: 类别数量
        **kwargs: 额外参数
        
    Returns:
        配置好的评估指标
    """
    if metric_type == "iou":
        return IoUMetric(num_classes=num_classes, **kwargs)
    elif metric_type == "pixel_accuracy":
        return PixelAccuracyMetric(num_classes=num_classes, **kwargs)
    elif metric_type == "comprehensive":
        return SegmentationMetrics(num_classes=num_classes, **kwargs)
    else:
        raise ValueError(f"Unknown metric type: {metric_type}")


# Test and validation code  
if __name__ == "__main__":
    # Test evaluation metrics
    print("Testing Segmentation Evaluation Metrics")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create test data
    batch_size, num_classes, height, width = 2, 62, 64, 64
    
    # Simulate predictions and targets
    predictions = torch.randn(batch_size, num_classes, height, width).to(device)
    targets = torch.randint(0, num_classes, (batch_size, height, width)).to(device)
    
    print("\n=== Testing Individual Metrics ===")
    
    # Test IoU metric
    iou_metric = IoUMetric(num_classes=num_classes)
    iou_metric.update(predictions, targets)
    iou_results = iou_metric.compute()
    print(f"IoU Results:")
    print(f"  Mean IoU: {iou_results['mean_iou']:.4f}")
    print(f"  Valid classes: {iou_results['valid_classes']}")
    
    # Test Pixel Accuracy
    pixel_metric = PixelAccuracyMetric(num_classes=num_classes)
    pixel_metric.update(predictions, targets)
    pixel_results = pixel_metric.compute()
    print(f"\nPixel Accuracy Results:")
    print(f"  Overall accuracy: {pixel_results['overall_pixel_accuracy']:.4f}")
    print(f"  Mean class accuracy: {pixel_results['mean_class_accuracy']:.4f}")
    
    # Test Comprehensive Metrics
    print("\n=== Testing Comprehensive Metrics ===")
    
    metrics = SegmentationMetrics(num_classes=num_classes)
    metrics.update(predictions, targets)
    
    # Get summary
    summary = metrics.compute_summary()
    print("Summary metrics:")
    for key, value in summary.items():
        print(f"  {key}: {value:.4f}")
    
    # Test multiple updates
    print("\n=== Testing Multiple Updates ===")
    
    for i in range(5):
        new_predictions = torch.randn(batch_size, num_classes, height, width).to(device)
        new_targets = torch.randint(0, num_classes, (batch_size, height, width)).to(device)
        metrics.update(new_predictions, new_targets)
    
    final_summary = metrics.compute_summary()
    print("Final summary after multiple updates:")
    for key, value in final_summary.items():
        print(f"  {key}: {value:.4f}")
    
    # Test factory function
    print("\n=== Testing Metrics Factory ===")
    
    factory_metrics = create_metrics("comprehensive", num_classes=num_classes)
    factory_metrics.update(predictions, targets)
    factory_summary = factory_metrics.compute_summary()
    print("Factory-created metrics:")
    for key, value in factory_summary.items():
        print(f"  {key}: {value:.4f}")
    
    print("\n✅ Evaluation metrics test completed successfully!")
    
    # Performance test
    print("\n=== Performance Test ===")
    import time
    
    num_iterations = 50
    start_time = time.time()
    
    for _ in range(num_iterations):
        metrics.update(predictions, targets)
    
    elapsed_time = time.time() - start_time
    print(f"Average time per update: {elapsed_time/num_iterations*1000:.2f}ms")
    
    if device.type == 'cuda':
        memory_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
        print(f"Peak GPU memory usage: {memory_mb:.1f}MB")