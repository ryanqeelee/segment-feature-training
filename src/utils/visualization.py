"""
Visualization Utilities

Training visualization, prediction overlay, and metric plotting.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn.functional as F


def visualize_predictions(
    image: np.ndarray,
    predictions: torch.Tensor,
    targets: torch.Tensor,
    class_names: Optional[List[str]] = None,
    save_path: Optional[str] = None
) -> np.ndarray:
    """Visualize segmentation predictions alongside ground truth."""
    
    # Convert predictions to class indices
    pred_mask = predictions.argmax(dim=0).cpu().numpy()
    target_mask = targets.cpu().numpy()
    
    # Create color maps
    pred_colored = _apply_color_map(pred_mask)
    target_colored = _apply_color_map(target_mask)
    
    # Create visualization grid
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Ground truth
    axes[1].imshow(target_colored)
    axes[1].set_title('Ground Truth')
    axes[1].axis('off')
    
    # Predictions
    axes[2].imshow(pred_colored)
    axes[2].set_title('Predictions')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def _apply_color_map(mask: np.ndarray, num_classes: int = 62) -> np.ndarray:
    """Apply color map to segmentation mask."""
    # Create colormap
    colors = plt.cm.tab20(np.linspace(0, 1, num_classes))
    colors = (colors[:, :3] * 255).astype(np.uint8)
    
    # Apply colors to mask
    colored_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for class_id in range(num_classes):
        colored_mask[mask == class_id] = colors[class_id % len(colors)]
    
    return colored_mask


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    val_metrics: Dict[str, List[float]],
    save_path: Optional[str] = None
) -> None:
    """Plot training and validation curves."""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Loss curves
    axes[0, 0].plot(train_losses, label='Train Loss', color='blue')
    axes[0, 0].plot(val_losses, label='Val Loss', color='red')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # mIoU curve
    if 'miou' in val_metrics:
        axes[0, 1].plot(val_metrics['miou'], label='Validation mIoU', color='green')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('mIoU')
        axes[0, 1].set_title('Mean IoU')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
    
    # Pixel accuracy
    if 'pixel_accuracy' in val_metrics:
        axes[1, 0].plot(val_metrics['pixel_accuracy'], label='Pixel Accuracy', color='orange')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].set_title('Pixel Accuracy')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
    
    # Boundary F1
    if 'boundary_f1' in val_metrics:
        axes[1, 1].plot(val_metrics['boundary_f1'], label='Boundary F1', color='purple')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('F1 Score')
        axes[1, 1].set_title('Boundary F1 Score')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_class_performance(
    iou_per_class: List[float],
    class_names: Optional[List[str]] = None,
    save_path: Optional[str] = None
) -> None:
    """Plot per-class IoU performance."""
    
    if class_names is None:
        class_names = [f'Class {i}' for i in range(len(iou_per_class))]
    
    plt.figure(figsize=(15, 8))
    bars = plt.bar(range(len(iou_per_class)), iou_per_class)
    
    # Color bars based on performance
    for i, bar in enumerate(bars):
        if iou_per_class[i] > 0.8:
            bar.set_color('green')
        elif iou_per_class[i] > 0.6:
            bar.set_color('orange')
        else:
            bar.set_color('red')
    
    plt.xlabel('Classes')
    plt.ylabel('IoU Score')
    plt.title('Per-Class IoU Performance')
    plt.xticks(range(len(class_names)), class_names, rotation=45, ha='right')
    plt.grid(True, alpha=0.3)
    
    # Add performance thresholds
    plt.axhline(y=0.8, color='green', linestyle='--', alpha=0.7, label='Good (>0.8)')
    plt.axhline(y=0.6, color='orange', linestyle='--', alpha=0.7, label='Fair (>0.6)')
    plt.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def create_confusion_matrix(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    class_names: Optional[List[str]] = None,
    save_path: Optional[str] = None
) -> None:
    """Create and visualize confusion matrix."""
    
    pred_classes = predictions.argmax(dim=1).flatten().cpu().numpy()
    target_classes = targets.flatten().cpu().numpy()
    
    num_classes = len(np.unique(np.concatenate([pred_classes, target_classes])))
    
    # Compute confusion matrix
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(target_classes, pred_classes, labels=range(num_classes))
    
    # Normalize
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Plot
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.2f',
        cmap='Blues',
        xticklabels=class_names[:num_classes] if class_names else range(num_classes),
        yticklabels=class_names[:num_classes] if class_names else range(num_classes)
    )
    
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Normalized Confusion Matrix')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()