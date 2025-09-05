#!/usr/bin/env python3
"""
Model Evaluation Script for DINOv3 + FPN + UPerNet Segmentation

This script provides comprehensive evaluation capabilities for trained
DINOv3 + FPN + UPerNet segmentation models, including performance metrics,
visualization, and detailed analysis.

Usage:
    python scripts/evaluate_model.py --model checkpoints/best_model.pth --dataset-path dataset/mvtec-d2s
    python scripts/evaluate_model.py --model checkpoints/best_model.pth --config configs/dinov3_upernet_62cls.yml --save-predictions
    
Features:
- Comprehensive performance metrics (mIoU, Pixel Accuracy, F1-Score)
- Visual comparison between predictions and ground truth
- Per-class performance analysis
- Confusion matrix and classification report
- Error analysis and failure case identification
- Model inference speed benchmarking
- Memory usage profiling
- Batch and single-image evaluation modes
"""

import argparse
import os
import sys
import logging
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import time
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
import yaml
from sklearn.metrics import confusion_matrix

# Add src to Python path
script_dir = Path(__file__).parent
project_root = script_dir.parent
sys.path.insert(0, str(project_root / 'src'))

from models.segmentation_model import create_segmentation_model, DINOv3SegmentationModel
from data.mvtec_dataset import create_mvtec_dataloaders, MVTecD2SDataset
from data.augmentation import SegmentationAugmentation
from training.metrics import create_metrics, SegmentationMetrics
from utils.logging_utils import setup_training_logger

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

logger = logging.getLogger(__name__)


def setup_logging(log_level: str = 'INFO') -> logging.Logger:
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)


def load_config_and_model(checkpoint_path: str) -> tuple:
    """Load model configuration and weights from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    config = checkpoint.get('config', {})
    
    # Create model using factory function
    model_config = config.get('model', {})
    model_type = model_config.get('type', 'training')
    num_classes = model_config.get('num_classes', 62)
    
    model = create_segmentation_model(model_type, num_classes=num_classes)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, config


def evaluate_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    config: dict,
    device: str = 'cpu',
    save_visualizations: bool = False,
    output_dir: Path = None
) -> dict:
    """Evaluate model on dataset and return comprehensive metrics."""
    
    # Initialize metrics
    metrics = SegmentationMetrics(
        num_classes=config.get('num_classes', 62),
        ignore_index=config.get('ignore_index', -1)
    )
    
    all_predictions = []
    all_targets = []
    sample_images = []
    
    model.to(device)
    model.eval()
    
    logger = logging.getLogger(__name__)
    logger.info(f'Evaluating on {len(dataloader)} batches...')
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            images = batch['image'].to(device)
            targets = batch['mask'].to(device)
            
            # Forward pass
            predictions = model(images)
            
            # Update metrics
            metrics.update(predictions, targets)
            
            # Store predictions for confusion matrix
            all_predictions.append(predictions.cpu())
            all_targets.append(targets.cpu())
            
            # Store sample images for visualization
            if save_visualizations and len(sample_images) < 5:
                sample_images.append({
                    'image': images[0].cpu().numpy().transpose(1, 2, 0),
                    'predictions': predictions[0].cpu(),
                    'targets': targets[0].cpu(),
                    'image_path': batch.get('image_path', [f'sample_{batch_idx}'])[0]
                })
            
            if batch_idx % 50 == 0:
                logger.info(f'Processed {batch_idx + 1}/{len(dataloader)} batches')
    
    # Compute final metrics
    final_metrics = metrics.compute()
    
    logger.info('Evaluation Results:')
    logger.info(f'mIoU: {final_metrics["miou"]:.4f}')
    logger.info(f'Pixel Accuracy: {final_metrics["pixel_accuracy"]:.4f}')
    logger.info(f'Boundary F1: {final_metrics["boundary_f1"]:.4f}')
    
    # Create visualizations if requested
    if save_visualizations and output_dir:
        logger.info('Generating visualizations...')
        
        # Create visualization directory
        vis_dir = output_dir / 'visualizations'
        vis_dir.mkdir(exist_ok=True)
        
        # Visualize sample predictions
        for i, sample in enumerate(sample_images):
            fig = visualize_predictions(
                image=sample['image'],
                predictions=sample['predictions'],
                targets=sample['targets'],
                save_path=str(vis_dir / f'sample_{i}.png')
            )
            plt.close(fig)  # Free memory
        
        # Plot per-class performance
        plot_class_performance(
            iou_per_class=final_metrics['iou_per_class'],
            save_path=str(vis_dir / 'class_performance.png')
        )
        
        # Create confusion matrix
        all_preds = torch.cat(all_predictions, dim=0)
        all_targs = torch.cat(all_targets, dim=0)
        
        create_confusion_matrix(
            predictions=all_preds,
            targets=all_targs,
            save_path=str(vis_dir / 'confusion_matrix.png'),
            num_classes=config.get('num_classes', 62)
        )
        
        logger.info(f'Visualizations saved to {vis_dir}')
    
    return final_metrics


def visualize_predictions(image: np.ndarray, predictions: torch.Tensor, targets: torch.Tensor, save_path: str) -> plt.Figure:
    """Create visualization comparing predictions with ground truth."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Ground truth
    gt_mask = targets.argmax(dim=0) if targets.dim() == 3 else targets
    axes[1].imshow(gt_mask, cmap='tab20')
    axes[1].set_title('Ground Truth')
    axes[1].axis('off')
    
    # Predictions
    pred_mask = predictions.argmax(dim=0) if predictions.dim() == 3 else predictions
    axes[2].imshow(pred_mask, cmap='tab20')
    axes[2].set_title('Prediction')
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_class_performance(iou_per_class: np.ndarray, save_path: str):
    """Plot per-class IoU performance."""
    plt.figure(figsize=(12, 8))
    
    classes = np.arange(len(iou_per_class))
    plt.bar(classes, iou_per_class)
    plt.xlabel('Class Index')
    plt.ylabel('IoU Score')
    plt.title('Per-Class IoU Performance')
    plt.xticks(classes[::5])  # Show every 5th class
    plt.grid(True, alpha=0.3)
    
    # Add mean line
    plt.axhline(y=np.mean(iou_per_class), color='red', linestyle='--', 
                label=f'Mean IoU: {np.mean(iou_per_class):.3f}')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def create_confusion_matrix(predictions: torch.Tensor, targets: torch.Tensor, save_path: str, num_classes: int = 62):
    """Create and save confusion matrix visualization."""
    # Convert to numpy and flatten
    if predictions.dim() > 2:
        preds = predictions.argmax(dim=1).flatten().numpy()
    else:
        preds = predictions.flatten().numpy()
    
    if targets.dim() > 1:
        targs = targets.flatten().numpy()
    else:
        targs = targets.flatten().numpy()
    
    # Create confusion matrix
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(targs, preds, labels=list(range(num_classes)))
    
    # Normalize
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)
    
    # Plot
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_norm, annot=False, cmap='Blues', fmt='.2f')
    plt.xlabel('Predicted Class')
    plt.ylabel('True Class')
    plt.title('Normalized Confusion Matrix')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def benchmark_model_speed(model: torch.nn.Module, device: str, input_size: Tuple[int, int, int] = (3, 640, 640), 
                         num_iterations: int = 100) -> Dict[str, float]:
    """Benchmark model inference speed."""
    model.eval()
    model.to(device)
    
    # Warm up
    dummy_input = torch.randn(1, *input_size, device=device)
    for _ in range(10):
        with torch.no_grad():
            _ = model(dummy_input)
    
    # Benchmark
    torch.cuda.synchronize() if device == 'cuda' else None
    start_time = time.time()
    
    for _ in range(num_iterations):
        with torch.no_grad():
            _ = model(dummy_input)
    
    torch.cuda.synchronize() if device == 'cuda' else None
    end_time = time.time()
    
    total_time = end_time - start_time
    avg_time = total_time / num_iterations
    fps = 1.0 / avg_time
    
    return {
        'avg_inference_time_ms': avg_time * 1000,
        'fps': fps,
        'total_time_s': total_time
    }


def profile_memory_usage(model: torch.nn.Module, device: str, input_size: Tuple[int, int, int] = (3, 640, 640)) -> Dict[str, float]:
    """Profile model memory usage."""
    if device == 'cpu':
        return {'peak_memory_mb': 0, 'model_memory_mb': 0}
    
    model.eval()
    model.to(device)
    
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    # Get model memory
    model_memory = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024 / 1024
    
    # Forward pass
    dummy_input = torch.randn(1, *input_size, device=device)
    with torch.no_grad():
        _ = model(dummy_input)
    
    peak_memory = torch.cuda.max_memory_allocated() / 1024 / 1024
    
    return {
        'peak_memory_mb': peak_memory,
        'model_memory_mb': model_memory
    }


def test_generalization(
    model: torch.nn.Module,
    test_dataset: MVTecD2SDataset,
    config: dict,
    device: str = 'cpu',
    unseen_classes: list = None
) -> dict:
    """Test model generalization on unseen product categories."""
    
    logger = logging.getLogger(__name__)
    logger.info('Testing generalization capabilities...')
    
    if unseen_classes is None:
        # Default unseen classes for testing
        unseen_classes = [10, 15, 20, 25, 30]  # Example class indices
    
    # Create test dataloader
    test_loader = DataLoader(
        test_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=4
    )
    
    # Evaluate on test set
    generalization_metrics = evaluate_model(
        model=model,
        dataloader=test_loader,
        config=config,
        device=device,
        save_visualizations=False
    )
    
    logger.info('Generalization Results:')
    logger.info(f'Test mIoU: {generalization_metrics["miou"]:.4f}')
    
    # Analyze per-class performance for unseen classes
    iou_per_class = generalization_metrics['iou_per_class']
    unseen_ious = [iou_per_class[cls] for cls in unseen_classes if cls < len(iou_per_class)]
    
    if unseen_ious:
        avg_unseen_iou = np.mean(unseen_ious)
        logger.info(f'Average IoU on unseen classes: {avg_unseen_iou:.4f}')
        generalization_metrics['unseen_classes_miou'] = avg_unseen_iou
    
    return generalization_metrics


def main():
    parser = argparse.ArgumentParser(description='Evaluate Segmentation Model')
    parser.add_argument('--checkpoint', type=str, required=True,
                      help='Path to model checkpoint')
    parser.add_argument('--data-config', type=str, required=True,
                      help='Path to data configuration file')
    parser.add_argument('--output-dir', type=str, default='./eval_results',
                      help='Output directory for results')
    parser.add_argument('--visualize', action='store_true',
                      help='Generate visualization plots')
    parser.add_argument('--test-generalization', action='store_true',
                      help='Test generalization on held-out classes')
    parser.add_argument('--device', type=str, default='auto',
                      choices=['auto', 'cpu', 'cuda'],
                      help='Device to use for evaluation')
    parser.add_argument('--log-level', type=str, default='INFO',
                      choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging(args.log_level)
    
    # Setup device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    logger.info(f'Using device: {device}')
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model and config
    logger.info(f'Loading model from {args.checkpoint}')
    model, model_config = load_config_and_model(args.checkpoint)
    
    # Benchmark model performance
    logger.info('Benchmarking model performance...')
    speed_stats = benchmark_model_speed(model, device, input_size=(3, 640, 640), num_iterations=50)
    memory_stats = profile_memory_usage(model, device, input_size=(3, 640, 640))
    
    logger.info(f"Model Performance Benchmarks:")
    logger.info(f"  Average inference time: {speed_stats['avg_inference_time_ms']:.2f} ms")
    logger.info(f"  FPS: {speed_stats['fps']:.1f}")
    logger.info(f"  Peak memory usage: {memory_stats['peak_memory_mb']:.1f} MB")
    logger.info(f"  Model parameters memory: {memory_stats['model_memory_mb']:.1f} MB")
    
    # Load data configuration
    with open(args.data_config, 'r') as f:
        data_config = yaml.safe_load(f)
    
    # Merge configurations
    config = {**model_config, **data_config}
    
    # Create validation dataset
    logger.info('Creating validation dataset...')
    val_aug = SegmentationAugmentation(
        image_size=tuple(config['data'].get('image_size', [512, 512])),
        is_training=False
    )
    
    val_dataset = MVTecD2SDataset(
        data_root=config['data']['data_root'],
        split='val',
        image_size=tuple(config['data'].get('image_size', [512, 512])),
        num_classes=config.get('num_classes', 62),
        augmentation=val_aug
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['data'].get('batch_size', 8),
        shuffle=False,
        num_workers=config['data'].get('num_workers', 4)
    )
    
    # Evaluate model
    logger.info('Starting evaluation...')
    results = evaluate_model(
        model=model,
        dataloader=val_loader,
        config=config,
        device=device,
        save_visualizations=args.visualize,
        output_dir=output_dir
    )
    
    # Test generalization if requested
    if args.test_generalization:
        test_dataset = MVTecD2SDataset(
            data_root=config['data']['data_root'],
            split='test',
            image_size=tuple(config['data'].get('image_size', [512, 512])),
            num_classes=config.get('num_classes', 62),
            augmentation=val_aug
        )
        
        gen_results = test_generalization(
            model=model,
            test_dataset=test_dataset,
            config=config,
            device=device
        )
        
        results.update({f'generalization_{k}': v for k, v in gen_results.items()})
    
    # Add benchmark results to final results
    results.update({
        'benchmark_avg_inference_time_ms': speed_stats['avg_inference_time_ms'],
        'benchmark_fps': speed_stats['fps'],
        'benchmark_peak_memory_mb': memory_stats['peak_memory_mb'],
        'benchmark_model_memory_mb': memory_stats['model_memory_mb']
    })
    
    # Save results
    results_file = output_dir / 'evaluation_results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Print comprehensive summary
    logger.info('\n' + '='*60)
    logger.info('EVALUATION SUMMARY')
    logger.info('='*60)
    logger.info(f"Model Performance:")
    logger.info(f"  mIoU: {results['miou']:.4f}")
    logger.info(f"  Pixel Accuracy: {results['pixel_accuracy']:.4f}")
    logger.info(f"  Mean F1 Score: {results.get('mean_f1', 'N/A')}")
    logger.info(f"")
    logger.info(f"Speed & Memory:")
    logger.info(f"  Inference time: {speed_stats['avg_inference_time_ms']:.2f} ms")
    logger.info(f"  FPS: {speed_stats['fps']:.1f}")
    logger.info(f"  Memory usage: {memory_stats['peak_memory_mb']:.1f} MB")
    logger.info('='*60)
    
    logger.info(f'Results saved to {results_file}')
    logger.info('✅ Model evaluation completed successfully!')


if __name__ == '__main__':
    main()