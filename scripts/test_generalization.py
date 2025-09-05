#!/usr/bin/env python3
"""
Generalization Testing Script

Test model's ability to segment new/unseen commercial products.
"""

import os
import sys
import argparse
import logging
import json
from pathlib import Path
import yaml

import torch
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from models import SegmentationModel
from data import MVTecD2SDataset, SegmentationAugmentation
from training import SegmentationMetrics
from utils import visualize_predictions


def setup_logging(log_level: str = 'INFO') -> logging.Logger:
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)


def load_model_from_checkpoint(checkpoint_path: str) -> tuple:
    """Load model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    config = checkpoint.get('config', {})
    
    model = SegmentationModel(config.get('model', {}))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, config


def create_holdout_dataset(
    data_root: str,
    held_out_classes: list,
    image_size: tuple = (512, 512),
    split: str = 'test'
) -> MVTecD2SDataset:
    """Create dataset with specific classes held out for generalization testing."""
    
    # Validation augmentation (resize + normalize only)
    val_aug = SegmentationAugmentation(
        image_size=image_size,
        is_training=False
    )
    
    # Create dataset
    dataset = MVTecD2SDataset(
        data_root=data_root,
        split=split,
        image_size=image_size,
        num_classes=62,  # Total classes in MVTec-D2S
        augmentation=val_aug
    )
    
    # Filter dataset to only include held-out classes
    # TODO: Implement filtering logic in dataset class
    # For now, we'll test on the full test set and analyze per-class performance
    
    return dataset


def test_zero_shot_segmentation(
    model: torch.nn.Module,
    test_dataset: MVTecD2SDataset,
    held_out_classes: list,
    device: str = 'cpu',
    output_dir: Path = None
) -> dict:
    """Test zero-shot segmentation on unseen product categories."""
    
    logger = logging.getLogger(__name__)
    logger.info('Testing zero-shot segmentation capabilities...')
    logger.info(f'Held-out classes: {held_out_classes}')
    
    # Create dataloader
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,  # Process one image at a time for detailed analysis
        shuffle=False,
        num_workers=4
    )
    
    # Initialize metrics
    metrics = SegmentationMetrics(num_classes=62)
    
    model.to(device)
    model.eval()
    
    # Storage for detailed analysis
    per_class_results = {cls: {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0} for cls in range(62)}
    sample_predictions = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            images = batch['image'].to(device)
            targets = batch['mask'].to(device)
            
            # Forward pass
            predictions = model(images)
            
            # Update overall metrics
            metrics.update(predictions, targets)
            
            # Analyze per-class performance
            pred_classes = predictions.argmax(dim=1)
            
            for cls in range(62):
                pred_mask = (pred_classes == cls)
                target_mask = (targets == cls)
                
                tp = torch.sum(pred_mask & target_mask).item()
                fp = torch.sum(pred_mask & ~target_mask).item()
                fn = torch.sum(~pred_mask & target_mask).item()
                tn = torch.sum(~pred_mask & ~target_mask).item()
                
                per_class_results[cls]['tp'] += tp
                per_class_results[cls]['fp'] += fp  
                per_class_results[cls]['fn'] += fn
                per_class_results[cls]['tn'] += tn
            
            # Store interesting samples for visualization
            if batch_idx < 10:  # Store first 10 samples
                sample_predictions.append({
                    'image': images[0].cpu().numpy().transpose(1, 2, 0),
                    'predictions': predictions[0].cpu(),
                    'targets': targets[0].cpu(),
                    'image_path': batch.get('image_path', [f'test_{batch_idx}'])[0]
                })
            
            if batch_idx % 100 == 0:
                logger.info(f'Processed {batch_idx + 1}/{len(test_loader)} images')
    
    # Compute overall metrics
    overall_metrics = metrics.compute()
    
    # Compute per-class IoU
    per_class_iou = {}
    for cls in range(62):
        tp = per_class_results[cls]['tp']
        fp = per_class_results[cls]['fp']
        fn = per_class_results[cls]['fn']
        
        iou = tp / (tp + fp + fn + 1e-10)
        per_class_iou[cls] = iou
    
    # Analyze held-out class performance
    held_out_ious = [per_class_iou[cls] for cls in held_out_classes]
    seen_classes = [cls for cls in range(62) if cls not in held_out_classes]
    seen_ious = [per_class_iou[cls] for cls in seen_classes]
    
    results = {
        'overall_miou': overall_metrics['miou'],
        'overall_pixel_accuracy': overall_metrics['pixel_accuracy'],
        'held_out_classes': held_out_classes,
        'held_out_miou': np.mean(held_out_ious) if held_out_ious else 0.0,
        'held_out_ious': {str(cls): per_class_iou[cls] for cls in held_out_classes},
        'seen_classes_miou': np.mean(seen_ious) if seen_ious else 0.0,
        'per_class_iou': per_class_iou,
        'generalization_gap': np.mean(seen_ious) - np.mean(held_out_ious) if held_out_ious and seen_ious else 0.0
    }
    
    # Log results
    logger.info('Zero-shot Segmentation Results:')
    logger.info(f'Overall mIoU: {results["overall_miou"]:.4f}')
    logger.info(f'Held-out Classes mIoU: {results["held_out_miou"]:.4f}')
    logger.info(f'Seen Classes mIoU: {results["seen_classes_miou"]:.4f}')
    logger.info(f'Generalization Gap: {results["generalization_gap"]:.4f}')
    
    # Generate visualizations
    if output_dir:
        vis_dir = output_dir / 'generalization_viz'
        vis_dir.mkdir(exist_ok=True)
        
        # Plot held-out vs seen class performance
        plot_generalization_analysis(results, save_path=vis_dir / 'generalization_analysis.png')
        
        # Visualize sample predictions
        for i, sample in enumerate(sample_predictions[:5]):  # Show first 5
            fig = visualize_predictions(
                image=sample['image'],
                predictions=sample['predictions'],
                targets=sample['targets'],
                save_path=str(vis_dir / f'sample_{i}.png')
            )
            plt.close(fig)
    
    return results


def plot_generalization_analysis(results: dict, save_path: str = None):
    """Plot analysis of generalization performance."""
    
    held_out_classes = results['held_out_classes']
    per_class_iou = results['per_class_iou']
    
    # Separate held-out and seen classes
    seen_classes = [cls for cls in range(62) if cls not in held_out_classes]
    
    held_out_ious = [per_class_iou[cls] for cls in held_out_classes]
    seen_ious = [per_class_iou[cls] for cls in seen_classes]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Box plot comparison
    ax1.boxplot([seen_ious, held_out_ious], labels=['Seen Classes', 'Held-out Classes'])
    ax1.set_ylabel('IoU Score')
    ax1.set_title('IoU Distribution: Seen vs Held-out Classes')
    ax1.grid(True, alpha=0.3)
    
    # Per-class IoU bar plot
    all_classes = list(range(62))
    all_ious = [per_class_iou[cls] for cls in all_classes]
    colors = ['red' if cls in held_out_classes else 'blue' for cls in all_classes]
    
    ax2.bar(all_classes, all_ious, color=colors, alpha=0.7)
    ax2.set_xlabel('Class ID')
    ax2.set_ylabel('IoU Score')
    ax2.set_title('Per-Class IoU (Red: Held-out, Blue: Seen)')
    ax2.grid(True, alpha=0.3)
    
    # Add legend
    import matplotlib.patches as mpatches
    seen_patch = mpatches.Patch(color='blue', alpha=0.7, label='Seen Classes')
    holdout_patch = mpatches.Patch(color='red', alpha=0.7, label='Held-out Classes')
    ax2.legend(handles=[seen_patch, holdout_patch])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def test_few_shot_adaptation(
    model: torch.nn.Module,
    support_dataset: MVTecD2SDataset,
    query_dataset: MVTecD2SDataset,
    num_shots: int = 5,
    device: str = 'cpu'
) -> dict:
    """Test few-shot adaptation to new product categories."""
    
    logger = logging.getLogger(__name__)
    logger.info(f'Testing {num_shots}-shot adaptation...')
    
    # TODO: Implement few-shot adaptation
    # 1. Select few examples from support set
    # 2. Fine-tune model on support examples
    # 3. Evaluate on query set
    # 4. Compare with zero-shot performance
    
    # Placeholder implementation
    results = {
        'few_shot_miou': 0.0,
        'improvement_over_zero_shot': 0.0
    }
    
    logger.info('Few-shot adaptation not implemented yet')
    return results


def main():
    parser = argparse.ArgumentParser(description='Test Model Generalization')
    parser.add_argument('--checkpoint', type=str, required=True,
                      help='Path to model checkpoint')
    parser.add_argument('--data-root', type=str, required=True,
                      help='Root directory of test dataset')
    parser.add_argument('--output-dir', type=str, default='./generalization_results',
                      help='Output directory for results')
    parser.add_argument('--held-out-classes', type=int, nargs='+',
                      default=[5, 15, 25, 35, 45, 55],
                      help='Class indices to hold out for generalization testing')
    parser.add_argument('--test-few-shot', action='store_true',
                      help='Test few-shot adaptation capabilities')
    parser.add_argument('--num-shots', type=int, default=5,
                      help='Number of shots for few-shot testing')
    parser.add_argument('--device', type=str, default='auto',
                      choices=['auto', 'cpu', 'cuda'])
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
    
    # Load model
    logger.info(f'Loading model from {args.checkpoint}')
    model, config = load_model_from_checkpoint(args.checkpoint)
    
    # Create test dataset
    logger.info('Creating test dataset...')
    test_dataset = create_holdout_dataset(
        data_root=args.data_root,
        held_out_classes=args.held_out_classes,
        image_size=(512, 512),
        split='test'
    )
    
    logger.info(f'Test dataset: {len(test_dataset)} samples')
    logger.info(f'Held-out classes: {args.held_out_classes}')
    
    # Test zero-shot generalization
    logger.info('Testing zero-shot generalization...')
    zeroshot_results = test_zero_shot_segmentation(
        model=model,
        test_dataset=test_dataset,
        held_out_classes=args.held_out_classes,
        device=device,
        output_dir=output_dir
    )
    
    all_results = {'zero_shot': zeroshot_results}
    
    # Test few-shot adaptation if requested
    if args.test_few_shot:
        logger.info('Testing few-shot adaptation...')
        # Create support and query datasets
        # TODO: Implement proper dataset splitting
        support_dataset = test_dataset  # Placeholder
        query_dataset = test_dataset    # Placeholder
        
        fewshot_results = test_few_shot_adaptation(
            model=model,
            support_dataset=support_dataset,
            query_dataset=query_dataset,
            num_shots=args.num_shots,
            device=device
        )
        
        all_results['few_shot'] = fewshot_results
    
    # Save results
    results_file = output_dir / 'generalization_results.json'
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    logger.info(f'Results saved to {results_file}')
    logger.info('Generalization testing completed!')


if __name__ == '__main__':
    main()