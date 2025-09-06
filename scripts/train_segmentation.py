#!/usr/bin/env python3
"""
Main Training Script for DINOv3 + FPN + UPerNet Segmentation

This script provides a complete command-line interface for training the
DINOv3 + FPN + UPerNet segmentation model on MVTec-D2S dataset.

Usage:
    python scripts/train_segmentation.py --config configs/dinov3_upernet_62cls.yml
    python scripts/train_segmentation.py --config configs/dinov3_upernet_62cls.yml --resume checkpoints/latest.pth
    
Features:
- Complete training pipeline with all components integrated
- Command-line argument parsing with YAML config support
- Automatic dataset loading and preprocessing
- Multi-GPU training support with DistributedDataParallel
- Comprehensive logging and monitoring
- Automatic checkpoint management
- Training resumption support
- Performance profiling and memory monitoring
"""

import argparse
import os
import sys
import logging
import warnings
from pathlib import Path
from typing import Dict, Any, Optional
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import yaml

# Disable Albumentations version check to avoid network calls
os.environ["ALBUMENTATIONS_DISABLE_VERSION_CHECK"] = "1"

# Add src to Python path
script_dir = Path(__file__).parent
project_root = script_dir.parent
sys.path.insert(0, str(project_root / 'src'))

from models.segmentation_model import create_segmentation_model
from data.mvtec_dataset import create_mvtec_dataloaders
from training.trainer import create_trainer, TrainingConfig, TrainingUtils
from utils.logging_utils import setup_training_logger
from utils.checkpoint_utils import CheckpointManager
from utils.security import load_config_securely, SecurityError

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

logger = logging.getLogger(__name__)


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Train DINOv3 + FPN + UPerNet Segmentation Model',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Configuration and model arguments
    parser.add_argument(
        '--config', 
        type=str, 
        required=True,
        help='Path to training configuration YAML file'
    )
    parser.add_argument(
        '--model-type',
        type=str,
        default='pure_linear_probing',
        choices=['training', 'production', 'lightweight', 'pure_linear_probing', 'legacy'],
        help='Model configuration type (overrides config if provided)'
    )
    
    # Dataset arguments
    parser.add_argument(
        '--dataset-path',
        type=str,
        default='./dataset/mvtec-d2s',
        help='Path to MVTec-D2S dataset'
    )
    parser.add_argument(
        '--num-workers',
        type=int,
        default=4,
        help='Number of data loading workers'
    )
    
    # Training arguments
    parser.add_argument(
        '--epochs',
        type=int,
        help='Number of training epochs (overrides config)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        help='Training batch size (overrides config)'
    )
    parser.add_argument(
        '--learning-rate',
        type=float,
        help='Learning rate (overrides config)'
    )
    
    # Checkpoint and resume arguments
    parser.add_argument(
        '--resume',
        type=str,
        help='Path to checkpoint to resume training from'
    )
    parser.add_argument(
        '--checkpoint-dir',
        type=str,
        default='./checkpoints',
        help='Directory to save checkpoints'
    )
    parser.add_argument(
        '--log-dir',
        type=str,
        default='./logs',
        help='Directory to save logs'
    )
    
    # Multi-GPU training arguments
    parser.add_argument(
        '--distributed',
        action='store_true',
        help='Enable distributed training'
    )
    parser.add_argument(
        '--world-size',
        type=int,
        default=1,
        help='Number of processes for distributed training'
    )
    parser.add_argument(
        '--rank',
        type=int,
        default=0,
        help='Rank of current process'
    )
    parser.add_argument(
        '--local-rank',
        type=int,
        default=0,
        help='Local rank for distributed training'
    )
    parser.add_argument(
        '--dist-url',
        type=str,
        default='env://',
        help='URL for distributed training'
    )
    parser.add_argument(
        '--dist-backend',
        type=str,
        default='nccl',
        help='Distributed backend'
    )
    
    # Debugging and profiling
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug mode with detailed logging'
    )
    parser.add_argument(
        '--profile',
        action='store_true',
        help='Enable training profiling'
    )
    # Dry-run defaults to False; enable with --dry-run if you only want setup check
    parser.add_argument(
        '--dry-run',
        dest='dry_run',
        action='store_true',
        default=False,
        help='Run setup without actual training (default: disabled)'
    )
    parser.add_argument(
        '--no-dry-run',
        dest='dry_run',
        action='store_false',
        help='Disable dry-run to start training'
    )
    
    # Other options
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    parser.add_argument(
        '--no-cuda',
        action='store_true',
        help='Disable CUDA even if available'
    )
    
    return parser.parse_args()


def load_config(config_path: str) -> Dict[str, Any]:
    """Load training configuration securely from YAML file"""
    try:
        # 🔥 SECURITY FIX: Use secure config loading
        config = load_config_securely(config_path)
        logger.info(f"Configuration loaded securely from: {config_path}")
        return config
    except SecurityError as e:
        logger.error(f"Security error loading configuration: {e}")
        raise
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        raise


def setup_environment(args):
    """Setup training environment and logging"""
    # Create directories
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    # Setup logging
    log_level = logging.DEBUG if args.debug else logging.INFO
    setup_training_logger(
        log_dir=args.log_dir,
        console_level=log_level,
        file_level=logging.DEBUG
    )
    
    # Set random seeds for reproducibility
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    
    # Setup CUDA
    if not args.no_cuda and torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        logger.info(f"CUDA available: {torch.cuda.device_count()} devices")
    else:
        logger.info("Using CPU for training")
    
    logger.info("Environment setup completed")


def setup_distributed_training(args):
    """Setup distributed training if enabled"""
    if args.distributed:
        # Initialize distributed training
        if args.dist_url == "env://":
            args.rank = int(os.environ["RANK"])
            args.world_size = int(os.environ["WORLD_SIZE"])
            args.local_rank = int(os.environ["LOCAL_RANK"])
        
        args.distributed = args.world_size > 1
        
        if args.distributed:
            torch.cuda.set_device(args.local_rank)
            dist.init_process_group(
                backend=args.dist_backend,
                init_method=args.dist_url,
                world_size=args.world_size,
                rank=args.rank
            )
            logger.info(f"Distributed training initialized: rank {args.rank}/{args.world_size}")
    
    return args.distributed


def create_model_and_optimizer(config: Dict[str, Any], args, device):
    """Create model and setup for training"""
    model_config = config.get('model', {})
    model_type = args.model_type or model_config.get('type', 'training')
    num_classes = model_config.get('num_classes', 62)
    
    logger.info(f"Creating {model_type} model with {num_classes} classes")
    
    # Create model
    model = create_segmentation_model(model_type, num_classes=num_classes)
    
    # Move model to device
    model = model.to(device)
    
    # Get model info
    model_info = model.get_model_info()
    logger.info(f"Model: {model_info['model_name']} v{model_info['version']}")
    logger.info(f"Total parameters: {model_info['total_parameters'] / 1e6:.1f}M")
    logger.info(f"Trainable parameters: {model_info['trainable_parameters'] / 1e6:.1f}M")
    
    # Setup distributed training if enabled
    if args.distributed:
        model = DDP(model, device_ids=[args.local_rank])
        logger.info("Model wrapped with DistributedDataParallel")
    
    return model


def create_dataloaders(config: Dict[str, Any], args):
    """Create training and validation data loaders"""
    dataset_config = config.get('dataset', {})
    model_config = config.get('model', {})
    
    # Update dataset config with command line arguments
    dataset_path = Path(args.dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    
    dataset_config.update({
        'dataset_path': str(dataset_path),
        'batch_size': args.batch_size or dataset_config.get('batch_size', 8),
        'num_workers': args.num_workers,
        'distributed': args.distributed
    })

    # Ensure dataset receives the correct number of object classes from config.
    # Model num_classes typically includes background. Dataset expects object classes only.
    model_num_classes = model_config.get('num_classes')
    if isinstance(model_num_classes, int) and model_num_classes > 0:
        dataset_object_classes = max(model_num_classes - 1, 1)
        dataset_config.setdefault('num_classes', dataset_object_classes)
    
    logger.info(f"Creating data loaders from: {dataset_path}")
    
    # Create data loaders
    train_loader, val_loader = create_mvtec_dataloaders(**dataset_config)
    
    logger.info(f"Training samples: {len(train_loader.dataset)}")
    logger.info(f"Validation samples: {len(val_loader.dataset)}")
    logger.info(f"Batch size: {dataset_config['batch_size']}")
    logger.info(f"Training batches per epoch: {len(train_loader)}")
    
    return train_loader, val_loader


def create_training_controller(model, config: Dict[str, Any], args):
    """Create training controller with configuration"""
    training_config = config.get('training', {})
    
    # Override config with command line arguments
    if args.epochs:
        training_config['epochs'] = args.epochs
    if args.batch_size:
        training_config['batch_size'] = args.batch_size
    if args.learning_rate:
        training_config['learning_rate'] = args.learning_rate
    
    # Add paths
    training_config.update({
        'checkpoint_dir': args.checkpoint_dir,
        'log_dir': args.log_dir,
        'device': 'cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu'
    })
    
    # Create trainer
    trainer = create_trainer(model, training_config)
    
    logger.info("Training controller created successfully")
    return trainer


def print_training_summary(args, config: Dict[str, Any], model, train_loader):
    """Print comprehensive training summary"""
    training_config = config.get('training', {})
    
    # Memory usage estimation
    batch_size = args.batch_size or training_config.get('batch_size', 8)
    memory_estimate = TrainingUtils.estimate_memory_usage(
        batch_size=batch_size,
        mixed_precision=training_config.get('use_mixed_precision', True)
    )
    
    # Training time estimation
    time_estimate = TrainingUtils.calculate_training_time_estimate(
        num_samples=len(train_loader.dataset),
        batch_size=batch_size,
        epochs=args.epochs or training_config.get('epochs', 100),
        seconds_per_batch=2.5  # Estimated
    )
    
    print("\n" + "="*80)
    print("TRAINING SUMMARY")
    print("="*80)
    print(f"Dataset: MVTec-D2S ({len(train_loader.dataset)} samples)")
    print(f"Model: DINOv3 + FPN + UPerNet ({model.num_classes} classes)")
    print(f"Batch size: {batch_size} (effective: {batch_size * training_config.get('gradient_accumulation_steps', 4)})")
    print(f"Epochs: {args.epochs or training_config.get('epochs', 100)}")
    print(f"Learning rate: {args.learning_rate or training_config.get('learning_rate', 1e-4)}")
    print(f"Mixed precision: {training_config.get('use_mixed_precision', True)}")
    print(f"Gradient checkpointing: {training_config.get('gradient_checkpointing', True)}")
    print(f"Device: {training_config.get('device', 'auto')}")
    print(f"Distributed: {args.distributed}")
    print()
    print("ESTIMATED RESOURCES:")
    print(f"GPU memory usage: ~{memory_estimate['total_mb']:.0f} MB")
    print(f"Training time: ~{time_estimate['total_hours']:.1f} hours ({time_estimate['total_days']:.1f} days)")
    print(f"Steps per epoch: {time_estimate['steps_per_epoch']}")
    print()
    strategy = training_config.get('training_strategy', 'pure_linear_probing')
    if strategy == 'pure_linear_probing':
        print("TRAINING STRATEGY: Pure Linear Probing")
        print("- Backbone permanently frozen")
        print("- Train segmentation head only (higher LR recommended)")
    else:
        print("PROGRESSIVE TRAINING STRATEGY:")
        freeze_epochs = training_config.get('freeze_backbone_epochs', 10)
        partial_epochs = training_config.get('partial_unfreeze_epochs', 20)
        print(f"Stage 1: Frozen backbone (epochs 1-{freeze_epochs})")
        print(f"Stage 2: Partial unfreezing (epochs {freeze_epochs+1}-{partial_epochs})")
        print(f"Stage 3: Full fine-tuning (epochs {partial_epochs+1}+)")
    print("="*80)


def run_training(args, config: Dict[str, Any]):
    """Main training function"""
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Create model
    if args.distributed:
        model = create_model_and_optimizer(config, args, device).module
    else:
        model = create_model_and_optimizer(config, args, device)
    
    # Create data loaders
    train_loader, val_loader = create_dataloaders(config, args)
    
    # Create training controller
    trainer = create_training_controller(model, config, args)
    
    # Print training summary
    if not args.distributed or args.rank == 0:
        print_training_summary(args, config, model, train_loader)
    
    if args.dry_run:
        logger.info("Dry run completed - exiting without training")
        return
    
    # Start training
    try:
        logger.info("🚀 Starting training process...")
        training_history = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            resume_from=args.resume
        )
        
        logger.info("✅ Training completed successfully!")
        
        # Save final training history
        if not args.distributed or args.rank == 0:
            history_path = Path(args.log_dir) / 'training_history.json'
            import json
            with open(history_path, 'w') as f:
                json.dump(training_history, f, indent=2, default=str)
            logger.info(f"Training history saved: {history_path}")
        
        return training_history
        
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user")
        return None
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        if args.debug:
            import traceback
            traceback.print_exc()
        raise


def cleanup_distributed():
    """Cleanup distributed training"""
    if dist.is_initialized():
        dist.destroy_process_group()


def main():
    """Main entry point"""
    # Parse arguments
    args = parse_arguments()
    
    try:
        # Setup environment
        setup_environment(args)
        
        # Load configuration
        config = load_config(args.config)
        
        # Setup distributed training
        distributed = setup_distributed_training(args)
        
        # Log startup information
        logger.info(f"Starting DINOv3 + FPN + UPerNet training")
        logger.info(f"Configuration: {args.config}")
        logger.info(f"Dataset: {args.dataset_path}")
        logger.info(f"Checkpoint dir: {args.checkpoint_dir}")
        logger.info(f"Log dir: {args.log_dir}")
        
        if args.resume:
            logger.info(f"Resuming from: {args.resume}")
        
        # Run training
        training_history = run_training(args, config)
        
        if training_history:
            logger.info("🎉 Training pipeline completed successfully!")
        
    except Exception as e:
        logger.error(f"Training pipeline failed: {str(e)}")
        if args.debug:
            import traceback
            traceback.print_exc()
        sys.exit(1)
    
    finally:
        # Cleanup
        if distributed:
            cleanup_distributed()


if __name__ == "__main__":
    main()