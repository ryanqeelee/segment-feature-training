#!/usr/bin/env python3
"""
Main Training Script for DINOv3 Instance Segmentation

This script provides a command-line interface for training DINOv3-based
instance segmentation (Mask2Former-lite by default, EoMT-lite optional)
on the MVTec-D2S dataset with COCO-style evaluation.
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

from models.instance.model import InstanceSegModel
from data.mvtec_instance_dataset import create_instance_dataloaders
from training.instance_trainer import InstanceTrainer
from utils.logging_utils import setup_training_logger
# Avoid ambiguity between two different checkpoint managers; use local simple save/load below
from utils.security import load_config_securely, SecurityError

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# Route all script logs to the unified 'training' logger (writes to logs/training.log)
logger = logging.getLogger('training')


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Train DINOv3 Instance Segmentation (Mask2Former/EoMT)',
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
        default='instance_mask2former',
        choices=['instance_mask2former', 'instance_eomt', 'training', 'production', 'lightweight', 'pure_linear_probing', 'legacy'],
        help='Model configuration type (instance_mask2former default)'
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
    model_type = args.model_type or model_config.get('type', 'instance_mask2former')
    num_classes = model_config.get('num_classes', 61)
    
    logger.info(f"Creating {model_type} model with {num_classes} classes")
    
    # Create model based on type
    if model_type == 'instance_eomt':
        # 使用真正的EoMT模型
        from models.instance.eomt_unified import TrueEoMTModel as EoMTModel, EoMTConfig
        
        # 提取EoMT专用配置
        eomt_config = EoMTConfig(
            num_classes=num_classes,
            num_queries=model_config.get('num_queries', 200),  # Paper standard
            input_size=model_config.get('input_size', 640),
            focal_alpha=model_config.get('focal_alpha', 0.25),
            focal_gamma=model_config.get('focal_gamma', 2.0),
        )
        
        model = EoMTModel(
            config=eomt_config,
            unfreeze_layers=model_config.get('unfreeze_backbone_layers', 2)
        )
        
        logger.info("✅ Created EoMT model with full query injection")
        
    else:
        # 使用标准InstanceSegModel（Mask2Former）
        head_type = 'mask2former' if model_type == 'instance_mask2former' else 'mask2former'
        head_cfg = model_config.get('head', {}) if isinstance(model_config.get('head', {}), dict) else {}
        model = InstanceSegModel(
            head_type=head_type,
            num_classes=num_classes,
            num_queries=model_config.get('num_queries', 100),
            head_d_model=head_cfg.get('d_model', 256),
            head_num_layers=head_cfg.get('num_layers', 3),
        )
        
        logger.info("✅ Created Mask2Former model")
    
    # Move model to device
    model = model.to(device)
    
    # Get model info
    model_info = model.get_model_info()
    logger.info(f"Model: {model_info['model_name']} v{model_info.get('version', 'N/A')}")
    logger.info(f"Total parameters: {model_info['total_parameters'] / 1e6:.1f}M")
    logger.info(f"Trainable parameters: {model_info['trainable_parameters'] / 1e6:.1f}M")
    
    # EoMT专用信息
    if model_type == 'instance_eomt':
        logger.info(f"Query injection layers: {model_info.get('query_injection_layers', 'N/A')}")
        logger.info(f"Mask annealing epochs: {model_info.get('mask_annealing_epochs', 'N/A')}")
        logger.info(f"Backbone trainable params: {model_info.get('backbone_trainable_params', 0) / 1e6:.1f}M")
    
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

    # Instance segmentation: model/dataset use the same object class count (no background class)
    model_num_classes = model_config.get('num_classes')
    if isinstance(model_num_classes, int) and model_num_classes > 0:
        dataset_config.setdefault('num_classes', model_num_classes)
    
    logger.info(f"Creating data loaders from: {dataset_path}")
    
    # Create data loaders (instance seg only)
    train_loader, val_loader = create_instance_dataloaders(**dataset_config)
    
    logger.info(f"Training samples: {len(train_loader.dataset)}")
    logger.info(f"Validation samples: {len(val_loader.dataset)}")
    logger.info(f"Batch size: {dataset_config['batch_size']}")
    logger.info(f"Training batches per epoch: {len(train_loader)}")
    
    return train_loader, val_loader


def create_training_controller(model, config: Dict[str, Any], args):
    """Create training controller with configuration"""
    training_config = config.get('training', {})
    # Prefer YAML paths (per-head) over CLI defaults
    paths_cfg = config.get('paths', {})
    if isinstance(paths_cfg, dict):
        if paths_cfg.get('checkpoint_dir'):
            args.checkpoint_dir = paths_cfg['checkpoint_dir']
        if paths_cfg.get('log_dir'):
            args.log_dir = paths_cfg['log_dir']
    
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
    
    device = torch.device(training_config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
    
    # Create trainer
    if args.model_type in ('instance_mask2former', 'instance_eomt'):
        # Simple AdamW with model parameter groups
        base_lr = training_config.get('learning_rate', 1e-4)
        param_groups = model.get_parameter_groups(base_lr)
        optimizer = torch.optim.AdamW(param_groups, lr=base_lr, weight_decay=training_config.get('weight_decay', 0.01))
        
        # 使用EoMT专用训练器对于EoMT模型
        if args.model_type == 'instance_eomt':
            from training.eomt_trainer import EoMTTrainer
            from training.eomt_scheduler import create_eomt_scheduler, create_eomt_lr_scheduler
            from torch.cuda.amp import GradScaler
            
            # EoMT训练器特有配置
            scaler = GradScaler(enabled=training_config.get('use_mixed_precision', True))
            warmup_epochs = training_config.get('warmup_epochs', 5)
            enable_mask_annealing = training_config.get('enable_mask_annealing', True)
            epochs = args.epochs or training_config.get('epochs', 100)
            
            # 创建EoMT调度器
            try:
                eomt_scheduler = create_eomt_scheduler(config, epochs)
                logger.info("✅ Created EoMT training scheduler")
            except Exception as e:
                logger.warning(f"Failed to create EoMT scheduler: {e}")
                eomt_scheduler = None
            
            # 创建学习率调度器
            try:
                lr_scheduler = create_eomt_lr_scheduler(optimizer, config, epochs)
                if lr_scheduler:
                    logger.info(f"✅ Created LR scheduler: {type(lr_scheduler).__name__}")
            except Exception as e:
                logger.warning(f"Failed to create LR scheduler: {e}")
                lr_scheduler = None
            
            trainer = EoMTTrainer(
                model=model,
                optimizer=optimizer,
                device=device,
                scaler=scaler,
                enable_mask_annealing=enable_mask_annealing,
                warmup_epochs=warmup_epochs,
                scheduler=eomt_scheduler,
                lr_scheduler=lr_scheduler
            )
            logger.info(f"Created EoMT specialized trainer (warmup: {warmup_epochs}, mask_annealing: {enable_mask_annealing})")
        else:
            # 标准实例训练器用于Mask2Former
            trainer = InstanceTrainer(model, optimizer, device)
            logger.info("Created standard instance trainer for Mask2Former")
        
        # Configure gradient clipping from config if provided
        if 'gradient_clipping' in training_config:
            try:
                trainer.max_grad_norm = float(training_config.get('gradient_clipping', 0.0))
            except Exception:
                trainer.max_grad_norm = None
    else:
        trainer = create_trainer(model, training_config)
    
    logger.info("Training controller created successfully")
    return trainer


def print_training_summary(args, config: Dict[str, Any], model, train_loader):
    """Print comprehensive training summary"""
    training_config = config.get('training', {})
    dataset_config = config.get('dataset', {})
    
    # Batch size used by dataloader
    batch_size = dataset_config.get('batch_size', args.batch_size or training_config.get('batch_size', 8))
    
    print("\n" + "="*80)
    print("TRAINING SUMMARY")
    print("="*80)
    print(f"Dataset: MVTec-D2S ({len(train_loader.dataset)} samples)")
    try:
        minfo = model.get_model_info()
        mname = minfo.get('model_name', 'InstanceSeg')
        ncls = minfo.get('num_classes', getattr(model, 'num_classes', ''))
    except Exception:
        mname = 'InstanceSeg'
        ncls = getattr(model, 'num_classes', '')
    print(f"Model: {mname} ({ncls} classes)")
    print(f"Batch size: {batch_size} (effective: {batch_size * training_config.get('gradient_accumulation_steps', 1)})")
    print(f"Epochs: {args.epochs or training_config.get('epochs', 100)}")
    print(f"Learning rate: {args.learning_rate or training_config.get('learning_rate', 1e-4)}")
    print(f"Mixed precision: {training_config.get('use_mixed_precision', True)}")
    print(f"Gradient checkpointing: {training_config.get('gradient_checkpointing', True)}")
    print(f"Device: {training_config.get('device', 'auto')}")
    print(f"Distributed: {args.distributed}")
    print()
    # Basic runtime info
    try:
        steps_per_epoch = len(train_loader)
    except Exception:
        steps_per_epoch = 'N/A'
    print("RUNTIME INFO:")
    print(f"Steps per epoch: {steps_per_epoch}")
    print()
    if args.model_type not in ('instance_mask2former', 'instance_eomt'):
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
        if args.model_type in ('instance_mask2former', 'instance_eomt'):
            # 专门的实例分割训练循环
            history = {'train_loss': []}
            device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
            model.to(device)
            
            # 特殊处理EoMT训练器
            is_eomt = args.model_type == 'instance_eomt'
            if is_eomt:
                logger.info("🔥 Using EoMT specialized training with query injection and mask annealing")
            from pycocotools.coco import COCO
            coco_gt = COCO(str(Path(args.dataset_path) / 'annotations' / 'instances_val.json'))
            epochs = args.epochs or config.get('training', {}).get('epochs', 10)
            eval_every = config.get('training', {}).get('eval_every_epochs', 0)
            # Checkpoint setup
            training_cfg = config.get('training', {})
            save_every = training_cfg.get('save_every_epochs', 1)
            keep_last = training_cfg.get('keep_last_n_checkpoints', 3)
            checkpoint_dir = Path(args.checkpoint_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            import shutil, glob, json as _json

            def _list_ckpts():
                files = sorted(checkpoint_dir.glob('checkpoint_epoch_*.pth'))
                return files

            def _cleanup_old():
                files = _list_ckpts()
                if keep_last and isinstance(keep_last, int) and keep_last > 0 and len(files) > keep_last:
                    for f in files[:-keep_last]:
                        try:
                            f.unlink()
                        except Exception:
                            pass

            def _save_ckpt(epoch_num: int, metrics: Dict[str, float], is_best: bool = False):
                ckpt = {
                    'epoch': epoch_num,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': trainer.optimizer.state_dict(),
                    'scheduler_state_dict': None,
                    'metrics': metrics or {},
                    'config': config,
                }
                path = checkpoint_dir / f'checkpoint_epoch_{epoch_num:04d}.pth'
                torch.save(ckpt, path)
                if is_best:
                    best_path = checkpoint_dir / 'best_model.pth'
                    shutil.copy2(path, best_path)
                    with open(checkpoint_dir / 'best_model_info.json', 'w') as f:
                        _json.dump({'epoch': epoch_num, 'metrics': metrics or {}}, f, indent=2)
                _cleanup_old()
            # Resume if requested
            start_epoch = 0
            best_map = float('-inf')
            if args.resume:
                try:
                    ckpt_path = args.resume
                    if ckpt_path == 'latest':
                        files = _list_ckpts()
                        ckpt_path = str(files[-1]) if files else None
                        if not ckpt_path:
                            logger.warning("No latest checkpoint found; starting from scratch")
                    if ckpt_path:
                        loaded = torch.load(ckpt_path, map_location='cpu')
                        if isinstance(loaded, dict) and ('model_state_dict' in loaded):
                            model.load_state_dict(loaded['model_state_dict'], strict=False)
                            if 'optimizer_state_dict' in loaded and loaded['optimizer_state_dict']:
                                try:
                                    trainer.optimizer.load_state_dict(loaded['optimizer_state_dict'])
                                except Exception as e:
                                    logger.warning(f"Failed to load optimizer state: {e}")
                            start_epoch = int(loaded.get('epoch', 0))
                            best_map = float(loaded.get('metrics', {}).get('mAP', best_map))
                            logger.info(f"Resumed from {ckpt_path} @ epoch {start_epoch}")
                except Exception as e:
                    logger.warning(f"Resume failed ({e}); starting from scratch")
                    start_epoch = 0
                    best_map = float('-inf')

            for epoch in range(start_epoch, epochs):
                train_metrics = trainer.train_one_epoch(train_loader, epoch)
                
                # 记录基础训练损失
                main_loss = train_metrics.get('total_loss', train_metrics.get('loss', 0.0))
                history.setdefault('train_loss', []).append(main_loss)
                
                # EoMT专用日志记录
                if is_eomt:
                    eomt_log_parts = [f"Train Loss: {main_loss:.4f}"]
                    
                    # 记录各种损失组件
                    for loss_key in ['loss_ce', 'loss_mask', 'loss_dice']:
                        if loss_key in train_metrics:
                            eomt_log_parts.append(f"{loss_key}: {train_metrics[loss_key]:.4f}")
                    
                    # 获取训练器状态信息
                    try:
                        trainer_info = trainer.get_model_info()
                        if trainer_info.get('current_mask_threshold') is not None:
                            eomt_log_parts.append(f"mask_thresh: {trainer_info['current_mask_threshold']:.3f}")
                        if trainer_info.get('warmup_phase') is not None:
                            phase = "warmup" if trainer_info['warmup_phase'] else "main"
                            eomt_log_parts.append(f"phase: {phase}")
                    except Exception:
                        pass
                    
                    logger.info(f"Epoch {epoch+1}/{epochs} - " + " | ".join(eomt_log_parts))
                else:
                    logger.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {main_loss:.4f}")
                # Validation schedule: every eval_every epochs if >0, otherwise only final epoch
                do_validate = (val_loader is not None) and (
                    (isinstance(eval_every, int) and eval_every > 0 and (epoch + 1) % eval_every == 0)
                    or (epoch == epochs - 1)
                )
                if do_validate:
                    metrics = trainer.validate(val_loader, coco_gt)
                    if epoch == epochs - 1 and (not eval_every or eval_every <= 0):
                        logger.info(
                            f"Final Val - mAP: {metrics['mAP']:.4f}, AP50: {metrics['AP50']:.4f}, AP75: {metrics['AP75']:.4f}, mAR: {metrics.get('mAR', 0.0):.4f}"
                        )
                    else:
                        logger.info(
                            f"Epoch {epoch+1}/{epochs} - Val mAP: {metrics['mAP']:.4f}, AP50: {metrics['AP50']:.4f}, AP75: {metrics['AP75']:.4f}, mAR: {metrics.get('mAR', 0.0):.4f}"
                        )
                    history.setdefault('val_mAP', []).append(metrics['mAP'])
                    history.setdefault('val_AP50', []).append(metrics['AP50'])
                    history.setdefault('val_AP75', []).append(metrics['AP75'])
                    if 'mAR' in metrics:
                        history.setdefault('val_mAR', []).append(metrics['mAR'])
                    # Save checkpoint on validation epochs and update best model
                    try:
                        is_best = metrics.get('mAP', -1.0) > best_map
                        if is_best:
                            best_map = metrics['mAP']
                        _save_ckpt(epoch + 1, {
                            'mAP': float(metrics.get('mAP', 0.0)),
                            'AP50': float(metrics.get('AP50', 0.0)),
                            'AP75': float(metrics.get('AP75', 0.0)),
                            'mAR': float(metrics.get('mAR', 0.0)),
                            'train_loss': float(train_metrics.get('loss', 0.0)),
                        }, is_best=is_best)
                    except Exception as e:
                        logger.warning(f"Checkpoint save failed at epoch {epoch+1}: {e}")
                # Periodic save even if not validated this epoch
                elif isinstance(save_every, int) and save_every > 0 and (epoch + 1) % save_every == 0:
                    try:
                        _save_ckpt(epoch + 1, { 'train_loss': float(train_metrics.get('loss', 0.0)) }, is_best=False)
                    except Exception as e:
                        logger.warning(f"Periodic checkpoint save failed at epoch {epoch+1}: {e}")
            # Ensure final checkpoint is saved
            try:
                _save_ckpt(epochs, {
                    'train_loss': float(history['train_loss'][-1]) if history.get('train_loss') else 0.0,
                    'mAP': float(history['val_mAP'][-1]) if history.get('val_mAP') else 0.0,
                }, is_best=False)
            except Exception as e:
                logger.warning(f"Final checkpoint save failed: {e}")
            training_history = history
        else:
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
        logger.info(f"Starting DINOv3 Instance Segmentation training")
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