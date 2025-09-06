"""
Training Controller and Training Loop

This module implements the complete training controller for DINOv3 + FPN + UPerNet
semantic segmentation training, including mixed precision training, gradient accumulation,
learning rate scheduling, and checkpoint management.

Key Features:
- Mixed precision training (FP16) for memory efficiency
- Gradient accumulation for effective large batch sizes
- Multi-stage learning rate scheduling (Cosine Annealing)
- Progressive training strategies (frozen → partial → full fine-tuning)
- Comprehensive checkpoint management with best model tracking
- Real-time metrics tracking and visualization logging
- Memory optimization with gradient checkpointing
- Robust error handling and training resumption
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, MultiStepLR
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
import time
import os
import json
from pathlib import Path
import numpy as np
from collections import defaultdict
import warnings
from tqdm import tqdm

from models.segmentation_model import DINOv3SegmentationModel
from .loss_functions import CombinedSegmentationLoss, create_segmentation_loss
from .metrics import SegmentationMetrics, create_metrics
from utils.checkpoint_utils import CheckpointManager
from utils.logging_utils import setup_training_logger, MetricsLogger
from utils.security import SecureCheckpointLoader, SecurityError
from utils.feature_cache import get_cache_manager

logger = logging.getLogger(__name__)


class TrainingConfig:
    """Training configuration container with validation"""
    
    def __init__(self,
                 # Basic training parameters
                 epochs: int = 100,
                 batch_size: int = 8,
                 gradient_accumulation_steps: int = 4,  # Effective batch size = 32
                 learning_rate: float = 1e-4,
                 weight_decay: float = 0.01,
                 
                 # Mixed precision and optimization
                 use_mixed_precision: bool = True,
                 gradient_clipping: float = 1.0,
                 gradient_checkpointing: bool = True,
                 
                 # Learning rate scheduling
                 scheduler_type: str = 'cosine',  # 'cosine', 'multistep', 'none'
                 warmup_epochs: int = 5,
                 min_lr: float = 1e-6,
                 cosine_restarts: bool = False,
                 
                 # Training strategy
                 training_strategy: str = 'pure_linear_probing',  # 'pure_linear_probing', 'progressive', 'end_to_end'
                 freeze_backbone_epochs: int = 10,
                 partial_unfreeze_epochs: int = 20,
                 unfreeze_last_n_layers: int = 2,
                 backbone_frozen: bool = True,  # Force frozen flag for pure linear probing
                 
                 # Checkpoint and logging
                 save_every_epochs: int = 5,
                 eval_every_epochs: int = 2,
                 log_every_steps: int = 50,
                 keep_last_n_checkpoints: int = 5,
                 
                 # Early stopping
                 early_stopping_patience: int = 15,
                 early_stopping_min_delta: float = 1e-4,
                 
                 # Device and paths
                 device: str = 'auto',
                 checkpoint_dir: str = './checkpoints',
                 log_dir: str = './logs',
                 
                 # Model specific
                 num_classes: int = 61,
                 input_size: int = 640,
                 
                 # Loss configuration
                 loss_config: Optional[Dict] = None,
                 
                 # Metrics configuration
                 metrics_config: Optional[Dict] = None):
        
        # Store all parameters
        self.epochs = epochs
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        
        self.use_mixed_precision = use_mixed_precision
        self.gradient_clipping = gradient_clipping
        self.gradient_checkpointing = gradient_checkpointing
        
        self.scheduler_type = scheduler_type
        self.warmup_epochs = warmup_epochs
        self.min_lr = min_lr
        self.cosine_restarts = cosine_restarts
        
        self.training_strategy = training_strategy
        # Progressive-only fields: zero them out when using pure_linear_probing to avoid confusion
        if training_strategy == 'pure_linear_probing':
            self.freeze_backbone_epochs = 0
            self.partial_unfreeze_epochs = 0
        else:
            self.freeze_backbone_epochs = freeze_backbone_epochs
            self.partial_unfreeze_epochs = partial_unfreeze_epochs
        self.unfreeze_last_n_layers = unfreeze_last_n_layers
        self.backbone_frozen = backbone_frozen
        
        self.save_every_epochs = save_every_epochs
        self.eval_every_epochs = eval_every_epochs
        self.log_every_steps = log_every_steps
        self.keep_last_n_checkpoints = keep_last_n_checkpoints
        
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_min_delta = early_stopping_min_delta
        
        # Device auto-detection
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_dir = Path(log_dir)
        
        self.num_classes = num_classes
        self.input_size = input_size
        
        # Default configurations
        self.loss_config = loss_config or {'loss_type': 'combined'}
        self.metrics_config = metrics_config or {'metric_type': 'comprehensive'}
        
        # Validate configuration
        self._validate_config()
    
    def _validate_config(self):
        """Validate training configuration"""
        assert self.epochs > 0, "Epochs must be positive"
        assert self.batch_size > 0, "Batch size must be positive"
        assert self.gradient_accumulation_steps > 0, "Gradient accumulation steps must be positive"
        assert 0 < self.learning_rate < 1, "Learning rate must be between 0 and 1"
        assert 0 <= self.weight_decay < 1, "Weight decay must be between 0 and 1"
        assert self.scheduler_type in ['cosine', 'multistep', 'none'], "Invalid scheduler type"
        assert self.training_strategy in ['pure_linear_probing', 'progressive', 'end_to_end'], f"Invalid training strategy: {self.training_strategy}"
        assert 0 <= self.freeze_backbone_epochs <= self.epochs, "Invalid freeze epochs"
        assert 0 <= self.partial_unfreeze_epochs <= self.epochs, "Invalid partial unfreeze epochs"
        
        logger.info(f"Training configuration validated successfully")
        logger.info(f"Effective batch size: {self.batch_size * self.gradient_accumulation_steps}")
        
    def to_dict(self) -> Dict:
        """Convert config to dictionary for serialization"""
        return {k: str(v) if isinstance(v, Path) else v for k, v in self.__dict__.items()}


class SegmentationTrainer:
    """
    Complete training controller for semantic segmentation
    
    This class orchestrates the entire training process including model management,
    optimization, scheduling, checkpointing, and metrics tracking.
    """
    
    def __init__(self, 
                 model: DINOv3SegmentationModel,
                 config: TrainingConfig):
        self.model = model
        self.config = config
        
        # Setup device
        self.device = torch.device(config.device)
        self.model.to(self.device)
        logger.info(f"Model moved to device: {self.device}")
        
        # Initialize training components
        self._setup_loss_function()
        self._setup_metrics()
        self._setup_optimizer()
        self._setup_scheduler()
        self._setup_scaler()
        self._setup_checkpointing()
        self._setup_logging()
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_metric = 0.0
        self.best_epoch = 0
        self.early_stopping_counter = 0
        self.training_history = defaultdict(list)
        
        # Enable gradient checkpointing if requested
        if config.gradient_checkpointing:
            self.model.enable_gradient_checkpointing()
            logger.info("Gradient checkpointing enabled")
    
    def _setup_loss_function(self):
        """Initialize loss function"""
        self.criterion = create_segmentation_loss(**self.config.loss_config)
        logger.info(f"Loss function initialized: {type(self.criterion).__name__}")
    
    def _setup_metrics(self):
        """Initialize evaluation metrics"""
        self.metrics = create_metrics(**self.config.metrics_config)
        # 兼容不同实现：尝试读取内部列表，否则打印类型名
        num_metrics = None
        try:
            inner = getattr(self.metrics, 'metrics', None)
            if inner is not None:
                num_metrics = len(inner)
        except Exception:
            num_metrics = None
        if num_metrics is None:
            logger.info(f"Metrics initialized: {type(self.metrics).__name__}")
        else:
            logger.info(f"Metrics initialized: {num_metrics} metrics")
    
    def _setup_optimizer(self):
        """Initialize optimizer with parameter groups"""
        # Get parameter groups with different learning rates
        param_groups = self.model.get_parameter_groups(
            base_lr=self.config.learning_rate,
            backbone_lr_ratio=0.1,  # Lower LR for backbone
            fpn_lr_ratio=1.0,
            head_lr_ratio=1.0
        )
        
        # Filter out groups that have no trainable parameters (e.g., permanently frozen backbone)
        filtered_groups = []
        for group in param_groups:
            # Convert potential generator to a concrete list to avoid exhaustion
            params_list = list(group.get('params', []))
            # Keep only trainable parameters
            trainable_params = [p for p in params_list if p.requires_grad]
            if len(trainable_params) == 0:
                continue
            # Replace the group's params with the concrete list
            new_group = dict(group)
            new_group['params'] = trainable_params
            filtered_groups.append(new_group)
        if len(filtered_groups) != len(param_groups):
            logger.info(f"Optimizer param groups filtered: {len(param_groups)} -> {len(filtered_groups)} (removed non-trainable groups)")
        param_groups = filtered_groups if filtered_groups else param_groups
        
        self.optimizer = optim.AdamW(
            param_groups,
            weight_decay=self.config.weight_decay,
            eps=1e-8
        )
        # Preserve initial learning rates for warmup (avoid compounding updates)
        for group in self.optimizer.param_groups:
            group.setdefault('initial_lr', group.get('lr', self.config.learning_rate))
        logger.info(f"Optimizer initialized with {len(param_groups)} parameter groups")
    
    def _setup_scheduler(self):
        """Initialize learning rate scheduler"""
        if self.config.scheduler_type == 'cosine':
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.epochs - self.config.warmup_epochs,
                eta_min=self.config.min_lr
            )
        elif self.config.scheduler_type == 'multistep':
            milestones = [int(self.config.epochs * 0.5), int(self.config.epochs * 0.8)]
            self.scheduler = MultiStepLR(
                self.optimizer,
                milestones=milestones,
                gamma=0.1
            )
        else:
            self.scheduler = None
            
        logger.info(f"Scheduler initialized: {self.config.scheduler_type}")
    
    def _setup_scaler(self):
        """Initialize mixed precision scaler"""
        if self.config.use_mixed_precision and self.device.type == 'cuda':
            self.scaler = GradScaler()
            logger.info("Mixed precision training enabled")
        else:
            self.scaler = None
            logger.info("Mixed precision training disabled")
    
    def _setup_checkpointing(self):
        """Initialize checkpoint manager"""
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=self.config.checkpoint_dir,
            keep_last_n=self.config.keep_last_n_checkpoints
        )
        logger.info(f"Checkpoint manager initialized: {self.config.checkpoint_dir}")
    
    def _setup_logging(self):
        """Initialize logging components"""
        # Setup training logger
        setup_training_logger(log_dir=self.config.log_dir)
        
        # Setup metrics logger for visualization
        self.metrics_logger = MetricsLogger(
            log_dir=self.config.log_dir / 'metrics'
        )
        
        logger.info(f"Logging setup completed: {self.config.log_dir}")
    
    def _apply_training_strategy(self, epoch: int):
        """🔥 SIMPLIFIED: Apply training strategy (Pure Linear Probing focused)"""
        
        if self.config.training_strategy == 'pure_linear_probing':
            # Pure Linear Probing: Keep backbone permanently frozen
            if hasattr(self.model.backbone, 'is_permanently_frozen'):
                # Using DINOv3FrozenBackbone - already permanently frozen
                if epoch == 0:
                    logger.info("✅ Pure Linear Probing: Backbone permanently frozen (official best practice)")
                    self._verify_pure_linear_probing_setup()
            else:
                # Using regular backbone - ensure it stays frozen
                if not getattr(self.model.backbone, 'is_frozen', True):
                    self.model.freeze_backbone()
                if epoch == 0:
                    logger.info("⚠️ Pure Linear Probing: Regular backbone frozen (consider using DINOv3FrozenBackbone)")
                    
        elif self.config.training_strategy in ['progressive', 'legacy']:
            # Legacy progressive training strategy (deprecated)
            if epoch == 0:
                logger.warning("⚠️ Using legacy progressive training. Consider 'pure_linear_probing' for best performance.")
            
            self._apply_legacy_progressive_strategy(epoch)
        else:
            # Default to Pure Linear Probing
            logger.warning(f"Unknown training strategy '{self.config.training_strategy}', defaulting to Pure Linear Probing")
            self.config.training_strategy = 'pure_linear_probing'
            self._apply_training_strategy(epoch)
    
    def _verify_pure_linear_probing_setup(self):
        """Verify Pure Linear Probing setup is correct"""
        # Check backbone is truly frozen
        backbone_trainable = sum(p.numel() for p in self.model.backbone.parameters() if p.requires_grad)
        if backbone_trainable > 0:
            logger.error(f"❌ Pure Linear Probing violation: {backbone_trainable} trainable backbone parameters!")
            raise RuntimeError("Pure Linear Probing requires completely frozen backbone")
        
        # Check head is trainable
        head_trainable = sum(p.numel() for p in self.model.head.parameters() if p.requires_grad)
        if head_trainable == 0:
            logger.warning("⚠️ No trainable parameters in segmentation head")
        
        logger.info(f"✅ Pure Linear Probing verified: {head_trainable:,} trainable head parameters")
    
    def _apply_legacy_progressive_strategy(self, epoch: int):
        """Apply legacy progressive training strategy (for comparison only)"""
        if epoch < self.config.freeze_backbone_epochs:
            # Stage 1: Frozen backbone
            if hasattr(self.model, 'freeze_backbone') and not getattr(self.model.backbone, 'is_frozen', False):
                self.model.freeze_backbone()
                logger.info(f"Legacy Stage 1 (Epoch {epoch}): Backbone frozen")
                
        elif epoch < self.config.partial_unfreeze_epochs:
            # Stage 2: Partial unfreezing (if supported)
            if hasattr(self.model, 'unfreeze_last_layers') and getattr(self.model.backbone, 'is_frozen', True):
                try:
                    self.model.unfreeze_last_layers(self.config.unfreeze_last_n_layers)
                    logger.info(f"Legacy Stage 2 (Epoch {epoch}): Unfroze last {self.config.unfreeze_last_n_layers} layers")
                except AttributeError:
                    logger.warning("Partial unfreezing not supported with current backbone")
                    
        else:
            # Stage 3: Full fine-tuning
            if hasattr(self.model, 'unfreeze_backbone'):
                self.model.unfreeze_backbone()
                logger.info(f"Legacy Stage 3 (Epoch {epoch}): Full fine-tuning enabled")
    
    def _warmup_lr(self, step: int, epoch: int):
        """Apply learning rate warmup"""
        if epoch < self.config.warmup_epochs:
            total_warmup_steps = len(self.train_loader) * self.config.warmup_epochs
            warmup_factor = min(1.0, step / total_warmup_steps)
            
            for param_group in self.optimizer.param_groups:
                base_lr = param_group.get('initial_lr', param_group['lr'])
                param_group['lr'] = base_lr * warmup_factor
    
    def train_epoch(self, train_loader: DataLoader, epoch: int) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        self.train_loader = train_loader  # Store for warmup
        
        # Apply training strategy
        self._apply_training_strategy(epoch)
        
        # Initialize metrics
        epoch_loss = 0.0
        epoch_main_loss = 0.0
        epoch_aux_loss = 0.0
        step_count = 0
        
        # Setup progress bar
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.config.epochs}")
        
        for step, batch in enumerate(pbar):
            # Move batch to device
            images = batch['image'].to(self.device, non_blocking=True)
            masks = batch['mask'].to(self.device, non_blocking=True)
            
            # Forward pass with mixed precision
            if self.scaler:
                with autocast():
                    main_logits, aux_logits = self.model(images, return_aux=True)
                    loss_dict = self.criterion(
                        (main_logits, aux_logits), masks,
                        return_components=True
                    )
                    total_loss = loss_dict['total_loss']
                    # Scale loss for gradient accumulation
                    total_loss = total_loss / self.config.gradient_accumulation_steps
            else:
                main_logits, aux_logits = self.model(images, return_aux=True)
                loss_dict = self.criterion(
                    (main_logits, aux_logits), masks,
                    return_components=True
                )
                total_loss = loss_dict['total_loss']
                total_loss = total_loss / self.config.gradient_accumulation_steps
            
            # Backward pass
            if self.scaler:
                self.scaler.scale(total_loss).backward()
            else:
                total_loss.backward()
            
            # Gradient accumulation and optimizer step
            if (step + 1) % self.config.gradient_accumulation_steps == 0:
                if self.scaler:
                    # Gradient clipping
                    if self.config.gradient_clipping > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), 
                            self.config.gradient_clipping
                        )
                    
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    if self.config.gradient_clipping > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), 
                            self.config.gradient_clipping
                        )
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                self.global_step += 1
                
                # Apply warmup
                self._warmup_lr(self.global_step, epoch)
            
            # Accumulate losses
            epoch_loss += total_loss.item() * self.config.gradient_accumulation_steps
            epoch_main_loss += loss_dict.get('main_loss', 0.0)
            epoch_aux_loss += loss_dict.get('aux_loss', 0.0)
            step_count += 1
            
            # Update progress bar
            current_lr = self.optimizer.param_groups[0]['lr']
            pbar.set_postfix({
                'loss': f"{total_loss.item() * self.config.gradient_accumulation_steps:.4f}",
                'lr': f"{current_lr:.2e}"
            })
            
            # Log training metrics
            if self.global_step % self.config.log_every_steps == 0:
                self.metrics_logger.log_scalar(
                    'train/loss', 
                    total_loss.item() * self.config.gradient_accumulation_steps, 
                    self.global_step
                )
                self.metrics_logger.log_scalar('train/lr', current_lr, self.global_step)
        
        # Calculate epoch averages
        avg_loss = epoch_loss / step_count
        avg_main_loss = epoch_main_loss / step_count
        avg_aux_loss = epoch_aux_loss / step_count
        
        # Step scheduler (after warmup)
        if epoch >= self.config.warmup_epochs and self.scheduler:
            self.scheduler.step()
        
        return {
            'loss': avg_loss,
            'main_loss': avg_main_loss,
            'aux_loss': avg_aux_loss,
            'lr': self.optimizer.param_groups[0]['lr']
        }
    
    def validate_epoch(self, val_loader: DataLoader, epoch: int) -> Dict[str, float]:
        """Validate for one epoch"""
        self.model.eval()
        
        # Reset metrics
        self.metrics.reset()
        total_loss = 0.0
        step_count = 0
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f"Validating Epoch {epoch+1}")
            
            for batch in pbar:
                images = batch['image'].to(self.device, non_blocking=True)
                masks = batch['mask'].to(self.device, non_blocking=True)
                
                # Forward pass
                if self.scaler:
                    with autocast():
                        main_logits, aux_logits = self.model(images, return_aux=True)
                        loss_dict = self.criterion(
                            (main_logits, aux_logits), masks,
                            return_components=True
                        )
                        batch_loss = loss_dict['total_loss']
                else:
                    main_logits, aux_logits = self.model(images, return_aux=True)
                    loss_dict = self.criterion(
                        (main_logits, aux_logits), masks,
                        return_components=True
                    )
                    batch_loss = loss_dict['total_loss']
                
                # Update metrics（在 no_grad 下仅用 argmax，不保留梯度，避免额外显存和计算）
                self.metrics.update(main_logits, masks)
                
                total_loss += batch_loss.item()
                step_count += 1
                
                # Update progress bar
                pbar.set_postfix({'val_loss': f"{batch_loss.item():.4f}"})
        
        # Compute final metrics (summary scalars only)
        metric_results = self.metrics.compute_summary()
        metric_results['loss'] = (total_loss / step_count).item() if isinstance(total_loss, torch.Tensor) else (total_loss / step_count)
        
        # 🚀 PERFORMANCE: Log feature cache performance during validation
        if hasattr(self.model, 'get_cache_stats'):
            cache_stats = self.model.get_cache_stats()
            if cache_stats and epoch % 10 == 0:  # Log every 10 epochs
                logger.debug(f"Cache performance - hit_rate: {cache_stats.get('hit_rate', 0):.3f}, "
                           f"size: {cache_stats.get('cache_size', 0)}")
        
        return metric_results
    
    def save_checkpoint(self, epoch: int, metrics: Dict[str, float], is_best: bool = False):
        """Save training checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'scaler_state_dict': self.scaler.state_dict() if self.scaler else None,
            'config': self.config.to_dict(),
            'metrics': metrics,
            'best_metric': self.best_metric,
            'training_history': dict(self.training_history)
        }
        
        self.checkpoint_manager.save_checkpoint(checkpoint, epoch, is_best)
        logger.info(f"Checkpoint saved for epoch {epoch}")
    
    def load_checkpoint(self, checkpoint_path: str) -> bool:
        """Load training checkpoint securely"""
        try:
            # 🔥 SECURITY FIX: Use secure checkpoint loading
            checkpoint = SecureCheckpointLoader.load_checkpoint(
                checkpoint_path, 
                device=self.device,
                strict=True
            )
            
            # Load model state
            self.model.load_state_dict(checkpoint['model_state_dict'])
            
            # Load optimizer state with error handling
            if 'optimizer_state_dict' in checkpoint and self.optimizer:
                try:
                    self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                except Exception as e:
                    logger.warning(f"Failed to restore optimizer state: {e}")
            
            # Load scheduler state with error handling  
            if self.scheduler and checkpoint.get('scheduler_state_dict'):
                try:
                    self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                except Exception as e:
                    logger.warning(f"Failed to restore scheduler state: {e}")
            
            # Load scaler state with error handling
            if self.scaler and checkpoint.get('scaler_state_dict'):
                try:
                    self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
                except Exception as e:
                    logger.warning(f"Failed to restore scaler state: {e}")
            
            # Restore training state
            self.current_epoch = checkpoint.get('epoch', 0)
            self.global_step = checkpoint.get('global_step', 0)
            self.best_metric = checkpoint.get('best_metric', 0.0)
            self.training_history = defaultdict(list, checkpoint.get('training_history', {}))
            
            logger.info(f"Checkpoint loaded securely from epoch {self.current_epoch}")
            return True
            
        except (SecurityError, FileNotFoundError, RuntimeError) as e:
            logger.error(f"Failed to load checkpoint securely: {str(e)}")
            return False
    
    def train(self, 
              train_loader: DataLoader, 
              val_loader: Optional[DataLoader] = None,
              resume_from: Optional[str] = None) -> Dict[str, List[float]]:
        """
        Complete training loop
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            resume_from: Checkpoint path to resume from (optional)
            
        Returns:
            Training history dictionary
        """
        logger.info("Starting training process")
        logger.info(f"Training configuration: {self.config.to_dict()}")
        
        # Resume from checkpoint if specified
        start_epoch = 0
        if resume_from and os.path.exists(resume_from):
            if self.load_checkpoint(resume_from):
                start_epoch = self.current_epoch + 1
                logger.info(f"Resuming training from epoch {start_epoch}")
        
        # Training loop
        for epoch in range(start_epoch, self.config.epochs):
            self.current_epoch = epoch
            epoch_start_time = time.time()
            
            # Training phase
            train_metrics = self.train_epoch(train_loader, epoch)
            
            # Validation phase
            val_metrics = {}
            if val_loader and epoch % self.config.eval_every_epochs == 0:
                val_metrics = self.validate_epoch(val_loader, epoch)
                
                # Log validation metrics
                for metric_name, value in val_metrics.items():
                    self.metrics_logger.log_scalar(f'val/{metric_name}', value, epoch)
            
            # Update training history
            for key, value in train_metrics.items():
                self.training_history[f'train_{key}'].append(value)
            
            for key, value in val_metrics.items():
                self.training_history[f'val_{key}'].append(value)
            
            # Check for best model
            current_metric = val_metrics.get('miou', train_metrics.get('loss', float('inf')))
            is_best = False
            
            if val_loader:  # Use validation mIoU if available
                is_best = current_metric > self.best_metric
                if is_best:
                    self.best_metric = current_metric
                    self.best_epoch = epoch
                    self.early_stopping_counter = 0
                else:
                    self.early_stopping_counter += 1
            
            # Save checkpoint
            if epoch % self.config.save_every_epochs == 0 or is_best:
                all_metrics = {**train_metrics, **val_metrics}
                self.save_checkpoint(epoch, all_metrics, is_best)
            
            # Early stopping check
            if (self.config.early_stopping_patience > 0 and 
                self.early_stopping_counter >= self.config.early_stopping_patience):
                logger.info(f"Early stopping triggered at epoch {epoch}")
                break
            
            # Log epoch summary
            epoch_time = time.time() - epoch_start_time
            logger.info(f"Epoch {epoch+1}/{self.config.epochs} completed in {epoch_time:.2f}s")
            logger.info(f"Train Loss: {train_metrics['loss']:.4f}")
            
            if val_metrics:
                logger.info(f"Val mIoU: {val_metrics.get('miou', 0):.4f}")
                logger.info(f"Val Loss: {val_metrics.get('loss', 0):.4f}")
        
        # 🚀 PERFORMANCE FIX: Cleanup training resources to prevent memory leaks
        logger.info("Cleaning up training resources...")
        
        # Clear model's feature cache
        if hasattr(self.model, 'cleanup_training_resources'):
            self.model.cleanup_training_resources()
        
        # Clear global cache manager
        cache_stats = get_cache_manager().get_global_stats()
        if cache_stats['total_caches'] > 0:
            logger.info(f"Cleaning up {cache_stats['total_caches']} feature caches "
                       f"with {cache_stats['total_cached_features']} features")
            get_cache_manager().cleanup_all_caches()
        
        logger.info("Training completed successfully")
        logger.info(f"Best model achieved mIoU: {self.best_metric:.4f} at epoch {self.best_epoch}")
        
        # Include cache performance in final report
        final_cache_stats = get_cache_manager().get_global_stats()
        if final_cache_stats['total_caches'] > 0:
            logger.info(f"Final cache performance: hit_rate={final_cache_stats['average_hit_rate']:.3f}")
        
        return dict(self.training_history)


# Factory function for easy trainer creation
def create_trainer(model: DINOv3SegmentationModel, 
                  config_dict: Optional[Dict] = None) -> SegmentationTrainer:
    """
    Factory function to create a segmentation trainer
    
    Args:
        model: DINOv3 segmentation model
        config_dict: Training configuration dictionary
        
    Returns:
        Configured segmentation trainer
    """
    # Create training configuration
    config = TrainingConfig(**(config_dict or {}))
    
    # Create and return trainer
    trainer = SegmentationTrainer(model, config)
    
    return trainer


# Training utilities and helper functions
class TrainingUtils:
    """Utility functions for training management"""
    
    @staticmethod
    def estimate_memory_usage(batch_size: int, 
                            input_size: int = 640, 
                            num_classes: int = 61,
                            mixed_precision: bool = True) -> Dict[str, float]:
        """Estimate GPU memory usage for training"""
        # Base calculations for float32
        input_memory = batch_size * 3 * input_size * input_size * 4  # 4 bytes per float32
        output_memory = batch_size * num_classes * input_size * input_size * 4
        
        # Model parameters (approximate)
        model_memory = 100 * 1024 * 1024 * 4  # ~100M parameters
        
        # Gradient memory (same as model)
        gradient_memory = model_memory
        
        # Optimizer states (AdamW: 2x model parameters)
        optimizer_memory = model_memory * 2
        
        # Mixed precision reduces activation memory
        if mixed_precision:
            input_memory *= 0.5
            output_memory *= 0.5
        
        total_mb = (input_memory + output_memory + model_memory + 
                   gradient_memory + optimizer_memory) / (1024 * 1024)
        
        return {
            'input_mb': input_memory / (1024 * 1024),
            'output_mb': output_memory / (1024 * 1024),
            'model_mb': model_memory / (1024 * 1024),
            'gradient_mb': gradient_memory / (1024 * 1024),
            'optimizer_mb': optimizer_memory / (1024 * 1024),
            'total_mb': total_mb
        }
    
    @staticmethod
    def calculate_training_time_estimate(num_samples: int,
                                       batch_size: int,
                                       epochs: int,
                                       seconds_per_batch: float = 2.0) -> Dict[str, float]:
        """Estimate total training time"""
        steps_per_epoch = num_samples // batch_size
        total_steps = steps_per_epoch * epochs
        total_seconds = total_steps * seconds_per_batch
        
        return {
            'steps_per_epoch': steps_per_epoch,
            'total_steps': total_steps,
            'total_hours': total_seconds / 3600,
            'total_days': total_seconds / (3600 * 24)
        }


if __name__ == "__main__":
    # Example usage and testing
    from models.segmentation_model import create_segmentation_model
    
    print("Testing Training Controller")
    
    # Create model
    model = create_segmentation_model('training', num_classes=62)
    
    # Create training configuration
    config = TrainingConfig(
        epochs=100,
        batch_size=4,
        gradient_accumulation_steps=8,  # Effective batch size = 32
        learning_rate=1e-4,
        use_mixed_precision=True,
        gradient_checkpointing=True,
        scheduler_type='cosine',
        freeze_backbone_epochs=10,
        partial_unfreeze_epochs=20
    )
    
    # Create trainer
    trainer = create_trainer(model, config.to_dict())
    
    # Memory usage estimate
    memory_usage = TrainingUtils.estimate_memory_usage(
        batch_size=4, 
        mixed_precision=True
    )
    print(f"Estimated GPU memory usage: {memory_usage['total_mb']:.1f} MB")
    
    # Training time estimate
    time_estimate = TrainingUtils.calculate_training_time_estimate(
        num_samples=10000,
        batch_size=4,
        epochs=100,
        seconds_per_batch=2.5
    )
    print(f"Estimated training time: {time_estimate['total_hours']:.1f} hours")
    
    print("✅ Training controller test completed successfully!")