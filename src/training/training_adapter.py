"""
训练脚本适配器

为现有训练脚本提供无缝的EoMT集成，保持API兼容性的同时
自动识别和适配EoMT特性。

Author: AI Assistant  
Date: 2025-09-09
"""

import warnings
from typing import Dict, List, Optional, Any, Union, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..config.eomt_config import UnifiedConfig, load_config
from ..models.model_factory import ModelFactory, create_model_from_config
from .unified_trainer import UnifiedTrainer, create_legacy_compatible_trainer


class TrainingAdapter:
    """训练适配器 - 为现有代码提供平滑的EoMT集成"""
    
    @staticmethod
    def create_model_and_trainer(
        config_path: str,
        optimizer_factory: Optional[callable] = None,
        device: Optional[torch.device] = None,
        **override_kwargs
    ) -> Tuple[nn.Module, UnifiedTrainer]:
        """
        从配置文件创建模型和训练器
        
        Args:
            config_path: 配置文件路径
            optimizer_factory: 优化器工厂函数，接受参数组作为输入
            device: 训练设备
            **override_kwargs: 覆盖配置的参数
            
        Returns:
            (model, trainer) 元组
        """
        # 加载配置
        config = load_config(config_path)
        
        # 验证配置
        from ..config.eomt_config import ConfigManager
        errors = ConfigManager.validate_config(config)
        if errors:
            raise ValueError(f"Configuration validation failed: {errors}")
        
        # 创建模型
        model = ModelFactory.create_model(config, **override_kwargs)
        
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        model = model.to(device)
        
        # 创建优化器
        if optimizer_factory is not None:
            # 获取模型参数组
            if hasattr(model, 'get_parameter_groups'):
                param_groups = model.get_parameter_groups(config.training.learning_rate)
            else:
                param_groups = [{'params': model.parameters(), 'lr': config.training.learning_rate}]
            
            optimizer = optimizer_factory(param_groups)
        else:
            # 默认优化器
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=config.training.learning_rate,
                weight_decay=config.training.weight_decay
            )
        
        # 创建训练器
        trainer = UnifiedTrainer(model, config, optimizer, device)
        
        return model, trainer
    
    @staticmethod
    def adapt_legacy_training_loop(
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        coco_gt: Any,
        epochs: int = 80,
        learning_rate: float = 0.0005,
        weight_decay: float = 0.01,
        gradient_clipping: float = 0.5,
        use_mixed_precision: bool = True,
        device: Optional[torch.device] = None,
        save_dir: str = './checkpoints',
        log_every: int = 100,
        eval_every: int = 1,
        save_every: int = 1
    ) -> Dict[str, Any]:
        """
        适配现有的训练循环代码
        
        Args:
            model: 模型实例
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            coco_gt: COCO格式的ground truth
            epochs: 训练轮数
            learning_rate: 学习率
            weight_decay: 权重衰减
            gradient_clipping: 梯度裁剪
            use_mixed_precision: 混合精度训练
            device: 训练设备
            save_dir: 保存目录
            log_every: 日志间隔
            eval_every: 评估间隔
            save_every: 保存间隔
            
        Returns:
            训练历史记录
        """
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        model = model.to(device)
        
        # 创建优化器
        if hasattr(model, 'get_parameter_groups'):
            param_groups = model.get_parameter_groups(learning_rate)
            optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
        else:
            optimizer = torch.optim.AdamW(
                model.parameters(), 
                lr=learning_rate, 
                weight_decay=weight_decay
            )
        
        # 创建训练器
        trainer = create_legacy_compatible_trainer(
            model=model,
            optimizer=optimizer,
            device=device,
            gradient_clipping=gradient_clipping,
            use_mixed_precision=use_mixed_precision
        )
        
        # 训练循环
        history = {
            'train_loss': [],
            'val_metrics': []
        }
        
        best_ap = 0.0
        
        for epoch in range(epochs):
            print(f"\n=== Epoch {epoch + 1}/{epochs} ===")
            
            # 训练
            train_metrics = trainer.train_one_epoch(train_loader, epoch)
            history['train_loss'].append(train_metrics.get('total_loss', 0.0))
            
            print(f"Train Loss: {train_metrics.get('total_loss', 0.0):.4f}")
            
            # 验证
            if (epoch + 1) % eval_every == 0:
                val_metrics = trainer.validate(val_loader, coco_gt)
                history['val_metrics'].append(val_metrics)
                
                current_ap = val_metrics.get('AP', 0.0)
                print(f"Validation AP: {current_ap:.4f}")
                
                # 保存最佳模型
                if current_ap > best_ap:
                    best_ap = current_ap
                    import os
                    os.makedirs(save_dir, exist_ok=True)
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'best_ap': best_ap,
                        'config': getattr(trainer, 'config', None)
                    }, f"{save_dir}/best_model.pth")
            
            # 定期保存
            if (epoch + 1) % save_every == 0:
                import os
                os.makedirs(save_dir, exist_ok=True)
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_metrics': train_metrics,
                    'config': getattr(trainer, 'config', None)
                }, f"{save_dir}/checkpoint_epoch_{epoch+1}.pth")
        
        print(f"\nTraining completed. Best AP: {best_ap:.4f}")
        return history
    
    @staticmethod
    def upgrade_existing_model(
        model_path: str,
        target_architecture: str = 'eomt',
        num_classes: Optional[int] = None,
        num_queries: Optional[int] = None
    ) -> nn.Module:
        """
        升级现有模型到新架构
        
        Args:
            model_path: 现有模型路径
            target_architecture: 目标架构 ('eomt' 或 'legacy')
            num_classes: 类别数（可选，从模型推断）
            num_queries: 查询数（可选，从模型推断）
            
        Returns:
            升级后的模型
        """
        # 加载现有模型
        checkpoint = torch.load(model_path, map_location='cpu')
        
        # 尝试从checkpoint中获取配置信息
        old_config = checkpoint.get('config', {})
        model_state = checkpoint.get('model_state_dict', checkpoint)
        
        # 推断模型参数
        if num_classes is None:
            # 从state_dict推断类别数
            for key in model_state:
                if 'class' in key and 'weight' in key:
                    num_classes = model_state[key].shape[0]
                    break
            num_classes = num_classes or 60
        
        if num_queries is None:
            # 从state_dict推断查询数
            for key in model_state:
                if 'query' in key and len(model_state[key].shape) >= 2:
                    num_queries = model_state[key].shape[0]
                    break
            num_queries = num_queries or 100
        
        print(f"Upgrading model: {num_classes} classes, {num_queries} queries -> {target_architecture}")
        
        # 创建新模型
        if target_architecture == 'eomt':
            from ..config.eomt_config import create_eomt_config
            config = create_eomt_config(
                num_classes=num_classes,
                num_queries=num_queries
            )
            new_model = ModelFactory.create_model(config)
        else:
            from ..config.eomt_config import create_legacy_config
            config = create_legacy_config(
                head_type='mask2former',
                num_classes=num_classes,
                num_queries=num_queries
            )
            new_model = ModelFactory.create_model(config)
        
        # 尝试迁移权重
        try:
            # 智能权重迁移
            new_state = new_model.state_dict()
            transferred = 0
            
            for key in new_state:
                if key in model_state:
                    if new_state[key].shape == model_state[key].shape:
                        new_state[key] = model_state[key]
                        transferred += 1
                    else:
                        print(f"Shape mismatch for {key}: {new_state[key].shape} vs {model_state[key].shape}")
            
            new_model.load_state_dict(new_state)
            print(f"Successfully transferred {transferred} layers")
            
        except Exception as e:
            warnings.warn(f"Failed to transfer weights: {e}. Using random initialization.")
        
        return new_model


class LegacyTrainerAdapter:
    """传统训练器适配器 - 无缝替换InstanceTrainer"""
    
    def __init__(
        self, 
        model: nn.Module, 
        optimizer: torch.optim.Optimizer, 
        device: torch.device, 
        scaler=None
    ):
        """初始化适配器"""
        warnings.warn(
            "LegacyTrainerAdapter is deprecated. "
            "Consider using UnifiedTrainer for better EoMT support.",
            DeprecationWarning
        )
        
        self.trainer = create_legacy_compatible_trainer(
            model=model,
            optimizer=optimizer,
            device=device,
            scaler=scaler
        )
        
        # 兼容性属性
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.scaler = scaler
        self.max_grad_norm = None
    
    def train_one_epoch(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        """训练一个epoch（兼容接口）"""
        return self.trainer.train_one_epoch(loader, epoch)
    
    def validate(self, loader: DataLoader, coco_gt) -> Dict[str, float]:
        """验证（兼容接口）"""
        return self.trainer.validate(loader, coco_gt)


# 便捷函数
def create_model_from_yaml(config_path: str, **kwargs) -> nn.Module:
    """从YAML配置创建模型"""
    return create_model_from_config(config_path, **kwargs)


def auto_upgrade_training_script(
    config_path: str,
    prefer_eomt: bool = True,
    backup_legacy: bool = True
) -> Tuple[nn.Module, UnifiedTrainer, UnifiedConfig]:
    """
    自动升级训练脚本到最新架构
    
    Args:
        config_path: 配置文件路径
        prefer_eomt: 是否优先选择EoMT
        backup_legacy: 是否保留legacy fallback
        
    Returns:
        (model, trainer, config) 元组
    """
    try:
        config = load_config(config_path)
        
        # 如果配置指定了legacy但用户偏好EoMT，给出建议
        if config.architecture == 'legacy' and prefer_eomt:
            print("💡 Configuration uses legacy architecture. Consider upgrading to EoMT for better performance.")
            if input("Upgrade to EoMT? (y/n): ").lower() == 'y':
                config.architecture = 'eomt'
                # 转换配置
                if hasattr(config.model, 'head_type'):
                    from ..config.eomt_config import EoMTModelConfig
                    config.model = EoMTModelConfig(
                        num_classes=config.model.num_classes,
                        num_queries=config.model.num_queries
                    )
        
        model = ModelFactory.create_model(config)
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        
        # 创建优化器
        if hasattr(model, 'get_parameter_groups'):
            param_groups = model.get_parameter_groups(config.training.learning_rate)
        else:
            param_groups = [{'params': model.parameters(), 'lr': config.training.learning_rate}]
        
        optimizer = torch.optim.AdamW(param_groups, weight_decay=config.training.weight_decay)
        
        trainer = UnifiedTrainer(model, config, optimizer, device)
        
        return model, trainer, config
        
    except Exception as e:
        if backup_legacy:
            warnings.warn(f"Auto-upgrade failed: {e}. Using legacy fallback.")
            # 返回基本的legacy实现
            from ..models.instance.model import InstanceSegModel
            model = InstanceSegModel(head_type='mask2former')
            
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = model.to(device)
            
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
            trainer = create_legacy_compatible_trainer(model, optimizer, device)
            
            # 创建最小配置
            from ..config.eomt_config import create_legacy_config
            config = create_legacy_config()
            
            return model, trainer, config
        else:
            raise


# 导出
__all__ = [
    'TrainingAdapter',
    'LegacyTrainerAdapter',
    'create_model_from_yaml',
    'auto_upgrade_training_script'
]