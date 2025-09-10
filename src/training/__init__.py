# 统一训练系统
"""
支持多种架构的统一训练系统:
- UnifiedTrainer: 自动适配EoMT和传统模型的统一训练器
- TrainingAdapter: 现有代码的无缝升级工具
- 完全的向后兼容性保证
"""

# 统一训练系统 (推荐)
from .unified_trainer import UnifiedTrainer, create_trainer, create_legacy_compatible_trainer
from .training_adapter import TrainingAdapter, auto_upgrade_training_script

# 向后兼容
from .instance_trainer import InstanceTrainer

__all__ = [
    # 推荐的统一接口
    'UnifiedTrainer',
    'TrainingAdapter', 
    'create_trainer',
    'auto_upgrade_training_script',
    
    # 向后兼容
    'InstanceTrainer',
    'create_legacy_compatible_trainer'
]