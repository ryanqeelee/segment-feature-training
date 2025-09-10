"""
统一模型工厂系统

提供统一的模型创建接口，自动选择EoMT或传统架构，
确保向后兼容性的同时支持新的EoMT特性。

Author: AI Assistant
Date: 2025-09-09
"""

import warnings
from typing import Dict, Union, Optional, Any
import torch.nn as nn

from ..config.eomt_config import UnifiedConfig, EoMTModelConfig, LegacyModelConfig
from .instance.model import InstanceSegModel as LegacyInstanceSegModel
from .instance.eomt_model import EoMTModel


class ModelFactory:
    """统一模型工厂"""
    
    @staticmethod
    def create_model(
        config: UnifiedConfig,
        **override_kwargs
    ) -> nn.Module:
        """
        根据配置创建模型
        
        Args:
            config: 统一配置对象
            **override_kwargs: 覆盖配置的额外参数
            
        Returns:
            创建的模型实例
        """
        if config.architecture == 'eomt':
            return ModelFactory._create_eomt_model(config.model, **override_kwargs)
        elif config.architecture == 'legacy':
            return ModelFactory._create_legacy_model(config.model, **override_kwargs)
        else:
            raise ValueError(f"Unknown architecture: {config.architecture}")
    
    @staticmethod
    def _create_eomt_model(
        model_config: EoMTModelConfig,
        **override_kwargs
    ) -> EoMTModel:
        """创建EoMT模型"""
        from .instance.eomt_core import EoMTConfig as CoreEoMTConfig
        
        # 转换配置格式
        core_config = CoreEoMTConfig(
            num_classes=model_config.num_classes,
            num_queries=model_config.num_queries,
            d_model=model_config.d_model,
            num_transformer_layers=model_config.num_transformer_layers,
            transformer_dropout=model_config.transformer_dropout,
            attention_dropout=model_config.attention_dropout,
            mask_annealing_epochs=model_config.mask_annealing_epochs,
            class_loss_weight=model_config.class_loss_weight,
            mask_loss_weight=model_config.mask_loss_weight,
            dice_loss_weight=model_config.dice_loss_weight,
            deep_supervision=model_config.deep_supervision
        )
        
        # 创建模型
        model = EoMTModel(
            config=core_config,
            unfreeze_backbone_layers=model_config.unfreeze_backbone_layers,
            inject_query_layers=model_config.inject_query_layers,
            use_fpn=model_config.use_fpn,
            enable_gradient_checkpointing=model_config.enable_gradient_checkpointing,
            **override_kwargs
        )
        
        return model
    
    @staticmethod
    def _create_legacy_model(
        model_config: LegacyModelConfig,
        **override_kwargs
    ) -> LegacyInstanceSegModel:
        """创建传统模型"""
        model = LegacyInstanceSegModel(
            head_type=model_config.head_type,
            num_classes=model_config.num_classes,
            num_queries=model_config.num_queries,
            frozen_backbone=model_config.frozen_backbone,
            head_d_model=model_config.head_d_model,
            head_num_layers=model_config.head_num_layers,
            **override_kwargs
        )
        
        return model


class LegacyModelFactory:
    """传统模型工厂（向后兼容）"""
    
    @staticmethod
    def create_instance_model(
        head_type: str = 'mask2former',
        num_classes: int = 60,
        num_queries: int = 100,
        frozen_backbone: bool = True,
        head_d_model: int = 256,
        head_num_layers: int = 3,
        **kwargs
    ) -> nn.Module:
        """
        创建实例分割模型（向后兼容接口）
        
        Args:
            head_type: 头部类型 ('mask2former' 或 'eomt')
            num_classes: 类别数
            num_queries: 查询数
            frozen_backbone: 是否冻结backbone
            head_d_model: 头部模型维度
            head_num_layers: 头部层数
            **kwargs: 其他参数
            
        Returns:
            模型实例
        """
        if head_type == 'eomt':
            warnings.warn(
                "Creating EoMT model through legacy interface. "
                "Consider using ModelFactory.create_model() with UnifiedConfig for full EoMT features.",
                UserWarning
            )
            
            # 创建简化的EoMT配置
            from ..config.eomt_config import create_eomt_config
            config = create_eomt_config(
                num_classes=num_classes,
                num_queries=num_queries
            )
            
            # 应用legacy参数映射
            if isinstance(config.model, EoMTModelConfig):
                config.model.unfreeze_backbone_layers = 0 if frozen_backbone else 2
                config.model.num_transformer_layers = head_num_layers
            
            return ModelFactory.create_model(config, **kwargs)
        
        else:
            # 使用传统实现
            return LegacyInstanceSegModel(
                head_type=head_type,
                num_classes=num_classes,
                num_queries=num_queries,
                frozen_backbone=frozen_backbone,
                head_d_model=head_d_model,
                head_num_layers=head_num_layers,
                **kwargs
            )


def create_model_from_config(
    config: Union[UnifiedConfig, Dict[str, Any], str],
    **override_kwargs
) -> nn.Module:
    """
    从配置创建模型（便捷函数）
    
    Args:
        config: 配置对象、配置字典或配置文件路径
        **override_kwargs: 覆盖配置的参数
        
    Returns:
        创建的模型实例
    """
    if isinstance(config, str):
        from ..config.eomt_config import load_config
        config = load_config(config)
    elif isinstance(config, dict):
        from ..config.eomt_config import ConfigManager
        config = ConfigManager._parse_yaml_config(config)
    
    return ModelFactory.create_model(config, **override_kwargs)


def auto_select_model(
    num_classes: int = 60,
    num_queries: int = 100,
    prefer_eomt: bool = True,
    **kwargs
) -> nn.Module:
    """
    自动选择最适合的模型
    
    Args:
        num_classes: 类别数
        num_queries: 查询数 
        prefer_eomt: 是否优先选择EoMT
        **kwargs: 其他参数
        
    Returns:
        模型实例
    """
    if prefer_eomt:
        try:
            from ..config.eomt_config import create_eomt_config
            config = create_eomt_config(
                num_classes=num_classes,
                num_queries=num_queries
            )
            return ModelFactory.create_model(config, **kwargs)
        except Exception as e:
            warnings.warn(f"Failed to create EoMT model: {e}. Falling back to legacy model.")
            return LegacyModelFactory.create_instance_model(
                head_type='mask2former',
                num_classes=num_classes,
                num_queries=num_queries,
                **kwargs
            )
    else:
        return LegacyModelFactory.create_instance_model(
            head_type='mask2former',
            num_classes=num_classes,
            num_queries=num_queries,
            **kwargs
        )


# 导出
__all__ = [
    'ModelFactory',
    'LegacyModelFactory',
    'create_model_from_config',
    'auto_select_model'
]