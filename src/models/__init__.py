# 统一模型架构模块
"""
支持多种架构的统一模型系统:
- EoMT: End-to-End Object Mask Transformer (推荐)
- Legacy: 传统 DINOv3 + FPN + Mask2Former 架构
- 自动向后兼容和智能模型选择
"""

# 统一模型接口 (推荐使用)
from .model_factory import (
    ModelFactory,
    LegacyModelFactory, 
    create_model_from_config,
    auto_select_model
)

# 向后兼容的直接导入
from .instance.model import InstanceSegModel
from .instance.eomt_model import EoMTModel

# 基础组件 (高级用法)
from .dinov3_frozen_backbone import DINOv3FrozenBackbone
from .fpn import create_fpn

__all__ = [
    # 推荐的统一接口
    'ModelFactory',
    'create_model_from_config', 
    'auto_select_model',
    
    # 向后兼容接口
    'InstanceSegModel',
    'EoMTModel',
    'LegacyModelFactory',
    
    # 基础组件
    'DINOv3FrozenBackbone',
    'create_fpn'
]