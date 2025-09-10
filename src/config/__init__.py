"""
配置管理模块

提供统一的配置加载、验证和管理功能，支持EoMT和传统模型架构。
"""

from .eomt_config import (
    EoMTModelConfig,
    LegacyModelConfig,
    DatasetConfig,
    TrainingConfig,
    UnifiedConfig,
    ConfigManager,
    load_config,
    create_eomt_config,
    create_legacy_config
)

__all__ = [
    'EoMTModelConfig',
    'LegacyModelConfig',
    'DatasetConfig', 
    'TrainingConfig',
    'UnifiedConfig',
    'ConfigManager',
    'load_config',
    'create_eomt_config',
    'create_legacy_config'
]