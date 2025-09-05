# DINOv3 + UPerNet+FPN 训练框架核心模块
"""
训练框架核心模块包含:
- models: 模型定义 (DINOv3 backbone, UPerNet+FPN head)
- data: 数据处理 (MVTec-D2S数据集, 数据增强)  
- training: 训练逻辑 (训练器, 损失函数, 评估指标)
- utils: 工具函数 (检查点管理, 可视化)
"""

__version__ = "0.1.0"