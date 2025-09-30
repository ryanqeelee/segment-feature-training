# src/models/yolo12/__init__.py
# YOLO12 模块导出入口
# 目标：统一封装 YOLO12 栈，便于实例分割集成
# RELEVANT FILES:src/models/yolo12/model.py,src/models/instance/yolo12_seg_model.py

"""YOLO12 segmentation components with C3k2 and Area Attention."""

from .model import YOLO12SegCore, YOLO12Backbone
from .c3k2_blocks import C3k2, C3k2Stage, Bottleneck
from .area_attention import SimplifiedAreaAttention, AreaAttentionBlock

__all__ = [
    "YOLO12SegCore",
    "YOLO12Backbone",
    "C3k2",
    "C3k2Stage",
    "Bottleneck",
    "SimplifiedAreaAttention",
    "AreaAttentionBlock",
]