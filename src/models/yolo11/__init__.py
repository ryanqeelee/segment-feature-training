# src/models/yolo11/__init__.py
# YOLO11 轻量分割模块导入入口
# 目标：统一封装 YOLO11 栈，便于实例分割集成
# RELEVANT FILES:src/models/yolo11/model.py,src/models/instance/yolo11_seg_model.py

"""YOLO11 segmentation components."""

from .model import YOLO11SegCore

__all__ = ["YOLO11SegCore"]
