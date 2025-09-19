# tests/test_yolo11_model.py
# YOLO11 模型单元测试
# 目标：验证分割输出与检索向量维度正确
# RELEVANT FILES:src/models/yolo11/model.py,src/models/instance/yolo11_seg_model.py

import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.instance.yolo11_seg_model import YOLO11SegInstanceModel
from src.models.yolo11.model import YOLO11SegCore


def test_yolo11_seg_core_forward():
    model = YOLO11SegCore(num_classes=5, num_queries=8, proto_channels=16, width_mult=0.5, embedding_dim=64)
    images = torch.randn(2, 3, 224, 224)
    outputs = model(images)
    assert outputs["class_logits"].shape == (2, 8, 6)
    assert outputs["mask_logits"].shape[0] == 2
    assert outputs["mask_logits"].shape[1] == 8
    assert outputs["query_features"].shape == (2, 8, 64)


def test_yolo11_instance_wrapper_forward():
    wrapper = YOLO11SegInstanceModel(num_classes=5, num_queries=6, proto_channels=16, width_mult=0.5, embedding_dim=64)
    images = torch.randn(1, 3, 256, 256)
    outputs = wrapper(images)
    assert outputs["class_logits"].shape == (1, 6, 6)
    assert outputs["mask_logits"].shape[1:] == (6, outputs["mask_logits"].shape[2], outputs["mask_logits"].shape[3])
