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

from src.models.instance.yolo11_seg_model import YOLO11SegInstanceModel, YOLO11InstanceCriterion
from src.models.yolo11.model import YOLO11SegCore


def test_yolo11_seg_core_forward():
    model = YOLO11SegCore(num_classes=5, num_queries=8, proto_channels=16, width_mult=0.5, embedding_dim=64)
    images = torch.randn(2, 3, 224, 224)
    outputs = model(images)
    assert outputs["class_logits"].shape == (2, 8, 6)
    assert outputs["mask_logits"].shape[0] == 2
    assert outputs["mask_logits"].shape[1] == 8
    assert outputs["query_features"].shape == (2, 8, 64)
    assert outputs["retrieval_logits"].shape == (2, 8, 5)
    norms = outputs["query_features"].norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


def test_yolo11_instance_wrapper_forward():
    wrapper = YOLO11SegInstanceModel(num_classes=5, num_queries=6, proto_channels=16, width_mult=0.5, embedding_dim=64)
    images = torch.randn(1, 3, 256, 256)
    outputs = wrapper(images)
    assert outputs["class_logits"].shape == (1, 6, 6)
    assert outputs["mask_logits"].shape[1:] == (6, outputs["mask_logits"].shape[2], outputs["mask_logits"].shape[3])
    assert outputs["retrieval_logits"].shape == (1, 6, 5)


def test_yolo11_loss_backward_propagates_grads():
    wrapper = YOLO11SegInstanceModel(num_classes=3, num_queries=4, proto_channels=8, width_mult=0.5, embedding_dim=32)
    criterion = wrapper.get_loss_function({
        "loss_ce": 1.0,
        "loss_mask": 1.0,
        "loss_dice": 1.0,
        "loss_retrieval": 0.2,
        "matching_min_iou": 0.0,
    })

    images = torch.randn(1, 3, 160, 160)
    wrapper.zero_grad(set_to_none=True)
    outputs = wrapper(images)

    mask_h, mask_w = outputs["mask_logits"].shape[-2:]
    gt_mask = torch.zeros((1, mask_h, mask_w))
    gt_mask[:, mask_h // 4 : mask_h // 2, mask_w // 4 : mask_w // 2] = 1.0
    targets = {
        "masks": [gt_mask],
        "labels": [torch.tensor([1], dtype=torch.long)],
    }

    loss = criterion(outputs, targets)
    loss.backward()

    projector_params = [
        p for name, p in wrapper.core.feature_projector.named_parameters()
        if "projector" in name
    ]
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in projector_params)


def test_hungarian_respects_min_iou_threshold():
    criterion = YOLO11InstanceCriterion(num_classes=2, min_iou=0.2)
    iou_mat = torch.tensor([[0.15, 0.05], [0.08, 0.18]])
    gt_idx, pred_idx = criterion._hungarian_match(iou_mat, limit=2)
    assert gt_idx.numel() == 0
