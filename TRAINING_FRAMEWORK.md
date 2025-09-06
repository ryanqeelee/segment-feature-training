# DINOv3 Instance Segmentation Framework

## Overview
Production instance segmentation framework for MVTec-D2S with DINOv3 backbone and pluggable instance heads (Mask2Former-lite default, EoMT-lite optional). Provides COCO metrics and instance-ready features for retrieval.

Architecture: DINOv3-ViTB16 (frozen) → FPN → Pixel Decoder → Instance Head (Mask2Former-lite / EoMT-lite)

## Quick Start

```bash
source venv/bin/activate
python scripts/train_segmentation.py --config configs/instance_mask2former.yml --no-dry-run
# or EoMT
python scripts/train_segmentation.py --config configs/instance_eomt.yml --model-type instance_eomt --no-dry-run
```

## Core Components

### Data
- `src/data/mvtec_instance_dataset.py` — COCO 实例格式，支持在线增强、多尺度；augmented 合并由 `scripts/prepare_mvtec_d2s.py` 处理。

### Models
- `src/models/dinov3_frozen_backbone.py` — 本地 HF `safetensors` 优先加载，输出多层特征 [2,5,8,11]
- `src/models/instance/model.py` — 封装 FPN + Pixel Decoder + Instance Head
- `src/models/instance/mask2former_head.py` — Mask2Former-lite 解码器
- `src/models/instance/eomt_head.py` — Encoder-only Mask Transformer (lite)
- `src/models/instance/pixel_decoder.py` — 将多尺度特征对齐到 1/4 分辨率

### Training & Eval
- `src/training/instance_trainer.py` — 训练/验证循环（tqdm），COCO mAP/AP50/AP75/mAR 评估
- `src/eval/coco_instance_eval.py` — 基于 pycocotools 的 COCO 评估

## Configuration

- `configs/instance_mask2former.yml` — 默认实例头，paths 已分目录（checkpoints/logs）
- `configs/instance_eomt.yml` — 备选实例头，paths 已分目录

## Commands

```bash
# Mask2Former 默认
nohup python scripts/train_segmentation.py --config configs/instance_mask2former.yml --no-dry-run > logs/mask2former_$(date +%Y%m%d_%H%M%S).log 2>&1 &

# EoMT 对比
nohup python scripts/train_segmentation.py --config configs/instance_eomt.yml --model-type instance_eomt --no-dry-run > logs/eomt_$(date +%Y%m%d_%H%M%S).log 2>&1 &
```

## Notes

- 权重加载顺序：本地 HF safetensors（`DINOV3_LOCAL_WEIGHTS`，默认项目内路径）→ 本地 hub → 远程 hub
- A100 80G 建议：batch_size 24–32，num_workers 16–24；epochs 80
- 验证日志自动输出：`Epoch X/Y - Val mAP/AP50/AP75/mAR`

## Visualization

```bash
python tests/visualize_instances.py
```

## Removed Legacy

已移除语义分割（UPerNet）相关代码与配置；README 与文档已对齐实例分割主线。