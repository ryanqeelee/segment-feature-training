# YOLO12 Architecture Diagram

## High-Level Component Flow

```
                        YOLO12 Instance Segmentation Pipeline
                        =====================================

Input Image (640×640×3)
         ↓
    ┌────────────────────────────────────────────────────────────┐
    │                    YOLO12Backbone                          │
    │  ┌──────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐   │
    │  │ Stem │ →  │ C3k2    │ →  │ C3k2    │ →  │ C3k2    │   │
    │  │ Conv │    │ Stage1  │    │ Stage2  │    │ Stage3  │   │
    │  │ 3×3  │    │ k=5     │    │ k=5     │    │ k=7     │   │
    │  └──────┘    └─────────┘    └─────────┘    └─────────┘   │
    │     ↓             ↓              ↓              ↓          │
    │   /2             /4             /8    ←───C3   /16  ←───C4│
    │                                              ↓              │
    │                                       ┌─────────┐          │
    │                                       │ C3k2    │          │
    │                                       │ Stage4  │          │
    │                                       │ k=7     │          │
    │                                       └─────────┘          │
    │                                            ↓               │
    │                                          /32  ←───────C5   │
    └────────────────────────────────────────────────────────────┘
                           ↓
    ┌────────────────────────────────────────────────────────────┐
    │                     FPNNeck (Reused)                       │
    │  ┌─────────┐    ┌─────────┐    ┌─────────┐               │
    │  │   P5    │ ↗  │   P4    │ ↗  │   P3    │               │
    │  │  1×1    │    │  1×1    │    │  1×1    │               │
    │  └─────────┘    └─────────┘    └─────────┘               │
    │      ↑              ↑              ↑                       │
    │      C5            C4             C3                       │
    │  Top-down feature pyramid with 3×3 smoothing              │
    └────────────────────────────────────────────────────────────┘
                           ↓
                      P3 (80×80×fusion_channels)
                           ↓
    ┌────────────────────────────────────────────────────────────┐
    │              Area Attention (Optional)                     │
    │  ┌──────────────────┐    ┌──────────────────┐             │
    │  │ Channel Attn     │    │ Spatial Attn     │             │
    │  │ (SE-style)       │ ×  │ (Conv 7×7)       │             │
    │  └──────────────────┘    └──────────────────┘             │
    └────────────────────────────────────────────────────────────┘
                           ↓
    ┌────────────────────────────────────────────────────────────┐
    │                   Query Generation                         │
    │  1. Query Attention: Conv 1×1 → [B, Q, H×W]               │
    │  2. Softmax over spatial dimension                         │
    │  3. Weighted pooling: queries = attention @ features       │
    │  4. LayerNorm(queries) → [B, Q, C]                         │
    └────────────────────────────────────────────────────────────┘
                           ↓
         ┌─────────────────┴─────────────────┐
         ↓                                    ↓
    ┌─────────────┐                  ┌─────────────────┐
    │ Class Head  │                  │ Mask Head       │
    │ Linear      │                  │ Linear          │
    │ [B,Q,C]→    │                  │ [B,Q,C]→        │
    │ [B,Q,cls+1] │                  │ [B,Q,proto_dim] │
    └─────────────┘                  └─────────────────┘
         ↓                                    ↓
    class_logits                         mask_coeff
                                              ↓
                            ┌─────────────────────────────┐
                            │  Prototype Network          │
                            │  Conv 3×3 → Conv 1×1        │
                            │  [B,C,H,W]→[B,proto_dim,H,W]│
                            └─────────────────────────────┘
                                         ↓
                                      prototypes
                                         ↓
                            mask_logits = einsum(mask_coeff, prototypes)
                                         ↓
                                  [B, Q, H, W]
                                         ↓
    ┌────────────────────────────────────────────────────────────┐
    │              MaskedPoolingProjector (Reused)               │
    │  1. Soft masks from mask_logits                            │
    │  2. Weighted pooling of P3 features                        │
    │  3. Project to embedding_dim                               │
    │  4. L2 normalize → retrieval features                      │
    └────────────────────────────────────────────────────────────┘
                           ↓
                    query_features (L2-normalized)
                           ↓
                    retrieval_logits (classification)

Final Outputs:
  - class_logits:     [B, Q, num_classes+1]  # Object classification
  - mask_logits:      [B, Q, H, W]            # Instance masks
  - query_features:   [B, Q, embedding_dim]   # Retrieval embeddings
  - retrieval_logits: [B, Q, num_classes]     # Retrieval classification
```

---

## C3k2 Block Detailed Structure

```
C3k2 Module (Replaces CSPStage in YOLO11)
==========================================

Input: [B, in_channels, H, W]
      ↓
┌──────────────────────────────────────────┐
│         Channel Split (1:1)              │
├──────────────────┬───────────────────────┤
│   Branch 1       │      Branch 2         │
│   ┌────────────┐ │   ┌─────────────┐    │
│   │ Bottleneck │ │   │ Conv 1×1    │    │
│   │  (×N)      │ │   │ (Shortcut)  │    │
│   └────────────┘ │   └─────────────┘    │
│        ↓         │         ↓             │
│   [B,C/2,H,W]    │    [B,C/2,H,W]       │
└──────────────────┴───────────────────────┘
         ↓                    ↓
         └─────── Concat ─────┘
                  ↓
            [B, C, H, W]
                  ↓
           Conv 1×1 Fusion
                  ↓
         Output: [B, out_channels, H, W]


Bottleneck Structure (Core Innovation):
========================================

Input: [B, C, H, W]
      ↓
┌─────────────────────────────────┐
│ Conv 1×1 (channel reduction)    │
│ C → C//2                         │
│ BatchNorm2d + SiLU               │
└─────────────────────────────────┘
      ↓
┌─────────────────────────────────┐
│ Conv k×k (k=5 or k=7)           │  ← YOLO12 KEY IMPROVEMENT
│ Large kernel spatial extraction  │     (YOLO11 uses 3×3)
│ BatchNorm2d + SiLU               │
└─────────────────────────────────┘
      ↓
┌─────────────────────────────────┐
│ Conv 1×1 (channel restoration)  │
│ C//2 → C                         │
│ BatchNorm2d                      │
└─────────────────────────────────┘
      ↓
    Add (residual connection)
      ↓
Output: [B, C, H, W]
```

---

## Simplified Area Attention Structure

```
Simplified Area Attention (TensorRT-Safe)
==========================================

Input: [B, C, H, W]
      ↓
┌─────────────────────────────────────────────┐
│           Channel Attention Path             │
│  ┌─────────────────────────────────┐        │
│  │ AdaptiveAvgPool2d(1)            │        │
│  │ [B,C,H,W] → [B,C,1,1]           │        │
│  └─────────────────────────────────┘        │
│                ↓                             │
│  ┌─────────────────────────────────┐        │
│  │ Conv 1×1: C → C//reduction      │        │
│  │ SiLU activation                 │        │
│  └─────────────────────────────────┘        │
│                ↓                             │
│  ┌─────────────────────────────────┐        │
│  │ Conv 1×1: C//reduction → C      │        │
│  │ Sigmoid activation              │        │
│  └─────────────────────────────────┘        │
│                ↓                             │
│        channel_attention: [B,C,1,1]         │
└─────────────────────────────────────────────┘
                 ↓
┌─────────────────────────────────────────────┐
│           Spatial Attention Path             │
│  ┌─────────────────────────────────┐        │
│  │ Max-pool over channel dim       │        │
│  │ [B,C,H,W] → [B,1,H,W]           │        │
│  └─────────────────────────────────┘        │
│                ↓                             │
│  ┌─────────────────────────────────┐        │
│  │ Mean-pool over channel dim      │        │
│  │ [B,C,H,W] → [B,1,H,W]           │        │
│  └─────────────────────────────────┘        │
│                ↓                             │
│  ┌─────────────────────────────────┐        │
│  │ Concat: [B,1,H,W] + [B,1,H,W]  │        │
│  │ → [B,2,H,W]                     │        │
│  └─────────────────────────────────┘        │
│                ↓                             │
│  ┌─────────────────────────────────┐        │
│  │ Conv 7×7 (padding=3)            │        │
│  │ [B,2,H,W] → [B,1,H,W]           │        │
│  │ Sigmoid activation              │        │
│  └─────────────────────────────────┘        │
│                ↓                             │
│        spatial_attention: [B,1,H,W]         │
└─────────────────────────────────────────────┘
                 ↓
┌─────────────────────────────────────────────┐
│              Combine Attention               │
│  output = input × channel_attention          │
│                 × spatial_attention          │
│                                              │
│  [B,C,H,W] × [B,C,1,1] × [B,1,H,W]          │
│  = [B,C,H,W]                                 │
└─────────────────────────────────────────────┘
```

---

## YOLO11 vs YOLO12 Comparison

```
Component Comparison
====================

┌────────────────────┬──────────────────────┬──────────────────────┐
│ Component          │ YOLO11               │ YOLO12               │
├────────────────────┼──────────────────────┼──────────────────────┤
│ Basic Conv Block   │ ConvBNAct (3×3)      │ ConvBNAct (3×3)      │
│                    │ ✅ Reused 100%       │ ✅ Same              │
├────────────────────┼──────────────────────┼──────────────────────┤
│ Residual Block     │ ResidualBlock        │ C3k2 Bottleneck      │
│                    │ - Conv 1×1 → 3×3     │ - Conv 1×1 → k×k → 1×1│
│                    │                      │ - k=5 or k=7 ✨      │
├────────────────────┼──────────────────────┼──────────────────────┤
│ Stage Structure    │ CSPStage             │ C3k2Stage            │
│                    │ - Downsample + Resid │ - Downsample + C3k2  │
│                    │ - 2×2 blocks         │ - 2×2 blocks         │
├────────────────────┼──────────────────────┼──────────────────────┤
│ Backbone           │ YOLO11Backbone       │ YOLO12Backbone       │
│                    │ - 4 stages           │ - 4 stages           │
│                    │ - c3,c4,c5 outputs   │ - c3,c4,c5 outputs   │
│                    │                      │ - Same dimensions    │
├────────────────────┼──────────────────────┼──────────────────────┤
│ Neck               │ FPNNeck              │ FPNNeck              │
│                    │ ✅ Reused 100%       │ ✅ Same              │
├────────────────────┼──────────────────────┼──────────────────────┤
│ Query Generation   │ Conv 1×1 + Attention │ Area Attention +     │
│                    │                      │ Conv 1×1 + Attention │
│                    │                      │ ✨ NEW               │
├────────────────────┼──────────────────────┼──────────────────────┤
│ Prototype Net      │ Conv 3×3 → Conv 1×1  │ Conv 3×3 → Conv 1×1  │
│                    │ ✅ Reused 100%       │ ✅ Same              │
├────────────────────┼──────────────────────┼──────────────────────┤
│ Feature Projector  │ MaskedPooling        │ MaskedPooling        │
│                    │ ✅ Reused 100%       │ ✅ Import from YOLO11│
├────────────────────┼──────────────────────┼──────────────────────┤
│ Loss Function      │ YOLO11Criterion      │ YOLO11Criterion      │
│                    │ ✅ Reused 100%       │ ✅ Copy              │
├────────────────────┼──────────────────────┼──────────────────────┤
│ Parameters         │ ~15M                 │ ~16M (+6.7%)         │
├────────────────────┼──────────────────────┼──────────────────────┤
│ Expected mAP       │ Baseline             │ +2-5%                │
└────────────────────┴──────────────────────┴──────────────────────┘

Legend:
✅ = 100% code reuse
✨ = New feature (YOLO12 improvement)
```

---

## Shape Flow Example (640×640 input)

```
Input Image: [1, 3, 640, 640]
         ↓
   Stem Conv 3×3 /2
         ↓
[1, c1, 320, 320]  (c1 = 24 for width_mult=0.75)
         ↓
   C3k2 Stage1 /2
         ↓
[1, c2, 160, 160]  (c2 = 48)
         ↓
   C3k2 Stage2 /2
         ↓
[1, c3, 80, 80]    (c3 = 96) ←── C3 output
         ↓
   C3k2 Stage3 /2
         ↓
[1, c4, 40, 40]    (c4 = 144) ←── C4 output
         ↓
   C3k2 Stage4 /2
         ↓
[1, c5, 20, 20]    (c5 = 192) ←── C5 output
         ↓
   FPN Neck (top-down)
         ↓
P3: [1, 128, 80, 80]   (fusion_channels=128)
P4: [1, 128, 40, 40]
P5: [1, 128, 20, 20]
         ↓
   Use P3 only (highest resolution)
         ↓
   Area Attention (optional)
         ↓
[1, 128, 80, 80]
         ↓
   Query Generation
         ↓
Queries: [1, 100, 128]  (num_queries=100)
         ↓
   ┌────────────────┴──────────────┐
   ↓                               ↓
Class Head                    Mask Head
   ↓                               ↓
[1, 100, 61]                  [1, 100, 32]
class_logits                  mask_coeff
                                   ↓
                          Prototype Network
                                   ↓
                          [1, 32, 80, 80]
                              prototypes
                                   ↓
                          einsum with mask_coeff
                                   ↓
                          [1, 100, 80, 80]
                            mask_logits
                                   ↓
                          MaskedPoolingProjector
                                   ↓
                          [1, 100, 256]
                          query_features
                                   ↓
                          Retrieval Head
                                   ↓
                          [1, 100, 60]
                          retrieval_logits
```

---

## TensorRT Safety Validation

```
ONNX Export Validation Flow
============================

Python Model (YOLO12SegCore)
         ↓
   torch.onnx.export()
         ↓
ONNX Graph (.onnx file)
         ↓
   onnx.checker.check_model()
         ↓
┌────────────────────────────────────┐
│  Operator Whitelist Check          │
│  ✅ Conv                           │
│  ✅ BatchNormalization             │
│  ✅ Relu / Silu                    │
│  ✅ Add / Mul                      │
│  ✅ Sigmoid / Softmax              │
│  ✅ Concat / Split                 │
│  ✅ Resize (interpolate)           │
│  ✅ ReduceMean / ReduceMax         │
│  ✅ Einsum (simple patterns)       │
│  ❌ Custom ops / unsupported ops   │
└────────────────────────────────────┘
         ↓
   onnxruntime.InferenceSession()
         ↓
Inference Test (compare with PyTorch)
         ↓
┌────────────────────────────────────┐
│  Numerical Accuracy Check          │
│  atol = 1e-4                       │
│  rtol = 1e-5                       │
│  ✅ Pass: Ready for TensorRT       │
│  ❌ Fail: Debug & fix              │
└────────────────────────────────────┘
         ↓
   TensorRT Conversion (Day 4+)
         ↓
TensorRT Engine (.trt file)
         ↓
   Production Deployment
```

---

## Memory Layout Example

```
Training Batch (batch_size=8, 640×640)
=======================================

GPU Memory Breakdown (~16GB peak on A100):

┌────────────────────────────────────┐
│ Input Images                       │  ~6 MB
│ [8, 3, 640, 640] × 4 bytes         │
├────────────────────────────────────┤
│ Backbone Activations               │  ~150 MB
│ - C3: [8, 96, 80, 80]              │
│ - C4: [8, 144, 40, 40]             │
│ - C5: [8, 192, 20, 20]             │
│ + intermediate activations         │
├────────────────────────────────────┤
│ FPN Features                       │  ~50 MB
│ - P3: [8, 128, 80, 80]             │
│ - P4: [8, 128, 40, 40]             │
│ - P5: [8, 128, 20, 20]             │
├────────────────────────────────────┤
│ Query Features                     │  ~0.5 MB
│ [8, 100, 128]                      │
├────────────────────────────────────┤
│ Predictions                        │  ~40 MB
│ - class_logits: [8, 100, 61]      │
│ - mask_logits: [8, 100, 80, 80]   │
│ - prototypes: [8, 32, 80, 80]     │
│ - query_features: [8, 100, 256]   │
├────────────────────────────────────┤
│ Gradients                          │  ~250 MB
│ (same size as all parameters)     │
├────────────────────────────────────┤
│ Optimizer State (AdamW)            │  ~500 MB
│ (2× parameter size for momentum)  │
├────────────────────────────────────┤
│ Mixed Precision Overhead           │  ~100 MB
│ (FP32 master weights)             │
└────────────────────────────────────┘
Total: ~1.1 GB per batch

With gradient accumulation (×4 steps):
  Peak memory: ~4.4 GB
  Effective batch size: 32
```

---

## File Dependency Graph

```
YOLO12 Implementation Dependency Graph
=======================================

configs/instance_yolo12.yml
         ↓
scripts/train_segmentation.py
         ↓ (imports)
src/models/instance/yolo12_seg_model.py
         ↓ (imports)
src/models/yolo12/model.py
         ↓ (imports)
    ┌────┴─────┬──────────────────────┐
    ↓          ↓                      ↓
c3k2_blocks.py  area_attention.py    yolo11/feature_head.py
                                              ↓
                                    MaskedPoolingProjector
                                        (100% reused)

Legend:
  Solid line → New implementation
  Dashed line → Reused component
```

---

## Testing Pyramid

```
Testing Strategy
================

                  ┌────────────┐
                  │ Integration│  ← Full 200-epoch training
                  │   Test     │    Compare with YOLO11
                  └────────────┘
                        ↑
                  ┌────────────┐
                  │  ONNX      │  ← CRITICAL: TensorRT validation
                  │  Export    │    3 tests (Day 3)
                  │  Tests     │
                  └────────────┘
                        ↑
                  ┌────────────┐
                  │ Integration│  ← 5-epoch smoke test
                  │  Smoke     │    Dry-run validation
                  │  Tests     │
                  └────────────┘
                        ↑
              ┌───────────────────┐
              │   Unit Tests      │  ← Module-level tests
              │   (8 tests)       │    - C3k2 forward/backward
              │   - C3k2          │    - Area attention
              │   - Backbone      │    - Loss function
              │   - Attention     │    - Shape validation
              │   - Loss          │
              └───────────────────┘

Test Count by Type:
- Unit tests: 8 (pytest)
- ONNX tests: 3 (critical)
- Integration: 2 (smoke + full)
Total: 13 tests
```

---

This architecture document provides visual understanding of the YOLO12 implementation. Use it alongside IMPLEMENTATION_PLAN.md for detailed specifications.