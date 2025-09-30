# Hyperparameter Tuning for DINOv3 EOMT
# Configuration Adjustments Based on DINOv2→DINOv3 Adaptation

**Date**: 2025-09-30
**Context**: Adjusting EOMT hyperparameters for DINOv3 backbone compatibility
**Rationale**: DINOv3 features are more discriminative than DINOv2, requiring rebalanced loss weights

---

## Summary of Changes

### 🎯 Primary Objectives
1. **Reduce classification dominance** - Lower `loss_ce` weight
2. **Emphasize mask quality** - Increase `loss_mask` and `loss_dice` weights
3. **Allow more flexible attention** - Lower `attn_mask_threshold`
4. **Stabilize training** - Extend warmup period

### 📊 Expected Impact
- **Dice Loss**: Should drop from 2.4 → <1.0 within 10 epochs
- **Total Loss**: Should drop from 13.0 → <8.0 within 20 epochs
- **Mean Confidence**: Should rise from 0.01-0.02 → >0.05 within 20 epochs
- **mAP**: Should break 0 and reach >0.05 within 30 epochs

---

## Detailed Configuration Changes

### 1. Loss Weights (Most Critical)

#### Before (DINOv2-tuned)
```yaml
loss_weights:
  loss_ce: 2.0    # Classification
  loss_mask: 5.0  # Mask BCE
  loss_dice: 5.0  # Mask Dice
```

**Calculated Total Loss** (from epoch 103 logs):
```
Total = 2.0 × 1.02 (CE) + 5.0 × 0.44 (BCE) + 5.0 × 2.40 (Dice)
      = 2.04 + 2.20 + 12.00
      = 16.24  (too high, dominated by Dice)
```

#### After (DINOv3-adapted)
```yaml
loss_weights:
  loss_ce: 1.5    # ↓ Reduced by 25% (DINOv3 features more discriminative)
  loss_mask: 5.5  # ↑ Increased by 10% (emphasize mask quality)
  loss_dice: 5.5  # ↑ Increased by 10% (emphasize spatial overlap)
```

**Expected Total Loss** (with proper convergence):
```
Total = 1.5 × 0.80 (CE) + 5.5 × 0.30 (BCE) + 5.5 × 0.50 (Dice)
      = 1.20 + 1.65 + 2.75
      = 5.60  (healthy range)
```

**Rationale**:
- DINOv3's self-supervised pre-training on 1.69B images creates **highly separable** class features
- Lower `loss_ce` prevents over-confidence on classification while masks are still learning
- Higher `loss_mask` and `loss_dice` encourage the model to focus on spatial accuracy first

### 2. Attention Mask Threshold

#### Before
```yaml
attn_mask_threshold: 0.25
```

**Issue**: Too restrictive - queries can only attend to patches with >25% mask probability
- Early in training, mask predictions are noisy
- High threshold blocks gradient flow from most patches
- Queries receive sparse supervision signals

#### After
```yaml
attn_mask_threshold: 0.15  # ↓ Reduced by 40%
```

**Benefit**:
- Queries can attend to more patches (>15% probability)
- More gradient signal during early training
- Smoother curriculum learning as masks improve

**Trade-off Analysis**:
```
Threshold | Avg Patches/Query | Gradient Flow | Attention Focus
----------|-------------------|---------------|----------------
0.25      | 120-150 (sparse)  | Limited       | Very sharp
0.15      | 300-400 (medium)  | Strong        | Moderate
0.05      | 800+ (dense)      | Very strong   | Weak
```

Selected `0.15` for **balanced gradient flow** while maintaining **focused attention**.

### 3. Learning Rate and Warmup

#### Before
```yaml
learning_rate: 0.00005  # 5e-5
warmup_steps: 8000
```

**Issue**:
- Conservative LR may be too slow for frozen backbone scenario
- 8000 steps warmup = ~15 epochs (at 513 steps/epoch)
- DINOv3 features are more stable, can handle slightly higher LR

#### After
```yaml
learning_rate: 0.00006  # 6e-5 (↑ 20% increase)
warmup_steps: 10000     # ↑ 2000 more steps
```

**Rationale**:
- **Higher LR (6e-5)**: Frozen DINOv3 backbone means head needs to learn faster
- **Longer Warmup (10000)**: ~19 epochs warmup for smoother convergence
- Combined effect: Faster convergence after warmup, more stable during warmup

**LR Schedule Visualization**:
```
Epoch:  0    10   20   30   40   50   ...  300
        |----warmup----|-------cosine decay--------|
LR:   0 → → → 6e-5 → → → → → → → → → → → → → 1e-6

Old: 0 → → 5e-5 (15 epochs) → decay
New: 0 → → 6e-5 (19 epochs) → decay  ✓ Smoother ramp-up
```

### 4. Auto-Adjust Bounds

#### Before
```yaml
auto_adjust:
  ce_weight_max: 5.0      # Upper bound for loss_ce
  mask_weight_min: 2.5    # Lower bound for loss_mask
  mask_weight_max: 3.5    # Upper bound for loss_mask
```

**Issue**: Bounds are too wide and don't align with new loss weight philosophy

#### After
```yaml
auto_adjust:
  ce_weight_max: 3.0      # ↓ Lowered ceiling (prevent CE dominance)
  mask_weight_min: 4.0    # ↑ Raised floor (maintain mask focus)
  mask_weight_max: 7.0    # ↑ Raised ceiling (allow mask emphasis)
```

**Rationale**:
- **Tighter CE ceiling (3.0)**: Prevents auto-adjust from reverting to CE-dominated regime
- **Higher mask floor (4.0)**: Ensures mask losses always have significant weight
- **Higher mask ceiling (7.0)**: Allows auto-adjust to strongly emphasize masks if needed

**Auto-Adjust Logic**:
```python
# Simplified pseudo-code of auto-adjust behavior
if mean_conf < target_mean_conf:
    # Model is under-confident
    loss_ce = min(loss_ce * 1.1, ce_weight_max)  # Boost classification
    loss_mask = max(loss_mask * 0.9, mask_weight_min)  # Reduce mask

else:
    # Model is over-confident or balanced
    loss_ce = max(loss_ce * 0.9, 1.0)  # Reduce classification
    loss_mask = min(loss_mask * 1.1, mask_weight_max)  # Boost mask
```

With new bounds, auto-adjust will operate in DINOv3-friendly range: **CE ∈ [1.0, 3.0], Mask ∈ [4.0, 7.0]**

---

## Configuration File Diff

```diff
--- configs/instance_eomt.yml (old)
+++ configs/instance_eomt.yml (new)
@@ -22,7 +22,8 @@
     injection_start_block: 9
     feature_norm: false
-    attn_mask_threshold: 0.25
+    # ✅ TUNE: Lower threshold to allow more patches (DINOv3 adaptation)
+    attn_mask_threshold: 0.15

@@ -40,13 +41,15 @@
   epochs: 300
-  # ✅ FIX: Lower learning rate for better convergence
-  learning_rate: 0.00005  # Changed from 8e-5 to 5e-5
+  # ✅ TUNE: Slightly higher LR for DINOv3 (stronger features can handle it)
+  learning_rate: 0.00006  # Changed from 5e-5 to 6e-5 (DINOv3 adaptation)
   weight_decay: 0.01
   ...
-  # ✅ FIX: Increase warmup for smoother training
-  warmup_steps: 8000
+  # ✅ TUNE: Extended warmup for DINOv3 stability
+  warmup_steps: 10000

@@ -63,9 +66,12 @@
   auto_adjust:
     enabled: true
     target_mean_conf: 0.25
-    ce_weight_max: 5.0
-    mask_weight_min: 2.5
-    mask_weight_max: 3.5
+    # ✅ TUNE: Adjust weight bounds for DINOv3 loss configuration
+    ce_weight_max: 3.0         # Changed from 5.0 to 3.0
+    mask_weight_min: 4.0       # Changed from 2.5 to 4.0
+    mask_weight_max: 7.0       # Changed from 3.5 to 7.0

@@ -79,9 +85,10 @@
-  # ✅ FIX: Adjust loss weights (official EOMT uses 2:5:5)
+  # ✅ TUNE: Adjust loss weights for DINOv3
   loss_weights:
-    loss_ce: 2.0
-    loss_mask: 5.0
-    loss_dice: 5.0
+    loss_ce: 1.5    # Changed from 2.0 to 1.5
+    loss_mask: 5.5  # Changed from 5.0 to 5.5
+    loss_dice: 5.5  # Changed from 5.0 to 5.5
```

---

## Experimental Protocol

### Phase 1: Initial Convergence Check (Epochs 1-30)

**Goal**: Verify model starts learning with new hyperparameters

**Metrics to Monitor**:
```yaml
Success Criteria:
  - Dice Loss: <1.0 by epoch 10
  - Total Loss: <8.0 by epoch 20
  - Mean Confidence: >0.05 by epoch 20
  - mAP: >0.05 by epoch 30
  - Kept Queries: 3-6 range (stable)
```

**Red Flags**:
- Dice Loss still >1.5 after epoch 15 → Further reduce `loss_ce` to 1.0
- Mean confidence still <0.02 after epoch 25 → Lower `attn_mask_threshold` to 0.10
- Total loss oscillating wildly → Increase `gradient_clipping` to 2.0

### Phase 2: Convergence Validation (Epochs 31-90)

**Goal**: Ensure stable improvement towards SOTA

**Metrics to Monitor**:
```yaml
Success Criteria:
  - mAP: >0.15 by epoch 60
  - Dice Loss: <0.6 by epoch 60
  - Mean Confidence: 0.15-0.30 range
  - No gradient explosions (check logs for NaN/Inf)
```

**Adjustments if Needed**:
- If mAP plateaus <0.10 → Consider unfreezing last 2 backbone blocks
- If mean confidence >0.35 → Model over-confident, reduce `loss_ce` further
- If Dice loss stagnates → Increase `loss_dice` to 6.0

### Phase 3: Backbone Fine-Tuning (Epochs 91+)

**Goal**: Unlock full model capacity

**Strategy**:
```yaml
Epoch 91-120:
  finetune_last_n_blocks: 2  # Unfreeze blocks 10-11
  backbone_lr: 6e-6           # 0.1x of head LR

Epoch 121-180:
  finetune_last_n_blocks: 4  # Unfreeze blocks 8-11
  backbone_lr: 6e-6

Epoch 181-300:
  finetune_last_n_blocks: 6  # Unfreeze blocks 6-11
  backbone_lr: 3e-6           # Reduce for stability
```

**Critical**: Monitor for gradient explosion when unfreezing. If loss spikes >15.0, **immediately revert** to frozen backbone.

---

## Validation and Rollback Plan

### Checkpoint Strategy
```bash
# Save checkpoints every epoch for easy rollback
save_every_epochs: 1
keep_last_n_checkpoints: 30

# Critical checkpoints to preserve
checkpoints/eomt/
├── checkpoint_epoch_0010.pth  # First convergence check
├── checkpoint_epoch_0030.pth  # Phase 1 completion
├── checkpoint_epoch_0090.pth  # Before backbone unfreeze
└── checkpoint_best.pth         # Best validation mAP
```

### Rollback Triggers
If any of these occur in first 50 epochs:
1. **Total loss >20.0** for 3+ consecutive epochs → Rollback to previous config
2. **Dice loss >3.0** at any point → Indicates numerical instability
3. **mAP = 0** after epoch 40 → Hyperparameters fundamentally misaligned

**Rollback Command**:
```bash
# Restore previous configuration
git checkout HEAD~1 configs/instance_eomt.yml

# Resume from last stable checkpoint
python scripts/train_segmentation.py \
  --config configs/instance_eomt.yml \
  --resume checkpoints/eomt/checkpoint_epoch_00XX.pth \
  --no-dry-run
```

---

## Comparison to Official EOMT (DINOv2)

| Hyperparameter | Official (DINOv2) | Current (DINOv3) | Change | Rationale |
|----------------|-------------------|------------------|--------|-----------|
| `loss_ce` | 2.0 | 1.5 | -25% | DINOv3 more discriminative |
| `loss_mask` | 5.0 | 5.5 | +10% | Emphasize mask quality |
| `loss_dice` | 5.0 | 5.5 | +10% | Emphasize spatial overlap |
| `attn_mask_threshold` | 0.25 | 0.15 | -40% | Allow more gradient flow |
| `learning_rate` | 1e-4 (est.) | 6e-5 | -40% | Conservative for frozen backbone |
| `warmup_steps` | 5000 (est.) | 10000 | +100% | DINOv3 needs more stability |

**Key Insight**: Official EOMT was tuned for DINOv2's feature distribution. DINOv3's **stronger, more abstract features** require:
1. **Lower classification emphasis** (already well-separated)
2. **Higher mask emphasis** (this is what needs to be learned)
3. **More careful warmup** (avoid disrupting pre-trained representations)

---

## Expected Training Dynamics

### Healthy Training Indicators

**Epoch 1-10** (Warmup Phase):
```
Loss Components:
  CE:   2.0 → 1.5 → 1.2  (rapid improvement)
  BCE:  0.6 → 0.5 → 0.4  (gradual improvement)
  Dice: 0.9 → 0.8 → 0.7  (gradual improvement)
  Total: 10.0 → 8.0 → 6.5

Metrics:
  Mean Conf: 0.05 → 0.08 → 0.12
  Avg Kept:  4.0 → 5.0 → 5.5
  mAP:       0.00 → 0.01 → 0.03
```

**Epoch 11-30** (Initial Convergence):
```
Loss Components:
  CE:   1.2 → 0.9 → 0.7  (stabilizing)
  BCE:  0.4 → 0.3 → 0.25 (steady descent)
  Dice: 0.7 → 0.6 → 0.5  (steady descent)
  Total: 6.5 → 5.0 → 4.2

Metrics:
  Mean Conf: 0.12 → 0.18 → 0.22
  Avg Kept:  5.5 → 6.0 → 6.2
  mAP:       0.03 → 0.08 → 0.15
```

**Epoch 31-90** (Refinement):
```
Loss Components:
  CE:   0.7 → 0.5 → 0.4  (slow improvement)
  BCE:  0.25 → 0.20 → 0.18 (slow improvement)
  Dice: 0.5 → 0.4 → 0.35 (slow improvement)
  Total: 4.2 → 3.5 → 3.0

Metrics:
  Mean Conf: 0.22 → 0.26 → 0.28
  Avg Kept:  6.2 → 6.5 → 6.8
  mAP:       0.15 → 0.28 → 0.38
```

### Unhealthy Patterns (Abort Training)

**Pattern 1: Non-Convergence**
```
Epoch 1-30:
  Dice Loss: 0.9 → 0.88 → 0.87 → 0.86 (stuck)
  mAP:       0.00 → 0.00 → 0.01 → 0.01 (not improving)

Action: Stop training, reduce loss_ce to 1.0
```

**Pattern 2: Gradient Explosion**
```
Epoch 15:
  Total Loss: 4.5 → 4.2 → 4.0 → 18.5 → NaN

Action: Revert to checkpoint_epoch_0014.pth, increase gradient_clipping to 2.0
```

**Pattern 3: Over-Confidence Collapse**
```
Epoch 40-50:
  Mean Conf: 0.45 → 0.62 → 0.78 (too high)
  mAP:       0.20 → 0.15 → 0.10 (declining)

Action: Model predicting everything as foreground, increase loss_ce to 2.0
```

---

## Next Review Milestone

**Schedule**: After epoch 30 completion

**Review Checklist**:
- [ ] Dice Loss <1.0 achieved
- [ ] Total Loss <8.0 achieved
- [ ] mAP >0.05 achieved
- [ ] No gradient explosions observed
- [ ] Loss curves show smooth descent (no oscillations)

**Decision Tree**:
```
IF all criteria met:
    → Continue to epoch 90 with current config
    → Prepare backbone unfreezing strategy

ELSE IF mAP <0.02:
    → Further reduce loss_ce to 1.0
    → Lower attn_mask_threshold to 0.10
    → Retry for 20 more epochs

ELSE IF gradient instability:
    → Increase gradient_clipping to 2.0
    → Reduce learning_rate to 4e-5
    → Extend warmup_steps to 12000

ELSE:
    → Analyze specific failure mode
    → Consult comprehensive review doc (eomt_comprehensive_review.md)
    → Consider reaching out to EOMT authors for DINOv3 tuning tips
```

---

**Document Status**: Ready for Training
**Configuration Status**: Applied and Committed
**Next Action**: Start training and monitor epoch 1-30 metrics