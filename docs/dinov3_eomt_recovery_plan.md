# Repository Guidelines Header
# Contributor guide for coordinated multi-agent work on EoMT training
# This file exists to align maintainers on repeatable, high-impact delivery
# RELEVANT FILES:README.md,configs/instance_eomt.yml,scripts/train_segmentation.py,src/models/instance/eomt_head.py

# DINOv3 EoMT 恢复与验证计划

## 背景与问题概览
- **模型定位**：DINOv3 提供通用视觉特征，EoMT 负责注入查询、生成掩码。当前任务是零售多品实例分割，前景定义由业务决定。
- **现状症结**：训练日志长期显示 `mAP=0`，对象置信度集中在 0.01~0.02，掩码损失未收敛；尝试一次性解冻 6 层 backbone 导致梯度爆炸、出现 `Non-finite loss`。
- **根因排查**：EoMT 实现存在 LayerNorm 漏用、注意力蒙版错误等问题；同时缺乏阶段性微调策略。
- **最新修复**：
  - `src/models/instance/eomt_head.py` 对齐官方实现（LayerNorm、加性注意力蒙版、mask 生成流程）。
  - `src/training/instance_trainer.py` 支持阈值退到 0 并保持验证尺寸一致。
  - `configs/instance_eomt.yml` 回归线性探测起点，提供 `attn_mask_threshold` 配置。

## 当前配置快照（2025-09-21）
- Backbone：DINOv3 ViT-B/16（冻结，`finetune_last_n_blocks: 0`）。
- Loss 权重：`loss_ce=2.0`，`loss_mask=4.0`，`loss_dice=4.0`。
- 学习率策略：`learning_rate=1e-4`，`warmup_steps=3000`，`lr_scheduler=cosine_with_warmup`。
- 推理阈值：`objectness_threshold=0.02`，`mask_binary_threshold=0.08`（AutoAdjust 可退到 0）。
- 新增参数：`head.attn_mask_threshold=0.25` 控制查询注意力窗口稀疏度。

## 待办与时间线

### 阶段 0：实现 & 数据验证（立即执行）
1. **数据对齐检查**
   - 可视化 Albumentations 后的图像与掩码（`MVTecInstanceDataset`）。
   - 确认 COCO 标注类别顺序与 `num_classes=60` 一致。
2. **评估链路自检**
   - 将某张 val 图的 GT mask 通过 `_to_coco_results` → `evaluate_coco_instance`，确认 mAP 输出正常。
3. **IoU 调试日志**
   - 在 `InstanceTrainer.train_one_epoch` 中打印匹配后的 query/GT IoU 直方图，验证是否存在 >0.3 的对齐样本。
4. **预测可视化**
   - 保存部分预测 mask 叠加图（训练早期即可），人工确认是否贴合 GT。

### 阶段 1：线性探测基线（立即执行）
1. 使用 DINOv3 patch 特征训练 Logistic/Linear 分类器，实现前景/背景分割基线（参考 `dinov3-sample05.py`）。
2. 若线性探测能区分前景，则确认特征可用；若失败，需回查数据或标注定义。

### 阶段 2：EoMT 头训练（当前进行）
1. **继续训练**：
   - 命令：
     ```bash
     python scripts/train_segmentation.py \
       --config configs/instance_eomt.yml \
       --resume checkpoints/eomt/checkpoint_epoch_0010.pth \
       --no-dry-run
     ```
   - 重点监控：`avg_kept`、`mean_conf`、`loss_mask`，确认掩码损失下降。
2. **日志观测点**：
   - AutoAdjust 输出的阈值、loss 权重变化。
   - 关键层梯度范数（需在训练脚本中临时添加）。

### 阶段 3：分阶段解冻 Backbone（待阶段 2 稳定后）
1. 当头部在训练集上出现非零 IoU → 解冻最后 2 层，backbone LR=0.1× base。  
2. 观察两个验证周期，若稳定，将 `finetune_last_n_blocks` 调至 4，再次重复。  
3. 每次解冻前务必记录当前阈值和 loss；若出现 `Non-finite loss` 或 `loss_mask` 快速上升，立即回退并降低 LR。  
4. 需要时延长 warm-up（例如 6000+ steps），并保持智能日志记录。

### 阶段 4：扩展计划（阶段 3 成功后）
- 引入轻量 adapter（MLP/Conv）作为 warm-up，提升 mask 细节。  
- 在推理阶段尝试温度缩放或 Top-K 调整，以改善 NMS 效率。  
- 若业务需要，多类别前景可通过 class-aware filtering 进一步增强。

## 验证标准
- 训练集 IoU：在阶段 1/2 中应能看到匹配 IoU >0.2 的样例。  
- 验证 `avg_kept`：经过若干 epoch 后应稳定在 3~6，且 `mean_conf` 有上升迹象。  
- mAP：先突破 0，随后朝 AP50/75 攀升。  
- 收敛稳定性：无 `Non-finite loss`，loss 曲线无持续爆炸。

## 参考资料
- [Meta DINOv3 Segmentation 示例](https://github.com/facebookresearch/dinov3/blob/main/notebooks/foreground_segmentation.ipynb)  
- [dinov3-sample05.py 逻辑回归前景分割](https://github.com/little51/dinov3-samples/blob/main/dinov3-sample05.py)  
- 官方 EoMT/SegDINO 训练策略（阶段性解冻、加性注意力蒙版、LayerNorm 流程）

---

**维护说明**：本计划需随实现和训练状态变化更新，建议在每次实验结束后补充阶段进度、参数调整和验证结果。
