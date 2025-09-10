# EoMT Configuration Files

## Available Configurations

### 1. `eomt_optimized.yml` (推荐)
**用途**: 标准的优化EoMT配置，适合大多数场景
**特点**:
- 100个查询tokens，平衡性能和准确性
- 640x640输入尺寸
- 标准的Mask2Former损失权重
- 混合精度训练
- 适中的数据增强

**适用场景**:
- 日常训练和实验
- 中等性能GPU (8GB+ 显存)
- 平衡训练时间和准确性

**使用方法**:
```bash
python scripts/train_segmentation.py --config configs/eomt_optimized.yml --model_type instance_eomt
```

### 2. `eomt_lightweight.yml`
**用途**: 轻量级配置，快速实验和开发
**特点**:
- 80个查询tokens (更快)
- 512x512输入尺寸 (节省内存)
- 小批量大小 (4) + 梯度累积
- 简化的数据增强
- 较少的训练epochs

**适用场景**:
- 快速实验和原型开发
- 中等性能GPU (4-8GB 显存)
- 代码调试和功能验证
- 快速迭代开发

**使用方法**:
```bash
python scripts/train_segmentation.py --config configs/eomt_lightweight.yml --model_type instance_eomt
```

### 3. `eomt_production.yml`
**用途**: 生产级配置，追求最佳性能
**特点**:
- 120个查询tokens (最高准确性)
- 扩展的数据增强 (mixup, cutmix)
- 更长的训练时间 (120 epochs)
- 精细的学习率调度
- 高级监控和日志

**适用场景**:
- 生产环境训练
- 高性能GPU (16GB+ 显存)
- 追求最佳准确性
- 完整的模型训练

**使用方法**:
```bash
python scripts/train_segmentation.py --config configs/eomt_production.yml --model_type instance_eomt
```

## 配置选择指南

| GPU内存 | 推荐配置 | 批量大小 | 训练时间 | 预期性能 |
|---------|----------|----------|----------|----------|
| 4-8GB   | lightweight | 4 | ~2-3小时 | 良好 |
| 8-12GB  | optimized   | 8 | ~4-6小时 | 优秀 |
| 16GB+   | production  | 16 | ~8-12小时 | 最佳 |

## 参数说明

### 关键参数
- `num_queries`: 查询token数量，影响检测能力和计算量
- `input_size`: 输入图像尺寸，影响内存使用和精度
- `unfreeze_backbone_layers`: 解冻的backbone层数，影响训练效果
- `mask_annealing_epochs`: 掩码退火持续时间，影响训练稳定性

### 损失权重 (loss_weights)
- `loss_ce`: 分类损失权重 (标准: 2.0)
- `loss_mask`: 掩码BCE损失权重 (标准: 5.0)
- `loss_dice`: Dice损失权重 (标准: 2.0)

### 数据增强
- 轻量级: 基本的翻转和缩放
- 标准: 中等强度的几何和颜色变换
- 生产级: 高级增强技术 (mixup, cutmix)

## 自定义配置

如需自定义配置，建议基于现有配置文件进行修改：

1. 复制最接近需求的配置文件
2. 根据硬件资源调整 `batch_size` 和 `num_workers`
3. 根据数据集调整 `num_classes`
4. 根据训练时间要求调整 `epochs`
5. 测试并调优超参数

## 注意事项

1. **内存不足**: 减少 `batch_size` 或使用 `accumulation_steps`
2. **训练不收敛**: 降低学习率或增加 `warmup_epochs`
3. **过拟合**: 增加数据增强强度或dropout
4. **欠拟合**: 增加模型复杂度或训练时间

## 版本更新

- v1.0: 基于优化的EoMT架构的简化配置
- 移除了legacy兼容配置和过时参数
- 统一了配置格式和命名规范