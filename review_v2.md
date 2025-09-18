# 对《专家指导下的详细实施方案 v1.1》的再次评审

## 1. Hungarian 匹配伪代码仍需完善
- 目前 `class_cost = -out_prob[:, :, :60].gather(-1, tgt_ids.unsqueeze(-1)).squeeze(-1)` 假定 `tgt_ids` 可直接广播到 `[B,Q,N]`，但 `gather` 只会取出与 `tgt_ids` 同形状的数据，无法覆盖所有 query–target 组合。
- 建议沿用现有 `EoMTLoss` 实现：先构建 `[B,Q,N]` 维度的类别概率（通过 `flatten(0,1)` 方式）再 reshape；no-object 的权重控制仍应依托 `empty_weight`，而不在匹配阶段额外添加常数。
- 伪代码中的 `mask_cost`、`bbox_cost` 未定义，容易产生困惑，建议写成 `... + self.cost_mask * mask_cost + self.cost_dice * dice_cost` 并说明来源。

## 2. Masked Attention 生成逻辑尚未闭合
- `generate_per_query_attention_mask` 返回 `[B,Q,40,40]` 张量，但 `apply_per_query_mask_strength` 只计算了 `global_strength`，没有将该权重应用到 `attention_masks` 或未匹配的 query。
- 需明确如何处理未匹配的 queries（保持全 1 还是不施加约束）以及最终如何传入 Transformer（例如通过 bias 或 mask 矩阵）。

## 3. Query Injection 仍缺少位置编码处理
- 新实现已保留 CLS/ register token 顺序，但 queries 在拼接时没有对应位置编码，会导致与原始 patch token 不在同一参考系。
- 建议新增 `query_pos_embed`（可学习或从 2D 网格映射）并在拼接前加到 `query_tokens` 上。
- 此外，`self.dinov3_backbone.prepare_tokens_with_masks` 是否适用于所有部署环境需确认；有的 DINOv3 实现没有该 API，建议在文档中说明具体依赖。

## 4. 对比损失示例仍存在关键缺口
- `torch.bmm(query_proj, mask_proj.transpose(1, 2))` 产生 `[B,Q,N]` logits，但后续 `targets` 未定义，也没有按照匹配结果构造正样本索引。
- InfoNCE 需要 `logits.view(-1, num_candidates)` 与对应的正样本 ID；当前伪代码无法直接运行，建议补充：
  - 如何根据 `matched_indices` 构造正样本标签；
  - 当 batch 内正样本不足时的 fallback（例如 memory bank 或者跳过）。

## 5. 监控指标的实现性说明不足
- 虽然已经拆分出 Basic / Enhanced 两类监控，但文档中仍引用 `class_distribution_entropy`、`matching_costs` 等变量，需补充它们的计算方式或在注释中标注“需另行实现”。

## 6. 文档中引用的函数需一并定义
- 例：`compute_class_agnostic_recall`、`compute_retrieval_accuracy`、`evaluate_model` 等，建议给出简要的函数接口说明，防止执行阶段出现理解偏差。

---

## 建议
- 在提交实现前重新通读文档，确保所有伪代码都具备可执行的语义或明确标注“示例化”。
- 补齐位置编码、未匹配 query 处理、对比损失标签构造等关键细节，以免开发过程中需要再次往返确认。
- 一旦上述问题修订完成，即可按当前计划进入 Phase 1。EOF
