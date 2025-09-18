# 对《专家指导下的详细实施方案 v1.2》的第三次评审

## 1. Hungarian 代码仍存在形状问题
- `class_cost` 构造时按 batch 逐个 append，但 `out_prob[:num_queries, target_labels]` 会在每轮都复用 `B*Q` 展平后的前 `Q` 行，导致跨 batch 的索引错误。应先按 `[B,Q,61]` 还原，再针对每个 batch 与相应目标做 gather。
- `mask_cost`、`dice_cost` 函数仍以 `pass` 占位，需要明确“沿用现有实现”或提供调用示例，确保读者知道不用重新写。

## 2. Masked Attention 应明确未匹配 query 的行为
- 生成 `[B,Q,40,40]` 的 mask 后，`for q_idx, gt_idx` 只填充匹配到的 query，其余 queries 默认 0。需说明：
  - 未匹配的 query 是否使用全 1 掩码（即不加约束）。
  - 最终应用时如何转化为 attention bias（例如乘以 mask_strength，再映射到 `-inf/0`），否则“用于 self-attention”这步还不清楚。

## 3. Query Injection 位置嵌入仍需补充
- 文档中保留 CLS/register 处理，但 query token 没有显式位置编码。
- 建议在注入前 `queries = queries + self.query_pos_embed`，并说明 query_pos_embed 的构造方式（learnable/toroidal 网格）。

## 4. 对比损失段落中的 `compute_contrastive_loss` 未更新
- 文末仍保留旧的 `torch.bmm` / `logits.view(-1, ...)` 伪代码，但上文已经改为逐匹配循环，存在冲突。需要删除旧片段或统一描述，以免执行时混淆。

## 5. 函数引用仍需接口说明
- `compute_class_agnostic_recall`、`evaluate_model`、`train_one_epoch` 等函数尚未给出最少的参数和返回约定，建议在文末追加“引用函数接口约定”一节。

## 6. 其它建议
- 底部“技术指标预期”仍写 30–40% mAP，与上方目标 45% 不一致，建议统一表达。

整体思路已非常接近可落地实现，建议根据以上细节再做一次修订，避免实现阶段出现理解落差。EOF
