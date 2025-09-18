# 对《专家指导下的详细实施方案 v1.3》的第四次评审

整体上 v1.3 已将前三轮问题逐项闭合，结构和接口说明均趋于可落地。当前仅有两处瑕疵需要最后确认：

1. **分类成本构造中 `compute_mask_cost` / `compute_dice_cost` 的索引范围**
   - 虽然文中明确改为调用 `_compute_*_existing`，但示例代码中 `mask_cost[i, :, start_idx:start_idx+num_targets]` 仍基于 `start_idx` 累加。若 `_compute_mask_cost_existing` 返回的是紧凑的 `[B, Q, N_i]`，则 `start_idx` 不再适用。
   - 建议在文档中标注：“当沿用现有实现时，`mask_cost`/`dice_cost` 已按 batch 对齐，不需要 `start_idx`。如需自行重写，则必须自行维护累积索引。”

2. **对比损失 fallback 代码中 `contrastive_loss = contrastive_loss / max(num_queries, 1)` 的语义**
   - 这里的除数应与统计的正样本数量保持一致。当前示例同时使用 `num_positive_pairs` 和 `num_queries` 两个变量，容易混淆。
   - 建议统一写法：`return total_loss / max(num_positive_pairs, 1)`，并移除对 `num_queries` 的引用。

其余部分（Query 注入、Masked Attention、函数接口约定等）已经满足实施要求。完成上述两点修订后，可正式进入 Phase 1。EOF
