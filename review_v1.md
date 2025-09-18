# 对《专家指导下的详细实施方案 v1.0》的评审反馈

## 1. Hungarian 匹配伪代码存在概念错误
- 文档中的示例代码 `torch.cdist(out_prob[:, :60], tgt_ids, p=1)` 将概率张量与标签 ID 做距离计算，不符合 Hungarian cost 定义。
- 正确做法：对 logits/概率取负 log、或按类别对 one-hot 目标计算交叉熵成本；no-object 成本应通过 `empty_weight` 实现，而不是单一常数。
- 建议直接沿用 `EoMTLoss` 里的原始实现，增加类别成本时只对匹配对应用 `-out_prob[..., tgt_ids]`，未匹配部分依赖权重衰减。

## 2. Query Injection 实现忽略 DINOv3 的前缀 token
- 代码示例中 `combined_tokens = torch.cat([patch_tokens, query_tokens], dim=1)` 假定输入只有 patch tokens，现实中 DINOv3 带有 1 个 CLS + 4 个 register token。
- 若直接拼接，会破坏这些前缀的语义和位置编码，导致预训练权重无法正确运作。
- 建议：显式保留/插入前缀 tokens，并在注入时将 queries 插在 prefix 之后、patch 之前，或参照论文在 blocks 内部使用 queries 替换一部分 patch tokens。

## 3. 多层注入流程需要重新梳理
- 伪代码中 `inject_from_block_8` 重复使用 `backbone.blocks[i](x)`，但块输入仍包含 CLS/寄存器，需要同时更新 queries 与原 tokens。
- 建议编写专用 wrapper，对 DINOv3 模型一次性改写 `forward` 流程，确保 prefix、patch、query 三类 token 在每层都正确传递。

## 4. Masked Attention mask 生成逻辑不够细化
- 当前实现将所有实例的 mask 做 union，最终得到 `[B,40,40]` 的单个掩码，无法为每个 query 提供独立约束。
- 应该针对匹配到的查询生成 `[B,Q,40,40]` 的掩码（或至少一对一地为每个 GT 分配），并在训练时按照匹配结果对子 query 生效。
- 退火策略建议绑定在查询级别，而不是全局掩码。

## 5. 对比损失实现示例欠缺必要细节
- `torch.bmm(query_proj, mask_proj.transpose(1, 2))` 需要保证 Q 与 N 数量一致，否则正负样本维度对不上。
- InfoNCE 的目标标签 `targets` 未给出构造方式，`negative_mask` 的用法也未整合进损失。
- 建议参照 SupCon / CLIP 实现，先构造 `(B×Q)` 对 `(B×N)` 的 logit，再基于 Hungarian 匹配结果建立正样本索引。

## 6. 监控指标示例需保证可实现性
- 例如 `model.get_attention_weights(layer_idx)`、`compute_attention_focus` 在现有代码中不存在，需要同时定义或说明如何获取。
- 建议把监控指标拆成“短期必做”和“后续增强”两档，先保证基础日志易于落地。

## 7. 时间计划偏乐观
- Query Injection + Masked Attention + Contrastive Loss + 参数压缩同时上线，仅 3 周完成 M3（并在 Jetson 上过 200ms）风险较高。
- 建议把参数压缩与 Jetson 优化放到 M3 之后的额外阶段，先验证架构正确性与精度上线，再做性能调优。

## 8. 阶段目标的指标阈值建议明确来源
- M2 阶段“Mask strength 在 0.5~1.0”这一断言没有依据，建议改为“mask strength 曲线与设定的退火策略一致”。
- M3 阶段的验证指标可再补充 Class-agnostic recall、检索 Top-K，以覆盖商业需求。文档后部虽有提及，但建议在验收脚本里明确统一。

---

## 总体建议
- 整体思路与我们给出的指导一致，文档结构清晰，便于执行。
- 需要修订的重点是：Hungarian 伪代码、Query Injection 与 Masked Attention 的细节描述，防止实现阶段出现理解偏差。
- 调整时间规划，把性能压缩放在准确率达标之后，循序渐进降低风险。

完成上述修订后，可进入 Phase 1 实施。EOF
