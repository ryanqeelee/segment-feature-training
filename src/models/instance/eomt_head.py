# src/models/instance/eomt_head.py
# 真正的 EoMT 头部实现：对接 DINOv3 encoder，完成查询注入与掩码注意力
# 目标：遵循 CVPR 2025 论文流程，同时控制参数量并兼容现有训练框架
# RELEVANT FILES:src/models/dinov3_frozen_backbone.py,src/models/instance/model.py,src/training/instance_trainer.py

"""Encoder-only Mask Transformer head for instance segmentation."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

if TYPE_CHECKING:
    from ..dinov3_frozen_backbone import DINOv3FrozenBackbone


_EPSILON = 1e-6


class ScaleBlock(nn.Module):
    """Lightweight up-sampling block (bilinear resize + depthwise conv)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            groups=channels,
            bias=False,
        )
        num_groups = min(32, channels)
        while channels % num_groups != 0 and num_groups > 1:
            num_groups //= 2
        self.norm = nn.GroupNorm(num_groups, channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        x = self.depthwise(x)
        x = self.norm(x)
        return self.act(x)


class MaskedAttentionController:
    """Keeps track of mask dropout strength for curriculum scheduling."""

    def __init__(self, num_queries: int) -> None:
        self.num_queries = num_queries
        self.strength = 1.0

    def set_mask_strength(self, strength: float) -> None:
        self.strength = float(max(0.0, min(1.0, strength)))


class EoMTHungarianMatcher(nn.Module):
    """Hungarian matcher using class, BCE, and dice costs (vectorized)."""

    def __init__(self, cost_class: float = 1.0, cost_mask: float = 5.0, cost_dice: float = 5.0) -> None:
        super().__init__()
        self.cost_class = cost_class
        self.cost_mask = cost_mask
        self.cost_dice = cost_dice

    def forward(
        self,
        outputs: Dict[str, List[torch.Tensor]],
        targets: List[Dict[str, torch.Tensor]],
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        class_logits = outputs["class_logits"][-1]  # [B, Q, C]
        mask_logits = outputs["mask_logits"][-1]    # [B, Q, H, W]
        B, Q, _, _ = mask_logits.shape

        indices: List[Tuple[torch.Tensor, torch.Tensor]] = []
        class_prob = class_logits.softmax(-1)
        pred_probs_all = mask_logits.sigmoid()

        for b in range(B):
            tgt = targets[b]
            tgt_labels = tgt["labels"].to(class_logits.device)
            tgt_masks = tgt["masks"].to(mask_logits.device).float()
            num_tgt = tgt_labels.numel()

            if num_tgt == 0:
                empty = torch.empty(0, dtype=torch.long, device=class_logits.device)
                indices.append((empty, empty))
                continue

            src_prob = class_prob[b][:, tgt_labels]  # [Q, K]
            cost_class = -src_prob

            pred_probs = pred_probs_all[b]
            pred_logits = mask_logits[b]
            if tgt_masks.shape[-2:] != pred_probs.shape[-2:]:
                tgt_masks = F.interpolate(
                    tgt_masks.unsqueeze(0),
                    size=pred_probs.shape[-2:],
                    mode="nearest",
                ).squeeze(0)

            pred_logits_flat = pred_logits.flatten(1)  # [Q, HW]
            pred_probs_flat = pred_probs.flatten(1)
            tgt_flat = tgt_masks.flatten(1)         # [K, HW]

            # BCE cost (vectorized)
            pred_bce = pred_logits_flat.unsqueeze(1).expand(-1, num_tgt, -1)
            tgt_bce = tgt_flat.unsqueeze(0).expand_as(pred_bce)
            bce = F.binary_cross_entropy_with_logits(pred_bce, tgt_bce, reduction="none").mean(-1)

            # Dice cost (vectorized)
            intersection = torch.einsum("qh,kh->qk", pred_probs_flat, tgt_flat)
            union = pred_probs_flat.sum(-1, keepdim=True) + tgt_flat.sum(-1)
            cost_dice = 1.0 - (2.0 * intersection + _EPSILON) / (union + _EPSILON)

            total_cost = (
                self.cost_class * cost_class
                + self.cost_mask * bce
                + self.cost_dice * cost_dice
            )

            q_idx, t_idx = linear_sum_assignment(total_cost.detach().cpu())
            indices.append(
                (
                    torch.as_tensor(q_idx, dtype=torch.long, device=class_logits.device),
                    torch.as_tensor(t_idx, dtype=torch.long, device=class_logits.device),
                )
            )

        return indices


class EoMTLoss(nn.Module):
    """Aggregation of classification + mask losses over multi-layer outputs."""

    def __init__(
        self,
        num_classes: int,
        matcher: EoMTHungarianMatcher,
        weight_dict: Optional[Dict[str, float]] = None,
        layer_weights: Optional[List[float]] = None,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict or {
            "loss_ce": 2.0,
            "loss_mask": 5.0,
            "loss_dice": 5.0,
        }
        self.layer_weights = layer_weights

    def _get_targets(
        self,
        outputs: Dict[str, List[torch.Tensor]],
        targets: List[Dict[str, torch.Tensor]],
    ) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        indices = self.matcher(outputs, targets)
        class_logits = outputs["class_logits"][-1]
        B, Q, _ = class_logits.shape
        target_classes = torch.full(
            (B, Q),
            fill_value=self.num_classes,
            dtype=torch.long,
            device=class_logits.device,
        )
        for b, (src, tgt_idx) in enumerate(indices):
            if len(src) == 0:
                continue
            target_classes[b, src] = targets[b]["labels"][tgt_idx].to(class_logits.device)
        return indices, target_classes

    def _loss_ce(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # logits: [B, Q, C+1]; target: [B, Q]
        return F.cross_entropy(logits.transpose(1, 2), target, reduction="mean")

    def _loss_mask_term(
        self,
        mask_logits: torch.Tensor,
        targets: List[Dict[str, torch.Tensor]],
        indices: List[Tuple[torch.Tensor, torch.Tensor]],
        use_dice: bool,
    ) -> torch.Tensor:
        B, _, H, W = mask_logits.shape
        losses: List[torch.Tensor] = []
        for b, (src, tgt_idx) in enumerate(indices):
            if len(src) == 0:
                continue
            src_masks = mask_logits[b, src]
            tgt_masks = targets[b]["masks"][tgt_idx].to(mask_logits.device).float()
            if tgt_masks.shape[-2:] != (H, W):
                tgt_masks = F.interpolate(
                    tgt_masks.unsqueeze(0),
                    size=(H, W),
                    mode="nearest",
                ).squeeze(0)
            if use_dice:
                src_probs = src_masks.sigmoid().flatten(1)
                tgt_flat = tgt_masks.flatten(1)
                intersection = (src_probs * tgt_flat).sum(-1)
                union = src_probs.sum(-1) + tgt_flat.sum(-1)
                dice = 1.0 - (2.0 * intersection + _EPSILON) / (union + _EPSILON)
                # ✅ FIX: Clamp dice to [0, 1] range (prevents numerical issues)
                dice = torch.clamp(dice, 0.0, 1.0)
                losses.append(dice.mean())
            else:
                losses.append(
                    F.binary_cross_entropy_with_logits(src_masks, tgt_masks, reduction="mean")
                )

        if not losses:
            return mask_logits.sum() * 0.0
        return torch.stack(losses).mean()

    def forward(
        self,
        outputs: Dict[str, List[torch.Tensor]],
        targets: List[Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        layer_count = len(outputs["class_logits"])
        indices, target_classes = self._get_targets(outputs, targets)

        layer_weights = self.layer_weights or [1.0] * layer_count
        if len(layer_weights) != layer_count:
            layer_weights = [1.0] * layer_count

        loss_ce = 0.0
        loss_mask = 0.0
        loss_dice = 0.0

        for weight, cls_logits, mask_logits in zip(
            layer_weights,
            outputs["class_logits"],
            outputs["mask_logits"],
        ):
            loss_ce += weight * self._loss_ce(cls_logits, target_classes)
            loss_mask += weight * self._loss_mask_term(mask_logits, targets, indices, use_dice=False)
            loss_dice += weight * self._loss_mask_term(mask_logits, targets, indices, use_dice=True)

        result = {
            "loss_ce": loss_ce,
            "loss_mask": loss_mask,
            "loss_dice": loss_dice,
        }
        total = 0.0
        for key, value in result.items():
            if key in self.weight_dict:
                total = total + self.weight_dict[key] * value
        result["total_loss"] = total
        return result


class EoMTHead(nn.Module):
    """True EoMT head that injects queries into the frozen DINOv3 encoder."""

    def __init__(
        self,
        backbone: "DINOv3FrozenBackbone",
        num_classes: int,
        num_queries: int = 100,
        d_model: int = 192,
        mask_feature_dim: int = 80,
        num_injection_layers: int = 2,
        patch_size: int = 16,
        use_masked_attention: bool = True,
        injection_start_block: int = 8,
        feature_norm: bool = False,
        attn_mask_threshold: float = 0.25,
    ) -> None:
        super().__init__()

        self.backbone = backbone
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.d_model = d_model
        self.mask_feature_dim = mask_feature_dim
        self.num_injection_layers = num_injection_layers
        self.patch_size = patch_size
        self.injection_start_block = injection_start_block
        self.use_masked_attention = use_masked_attention
        self.feature_norm = feature_norm
        self.attn_mask_threshold = float(attn_mask_threshold)
        self.attn_mask_value = -1e4

        self.embed_dim = backbone.embed_dim
        self.num_prefix_tokens = backbone.num_prefix_tokens

        # Query embeddings live in backbone space (768)
        self.query_embed = nn.Embedding(num_queries, self.embed_dim)
        self.query_pos = nn.Parameter(torch.randn(num_queries, self.embed_dim) * 0.02)

        # ✅ FIX: Add LayerNorm for query and patch tokens (critical for convergence)
        # Based on official EOMT implementation: queries and patches need separate normalization
        self.query_norm = nn.LayerNorm(self.embed_dim, eps=1e-6)
        self.patch_norm = nn.LayerNorm(self.embed_dim, eps=1e-6)

        # Prediction heads
        self.query_proj = nn.Linear(self.embed_dim, d_model)
        self.class_head = nn.Linear(d_model, num_classes + 1)
        self.mask_embed = nn.Linear(d_model, mask_feature_dim)

        # ✅ FIX: Add activation and normalization to patch_proj (improves mask quality)
        self.patch_proj = nn.Sequential(
            nn.Conv2d(self.embed_dim, mask_feature_dim, kernel_size=1, bias=False),
            nn.GroupNorm(min(32, mask_feature_dim), mask_feature_dim),
            nn.GELU()
        )

        upsample_steps = max(1, int(math.log2(patch_size)) - 2)
        self.mask_upsample = nn.Sequential(*[ScaleBlock(mask_feature_dim) for _ in range(upsample_steps)])

        self.mask_controller = (
            MaskedAttentionController(num_queries)
            if use_masked_attention
            else None
        )

        self._reset_parameters()

    @staticmethod
    def _l2_normalize(tensor: torch.Tensor) -> torch.Tensor:
        return F.normalize(tensor, p=2, dim=-1, eps=1e-6)

    def _reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.query_embed.weight, std=0.02)
        nn.init.trunc_normal_(self.query_pos, std=0.02)
        nn.init.xavier_uniform_(self.query_proj.weight)
        nn.init.constant_(self.query_proj.bias, 0.0)
        nn.init.xavier_uniform_(self.class_head.weight)
        nn.init.constant_(self.class_head.bias, 0.0)
        nn.init.xavier_uniform_(self.mask_embed.weight)
        if self.mask_embed.bias is not None:
            nn.init.constant_(self.mask_embed.bias, 0.0)
        # ✅ FIX: Initialize patch_proj (now Sequential)
        for layer in self.patch_proj:
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")

    # ------------------------------------------------------------------
    # Helper utilities
    # ------------------------------------------------------------------

    def _norm_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        norm = getattr(self.backbone.model, "norm", None)
        if norm is None:
            norm = getattr(self.backbone.model, "layernorm", None)
        if norm is None:
            return tokens
        return norm(tokens)

    def _rope_embedding(self, images: torch.Tensor):
        return self.backbone.get_rope_embeddings(images)

    def _predict_heads(
        self,
        norm_tokens: torch.Tensor,
        grid_hw: Tuple[int, int],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # ✅ FIX: Apply LayerNorm to query tokens (critical!)
        # Official EOMT: queries need separate normalization before projection
        queries_768 = norm_tokens[:, : self.num_queries, :]
        queries_768 = self.query_norm(queries_768)  # ✅ Added
        query_features = self.query_proj(queries_768)
        class_logits = self.class_head(query_features)

        # ✅ FIX: Apply LayerNorm to patch tokens (critical!)
        # Official EOMT: patches need separate normalization before mask generation
        mask_embedding = self.mask_embed(query_features)
        patch_tokens = norm_tokens[:, self.num_queries + self.num_prefix_tokens :, :]
        patch_tokens = self.patch_norm(patch_tokens)  # ✅ Added
        B = patch_tokens.shape[0]
        patch_map = patch_tokens.transpose(1, 2).reshape(B, self.embed_dim, *grid_hw)
        mask_features = self.mask_upsample(self.patch_proj(patch_map))

        # ✅ FIX: Increase scale factor for better gradient flow
        scale = math.sqrt(self.mask_feature_dim) * 2.0  # ✅ Modified
        mask_logits = torch.einsum("bqc,bchw->bqhw", mask_embedding, mask_features) / scale
        retrieval_query_features = (
            self._l2_normalize(query_features)
            if self.feature_norm
            else query_features
        )
        retrieval_queries_768 = (
            self._l2_normalize(queries_768)
            if self.feature_norm
            else queries_768
        )
        return mask_logits, class_logits, retrieval_query_features, retrieval_queries_768

    def _build_attention_mask(
        self,
        mask_logits: torch.Tensor,
        total_tokens: int,
        mask_strength: float,
        grid_hw: Tuple[int, int],
    ) -> torch.Tensor:
        B, Q, H, W = mask_logits.shape
        device = mask_logits.device
        dtype = mask_logits.dtype
        attn_bias = torch.zeros(
            B,
            total_tokens,
            total_tokens,
            dtype=dtype,
            device=device,
        )
        patch_slice = slice(self.num_queries + self.num_prefix_tokens, total_tokens)

        with torch.no_grad():
            mask_probs = mask_logits.sigmoid()
            if (H, W) != grid_hw:
                mask_probs = F.interpolate(mask_probs, size=grid_hw, mode="bilinear", align_corners=False)
            mask_probs = mask_probs.flatten(2)  # [B, Q, HW]

            allowed = mask_probs > self.attn_mask_threshold

            if mask_strength < 1.0:
                keep = (torch.rand(B, Q, device=device) <= mask_strength).unsqueeze(-1)
                allowed = allowed & keep

            empty_rows = allowed.sum(-1, keepdim=True) == 0
            if empty_rows.any():
                allowed = allowed | empty_rows

            bias = torch.zeros_like(mask_probs, dtype=dtype, device=device)
            bias = bias.masked_fill(~allowed, self.attn_mask_value)
            attn_bias[:, : self.num_queries, patch_slice] = bias

        return attn_bias

    def _run_block(
        self,
        block: nn.Module,
        tokens: torch.Tensor,
        rope,
        attn_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        # torch.hub 分支 (facebookresearch/dinov3 原始实现)
        if hasattr(block, "attn"):
            norm_tokens = block.norm1(tokens)
            qkv = block.attn.qkv(norm_tokens)
            B, N, _ = qkv.shape
            num_heads = block.attn.num_heads
            qkv = qkv.reshape(B, N, 3, num_heads, -1).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            if rope is not None:
                q, k = block.attn.apply_rope(q, k, rope)
            dropout_p = block.attn.attn_drop.p if self.training else 0.0
            mask = None
            if attn_mask is not None:
                mask = attn_mask[:, None, :, :].expand(-1, num_heads, -1, -1)
            attn_out = torch.nn.functional.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask,
                dropout_p=dropout_p,
            )
            attn_out = attn_out.transpose(1, 2).reshape(B, N, -1)
            attn_out = block.attn.proj(attn_out)
            attn_out = block.attn.proj_drop(attn_out)
            tokens = tokens + block.ls1(attn_out)
            tokens = tokens + block.ls2(block.mlp(block.norm2(tokens)))
            return tokens

        # HuggingFace transformers 分支 (transformers.DINOv3ViTLayer)
        norm_tokens = block.norm1(tokens)
        attention_module = getattr(block, "attention")
        mask = None
        if attn_mask is not None:
            mask = attn_mask.unsqueeze(1) if attn_mask.dim() == 3 else attn_mask
            mask = mask.to(dtype=norm_tokens.dtype)
        attn_out, _ = attention_module(
            norm_tokens,
            attention_mask=mask,
            position_embeddings=rope,
        )
        attn_out = block.layer_scale1(attn_out)
        attn_out = block.drop_path(attn_out)
        tokens = tokens + attn_out

        mlp_out = block.mlp(block.norm2(tokens))
        mlp_out = block.layer_scale2(mlp_out)
        mlp_out = block.drop_path(mlp_out)
        tokens = tokens + mlp_out
        return tokens

    # ------------------------------------------------------------------
    # Forward path
    # ------------------------------------------------------------------

    def set_mask_annealing(
        self,
        epoch: int,
        total_epochs: int,
        annealing_type: str = "linear",
        start_epoch: int = 0,
        end_epoch: Optional[int] = None,
    ) -> None:
        if not self.mask_controller or total_epochs <= 0:
            return

        end_epoch = total_epochs if end_epoch is None else end_epoch
        if end_epoch <= start_epoch:
            progress = 1.0
        else:
            if epoch < start_epoch:
                self.mask_controller.set_mask_strength(1.0)
                return
            clamped_epoch = min(epoch, end_epoch)
            progress = (clamped_epoch - start_epoch) / max(end_epoch - start_epoch, 1)

        progress = max(0.0, min(1.0, progress))

        if annealing_type == "cosine":
            strength = 0.5 * (1.0 + math.cos(math.pi * progress))
        else:
            strength = 1.0 - progress
        self.mask_controller.set_mask_strength(float(strength))

    def forward(self, images: torch.Tensor) -> Dict[str, List[torch.Tensor]]:
        mask_strength = self.mask_controller.strength if self.mask_controller else 1.0

        tokens, grid_hw = self.backbone.prepare_tokens_with_grid(images)
        rope = self._rope_embedding(images)

        query_embed = (self.query_embed.weight + self.query_pos).unsqueeze(0)
        query_embed = query_embed.expand(tokens.shape[0], -1, -1)

        class_logits_list: List[torch.Tensor] = []
        mask_logits_list: List[torch.Tensor] = []
        query_features_list: List[torch.Tensor] = []
        query_tokens_list: List[torch.Tensor] = []

        blocks = self.backbone.get_transformer_blocks()
        start = min(self.injection_start_block, len(blocks))
        end = min(start + self.num_injection_layers, len(blocks))

        tokens = tokens
        for idx, block in enumerate(blocks):
            if idx == start:
                tokens = torch.cat([query_embed, tokens], dim=1)

            use_output = start <= idx < end
            attn_mask = None
            if use_output:
                norm_tokens = self._norm_tokens(tokens)
                mask_logits, class_logits, query_feats, query_tokens = self._predict_heads(norm_tokens, grid_hw)
                mask_logits_list.append(mask_logits)
                class_logits_list.append(class_logits)
                query_features_list.append(query_feats)
                query_tokens_list.append(query_tokens)
                if self.use_masked_attention:
                    attn_mask = self._build_attention_mask(mask_logits, tokens.shape[1], mask_strength, grid_hw)

            tokens = self._run_block(block, tokens, rope, attn_mask)

        # Final predictions after last block
        norm_tokens = self._norm_tokens(tokens)
        mask_logits, class_logits, query_feats, query_tokens = self._predict_heads(norm_tokens, grid_hw)
        mask_logits_list.append(mask_logits)
        class_logits_list.append(class_logits)
        query_features_list.append(query_feats)
        query_tokens_list.append(query_tokens)

        return {
            "class_logits": class_logits_list,
            "mask_logits": mask_logits_list,
            "query_features": query_features_list,
            "query_backbone_tokens": query_tokens_list,
        }

    def get_retrieval_features(
        self,
        outputs: Dict[str, List[torch.Tensor]],
        fuse: str = "concat",
    ) -> torch.Tensor:
        """Construct retrieval-friendly embeddings from head outputs."""

        query_feats = outputs["query_features"][-1]
        backbone_tokens = outputs["query_backbone_tokens"][-1]

        if self.feature_norm:
            query_feats = self._l2_normalize(query_feats)
            backbone_tokens = self._l2_normalize(backbone_tokens)

        if fuse == "concat":
            fused = torch.cat([query_feats, backbone_tokens], dim=-1)
        elif fuse == "query":
            fused = query_feats
        elif fuse == "backbone":
            fused = backbone_tokens
        else:
            raise ValueError(f"Unknown fuse mode: {fuse}")

        return self._l2_normalize(fused)

    def get_loss_function(self, layer_weights: Optional[List[float]] = None) -> EoMTLoss:
        matcher = EoMTHungarianMatcher()
        return EoMTLoss(
            num_classes=self.num_classes,
            matcher=matcher,
            layer_weights=layer_weights,
        )
