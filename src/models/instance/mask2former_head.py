from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


class Mask2FormerTransformerDecoderLayer(nn.Module):
    def __init__(self, d_model: int = 256, nhead: int = 8, dim_feedforward: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model)
        )

        self.self_attn_norm = nn.LayerNorm(d_model)
        self.cross_attn_norm = nn.LayerNorm(d_model)
        self.ffn_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        tgt: torch.Tensor,
        query_pos: torch.Tensor,
        memory_with_pos: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor = None,
        attn_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        q = self.self_attn_norm(tgt)
        tgt2, _ = self.self_attn(q + query_pos, q + query_pos, q)
        tgt = tgt + tgt2

        q = self.cross_attn_norm(tgt)
        tgt2, _ = self.cross_attn(
            q + query_pos,
            memory_with_pos,
            memory,
            key_padding_mask=memory_key_padding_mask,
            attn_mask=attn_mask,
        )
        tgt = tgt + tgt2

        tgt = tgt + self.ffn(self.ffn_norm(tgt))
        return tgt


class MultiScaleMaskedTransformerDecoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        query_embed: nn.Embedding,
        mask_embed: nn.Module,
        num_feature_levels: int,
        mask_threshold: float = 0.5,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            Mask2FormerTransformerDecoderLayer(d_model, nhead, dim_feedforward)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.num_layers = num_layers
        self.query_embed = query_embed
        self.mask_embed = mask_embed
        self.num_feature_levels = num_feature_levels
        self.level_embed = nn.Parameter(torch.randn(num_feature_levels, d_model))
        self.nhead = nhead
        self.mask_threshold = mask_threshold

    def forward(
        self,
        mask_features: torch.Tensor,
        multi_scale_features: List[torch.Tensor],
        multi_scale_positional_embeddings: List[torch.Tensor],
        multi_scale_attention_masks: List[torch.Tensor],
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        bs = mask_features.shape[0]
        device = mask_features.device

        query_pos = self.query_embed.weight.unsqueeze(0).repeat(bs, 1, 1)
        tgt = torch.zeros_like(query_pos, device=device)

        srcs = []
        srcs_with_pos = []
        key_padding_masks = []
        for level, (src, pos, mask) in enumerate(zip(multi_scale_features, multi_scale_positional_embeddings, multi_scale_attention_masks)):
            B, C, H, W = src.shape
            src_flat = src.flatten(2).permute(0, 2, 1)
            pos_flat = pos.flatten(2).permute(0, 2, 1)
            srcs.append(src_flat)
            srcs_with_pos.append(src_flat + pos_flat + self.level_embed[level].view(1, 1, -1))
            key_padding_masks.append(mask.flatten(1))

        memory = torch.cat(srcs, dim=1)
        memory_with_pos = torch.cat(srcs_with_pos, dim=1)
        memory_key_padding_mask = torch.cat(key_padding_masks, dim=1) if key_padding_masks else None

        outputs: List[torch.Tensor] = []
        mask_outputs: List[torch.Tensor] = []
        attn_mask = None

        for layer_idx, layer in enumerate(self.layers):
            tgt = layer(
                tgt,
                query_pos,
                memory_with_pos,
                memory,
                memory_key_padding_mask,
                attn_mask,
            )
            tgt_norm = self.norm(tgt)
            mask_prediction = torch.einsum('bqc,bchw->bqhw', self.mask_embed(tgt_norm), mask_features)
            outputs.append(tgt_norm)
            mask_outputs.append(mask_prediction)

            if layer_idx < self.num_layers - 1:
                attn_mask = self._build_attention_mask(mask_prediction, multi_scale_attention_masks)

        return outputs, mask_outputs

    def _build_attention_mask(
        self,
        mask_prediction: torch.Tensor,
        multi_scale_attention_masks: List[torch.Tensor],
    ) -> torch.Tensor:
        bs, num_queries, _, _ = mask_prediction.shape
        device = mask_prediction.device

        attn_mask_levels = []
        mask_sigmoid = mask_prediction.sigmoid()
        for level_mask in multi_scale_attention_masks:
            size = level_mask.shape[-2:]
            resized = F.interpolate(mask_sigmoid, size=size, mode='bilinear', align_corners=False)
            attn_mask_levels.append(resized.flatten(2) < self.mask_threshold)

        attn_mask = torch.cat(attn_mask_levels, dim=-1).detach()
        if attn_mask.dim() != 3:
            raise ValueError(f"Attention mask expected [B,Q,S], got {attn_mask.shape}")

        # Avoid fully masked queries (can happen early in training)
        all_masked = attn_mask.all(dim=-1)
        if all_masked.any():
            attn_mask[all_masked] = False

        attn_mask = attn_mask.unsqueeze(1).expand(bs, self.nhead, num_queries, -1)
        attn_mask = attn_mask.reshape(bs * self.nhead, num_queries, -1)
        return attn_mask.to(device)


class Mask2FormerHead(nn.Module):
    def __init__(
        self,
        num_classes: int,
        num_queries: int = 100,
        hidden_dim: int = 256,
        num_transformer_layers: int = 6,
        include_background: bool = True,
        num_heads: int = 8,
        dim_feedforward: int = 2048,
        mask_threshold: float = 0.5,
        num_feature_levels: int = 3,
    ):
        super().__init__()
        self.num_classes = num_classes
        if not include_background:
            raise ValueError("Mask2Former requires include_background=True to model the no-object class")
        self.include_background = include_background
        self.num_queries = num_queries

        out_classes = num_classes + 1 if include_background else num_classes
        self.class_embed = nn.Linear(hidden_dim, out_classes)
        self.mask_embed = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        self.hidden_dim = hidden_dim
        self.num_transformer_layers = num_transformer_layers
        self.num_heads = num_heads
        self.dim_feedforward = dim_feedforward
        self.mask_threshold = mask_threshold
        self.num_feature_levels = num_feature_levels

        self.transformer_decoder = MultiScaleMaskedTransformerDecoder(
            d_model=self.hidden_dim,
            nhead=self.num_heads,
            num_layers=self.num_transformer_layers,
            dim_feedforward=self.dim_feedforward,
            query_embed=self.query_embed,
            mask_embed=self.mask_embed,
            num_feature_levels=self.num_feature_levels,
            mask_threshold=self.mask_threshold,
        )

    def forward(self, pixel_decoder_outputs: Dict[str, List[torch.Tensor]]) -> Dict[str, torch.Tensor]:
        mask_features = pixel_decoder_outputs['mask_features']
        multi_scale_features = pixel_decoder_outputs['multi_scale_features']
        multi_scale_positional_embeddings = pixel_decoder_outputs['multi_scale_positional_embeddings']
        multi_scale_attention_masks = pixel_decoder_outputs['multi_scale_attention_masks']

        hs, mask_preds = self.transformer_decoder(
            mask_features,
            multi_scale_features,
            multi_scale_positional_embeddings,
            multi_scale_attention_masks,
        )

        class_outputs = [self.class_embed(h) for h in hs]
        outputs = {
            'class_logits': class_outputs[-1],
            'mask_logits': mask_preds[-1],
        }

        if len(class_outputs) > 1:
            aux_outputs = []
            for cls, m in zip(class_outputs[:-1], mask_preds[:-1]):
                aux_outputs.append({'class_logits': cls, 'mask_logits': m})
            outputs['aux_outputs'] = aux_outputs

        return outputs


def batch_sigmoid_ce_loss(inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    inputs = inputs.flatten(1)
    targets = targets.flatten(1)
    loss = F.binary_cross_entropy_with_logits(
        inputs.unsqueeze(1).repeat(1, targets.size(0), 1),
        targets.unsqueeze(0).repeat(inputs.size(0), 1, 1),
        reduction='none',
    )
    return loss.mean(dim=-1)


def batch_dice_loss(inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    inputs = inputs.sigmoid().flatten(1)
    targets = targets.flatten(1)
    numerator = 2 * (inputs.unsqueeze(1) * targets.unsqueeze(0)).sum(-1)
    denominator = inputs.unsqueeze(1).sum(-1) + targets.unsqueeze(0).sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss


class HungarianMatcher(nn.Module):
    def __init__(self, cost_class: float = 1.0, cost_mask: float = 1.0, cost_dice: float = 1.0):
        super().__init__()
        self.cost_class = cost_class
        self.cost_mask = cost_mask
        self.cost_dice = cost_dice

    @torch.no_grad()
    def forward(self, outputs: Dict[str, torch.Tensor], targets: List[Dict[str, torch.Tensor]]):
        bs, num_queries = outputs['class_logits'].shape[:2]
        out_prob = outputs['class_logits'].softmax(-1)
        out_mask = outputs['mask_logits']

        indices = []
        for b in range(bs):
            tgt_ids = targets[b]['labels']
            tgt_masks = targets[b]['masks'].to(out_mask.device)

            if tgt_ids.numel() == 0:
                empty = torch.empty(0, dtype=torch.long, device=out_prob.device)
                indices.append((empty, empty))
                continue

            # Resize target masks to prediction resolution
            tgt_masks_resized = F.interpolate(
                tgt_masks.unsqueeze(1).float(),
                size=out_mask.shape[-2:],
                mode='bilinear',
                align_corners=False,
            ).squeeze(1)

            cost_class = -out_prob[b][:, tgt_ids]
            cost_mask = batch_sigmoid_ce_loss(out_mask[b], tgt_masks_resized)
            cost_dice = batch_dice_loss(out_mask[b], tgt_masks_resized)

            cost_matrix = (
                self.cost_class * cost_class
                + self.cost_mask * cost_mask
                + self.cost_dice * cost_dice
            )
            cost_matrix = torch.nan_to_num(
                cost_matrix,
                nan=1e6,
                posinf=1e6,
                neginf=-1e6,
            ).detach().cpu().numpy()

            src_idx, tgt_idx = linear_sum_assignment(cost_matrix)
            indices.append(
                (
                    torch.as_tensor(src_idx, dtype=torch.long, device=out_prob.device),
                    torch.as_tensor(tgt_idx, dtype=torch.long, device=out_prob.device),
                )
            )

        return indices


class Mask2FormerSetCriterion(nn.Module):
    def __init__(
        self,
        num_classes: int,
        matcher: HungarianMatcher,
        weight_dict: Dict[str, float],
        eos_coef: float = 0.1,
        include_background: bool = True,
        aux_loss: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.include_background = include_background
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.aux_loss = aux_loss
        self.expects_full_outputs = True

        total_classes = num_classes + 1 if include_background else num_classes
        empty_weight = torch.ones(total_classes)
        if include_background:
            empty_weight[-1] = eos_coef
        self.register_buffer('empty_weight', empty_weight, persistent=False)

    def _get_src_permutation_idx(
        self,
        indices: List[Tuple[torch.Tensor, torch.Tensor]],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_idx = []
        src_idx = []
        for batch_id, (src, _) in enumerate(indices):
            if src.numel() == 0:
                continue
            batch_idx.append(torch.full_like(src, batch_id, dtype=torch.long, device=device))
            src_idx.append(src.to(device))
        if len(batch_idx) == 0:
            return (
                torch.empty(0, dtype=torch.long, device=device),
                torch.empty(0, dtype=torch.long, device=device),
            )
        return torch.cat(batch_idx), torch.cat(src_idx)

    def _get_tgt_permutation_idx(
        self,
        indices: List[Tuple[torch.Tensor, torch.Tensor]],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_idx = []
        tgt_idx = []
        for batch_id, (_, tgt) in enumerate(indices):
            if tgt.numel() == 0:
                continue
            batch_idx.append(torch.full_like(tgt, batch_id, dtype=torch.long, device=device))
            tgt_idx.append(tgt.to(device))
        if len(batch_idx) == 0:
            return (
                torch.empty(0, dtype=torch.long, device=device),
                torch.empty(0, dtype=torch.long, device=device),
            )
        return torch.cat(batch_idx), torch.cat(tgt_idx)

    def loss_labels(self, outputs: Dict[str, torch.Tensor], targets: List[Dict[str, torch.Tensor]], indices) -> Dict[str, torch.Tensor]:
        src_logits = outputs['class_logits']
        bs, num_queries, num_classes = src_logits.shape

        target_classes = torch.full(
            (bs, num_queries),
            fill_value=self.num_classes if self.include_background else 0,
            dtype=torch.long,
            device=src_logits.device,
        )

        if indices:
            src_idx = self._get_src_permutation_idx(indices, src_logits.device)
            tgt_idx = self._get_tgt_permutation_idx(indices, src_logits.device)
            if src_idx[0].numel() > 0:
                gathered = torch.cat([targets[i]['labels'][J] for i, (_, J) in enumerate(indices) if J.numel() > 0])
                target_classes[src_idx] = gathered.to(src_logits.device)

        empty_weight = self.empty_weight.to(src_logits.device)
        if getattr(self, 'use_focal_loss', False):
            log_probs = F.log_softmax(src_logits, dim=-1)
            probs = log_probs.exp()
            gamma = float(getattr(self, 'focal_gamma', 2.0))
            alpha = float(getattr(self, 'focal_alpha', 0.25))

            log_pt = log_probs.gather(-1, target_classes.unsqueeze(-1)).squeeze(-1)
            pt = probs.gather(-1, target_classes.unsqueeze(-1)).squeeze(-1)

            focal_weight = (alpha * (1 - pt) ** gamma).detach()

            if empty_weight is not None:
                class_weight = empty_weight[target_classes]
                focal_weight = focal_weight * class_weight

            loss_ce = -(focal_weight * log_pt)
            loss_ce = loss_ce.mean()
        else:
            loss_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, weight=empty_weight)
        return {'loss_ce': loss_ce}

    def loss_masks(self, outputs: Dict[str, torch.Tensor], targets: List[Dict[str, torch.Tensor]], indices) -> Dict[str, torch.Tensor]:
        src_masks = outputs['mask_logits']
        if not indices:
            zero = src_masks.sum() * 0
            return {'loss_mask': zero, 'loss_dice': zero}

        src_idx = self._get_src_permutation_idx(indices, src_masks.device)
        tgt_idx = self._get_tgt_permutation_idx(indices, src_masks.device)
        if src_idx[0].numel() == 0 or tgt_idx[0].numel() == 0:
            zero = src_masks.sum() * 0
            return {'loss_mask': zero, 'loss_dice': zero}

        pred_masks = src_masks[src_idx]
        target_masks = torch.cat([
            targets[i]['masks'][J].to(src_masks.device)
            for i, (_, J) in enumerate(indices)
            if J.numel() > 0
        ])

        target_masks = F.interpolate(
            target_masks.unsqueeze(1).float(),
            size=pred_masks.shape[-2:],
            mode='bilinear',
            align_corners=False,
        ).squeeze(1)

        loss_mask = F.binary_cross_entropy_with_logits(pred_masks, target_masks, reduction='mean')

        pred_probs = pred_masks.sigmoid().flatten(1)
        target_flat = target_masks.flatten(1)
        numerator = 2 * (pred_probs * target_flat).sum(1)
        denominator = pred_probs.sum(1) + target_flat.sum(1)
        loss_dice = (1 - (numerator + 1) / (denominator + 1)).mean()

        return {'loss_mask': loss_mask, 'loss_dice': loss_dice}

    def forward(self, outputs: Dict[str, torch.Tensor], targets: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        indices = self.matcher(outputs, targets)

        losses = {}
        losses.update(self.loss_labels(outputs, targets, indices))
        losses.update(self.loss_masks(outputs, targets, indices))

        device = outputs['class_logits'].device
        total = torch.tensor(0.0, device=device)
        for name, weight in self.weight_dict.items():
            if name in losses:
                total = total + weight * losses[name]

        if self.aux_loss and 'aux_outputs' in outputs:
            for aux in outputs['aux_outputs']:
                aux_indices = self.matcher(aux, targets)
                l_dict = self.loss_labels(aux, targets, aux_indices)
                l_dict.update(self.loss_masks(aux, targets, aux_indices))
                for name, value in l_dict.items():
                    key = f'{name}_aux'
                    if key not in losses:
                        losses[key] = value
                    else:
                        losses[key] = losses[key] + value
                    if name in self.weight_dict:
                        total = total + self.weight_dict[name] * value

        losses['loss_total'] = total
        return losses


__all__ = [
    'Mask2FormerHead',
    'HungarianMatcher',
    'Mask2FormerSetCriterion',
]
