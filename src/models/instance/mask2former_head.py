import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model: int = 256, nhead: int = 8, dim_feedforward: int = 1024):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward), nn.ReLU(inplace=True), nn.Linear(dim_feedforward, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, queries: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        # Self-attention
        q = self.norm1(queries)
        sa, _ = self.self_attn(q, q, q)
        queries = queries + sa
        # Cross-attention
        q = self.norm2(queries)
        ca, _ = self.cross_attn(q, memory, memory)
        queries = queries + ca
        # FFN
        q = self.norm3(queries)
        queries = queries + self.ffn(q)
        return queries


class Mask2FormerLiteHead(nn.Module):
    """
    A lightweight Mask2Former-style head:
    - Inputs: pixel_features [B,C,H/4,W/4]
    - Learnable queries -> transformer decoder over flattened pixel features
    - Predict mask logits and class logits per query
    """
    def __init__(self,
                 num_classes: int,
                 num_queries: int = 100,
                 d_model: int = 384,  # Fixed: match config default
                 num_layers: int = 3,
                 in_channels: int = 256,
                 include_background: bool = True):
        super().__init__()
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.d_model = d_model
        self.include_background = include_background
        self.query_embed = nn.Embedding(num_queries, d_model)
        # Project pixel decoder channels -> d_model
        self.input_proj = nn.Conv2d(in_channels, d_model, kernel_size=1)
        self.decoder = nn.ModuleList([TransformerDecoderLayer(d_model, 8, 1024) for _ in range(num_layers)])
        out_classes = num_classes + 1 if include_background else num_classes
        self.class_head = nn.Linear(d_model, out_classes)
        # Fixed: Add proper mask embedding layer for mask prediction
        self.mask_embed = nn.Linear(d_model, d_model)

    def forward(self, pixel_feats: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, C, H, W = pixel_feats.shape
        src = self.input_proj(pixel_feats)
        memory = src.flatten(2).permute(0, 2, 1)  # [B,HW,C]
        queries = self.query_embed.weight.unsqueeze(0).repeat(B, 1, 1)
        for layer in self.decoder:
            queries = layer(queries, memory)
        class_logits = self.class_head(queries)  # [B,Q,num_classes]
        # Fixed: Use proper mask embedding for mask prediction
        mask_embed = self.mask_embed(queries)  # [B,Q,C]
        mask_logits = torch.einsum('bqc,bchw->bqhw', mask_embed, src)
        return { 'class_logits': class_logits, 'mask_logits': mask_logits }

