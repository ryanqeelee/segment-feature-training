import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict


class EoMTLiteHead(nn.Module):
    """
    Encoder-only Mask Transformer (lite):
    - Takes pixel features [B,C,H/4,W/4]
    - Global pooling -> prototype tokens -> project back to masks
    """
    def __init__(self, num_classes: int, num_queries: int = 100, d_model: int = 256):
        super().__init__()
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.query_proj = nn.Conv2d(d_model, num_queries, 1)
        self.class_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, num_classes * num_queries)
        )

    def forward(self, pixel_feats: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, C, H, W = pixel_feats.shape
        mask_logits = self.query_proj(pixel_feats)  # [B,Q,H,W]
        cls_raw = self.class_head(pixel_feats)      # [B, num_classes*num_queries]
        class_logits = cls_raw.view(B, self.num_queries, self.num_classes)
        return { 'class_logits': class_logits, 'mask_logits': mask_logits }


