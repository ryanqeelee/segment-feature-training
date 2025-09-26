import math
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimplePixelDecoder(nn.Module):
    """
    Legacy lite pixel decoder retained for backwards compatibility.
    """

    def __init__(self, in_channels: int = 256, out_channels: int = 256):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.proj_convs = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            for _ in range(4)
        ])
        self.smooth = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, fpn_feats) -> torch.Tensor:
        if isinstance(fpn_feats, dict):
            ordered = []
            for k in ['p2', 'p3', 'p4', 'p5']:
                if k in fpn_feats:
                    ordered.append(fpn_feats[k])
            feats = ordered
        else:
            feats = list(fpn_feats)
        assert len(feats) >= 1, "FPN features required"
        convs = self.proj_convs[:len(feats)]
        proj = [proj_conv(f) for proj_conv, f in zip(convs, feats)]
        target = proj[0]
        up_feats = [target]
        for x in proj[1:]:
            up_feats.append(F.interpolate(x, size=target.shape[-2:], mode='bilinear', align_corners=False))
        fused = torch.stack(up_feats, dim=0).sum(dim=0)
        return self.smooth(fused)


class PositionEmbeddingSine(nn.Module):
    """Standard 2D sine/cosine positional encoding used by Mask2Former."""

    def __init__(self, num_pos_feats: int = 128, temperature: int = 10000, normalize: bool = True, scale: float = 2 * math.pi):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        self.scale = scale

    def forward(self, mask: torch.Tensor) -> torch.Tensor:
        if mask.dim() != 3:
            raise ValueError(f"Expected mask of shape [B,H,W], got {mask.shape}")

        not_mask = ~mask
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)

        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=mask.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()), dim=4).flatten(3)

        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos


class Mask2FormerPixelDecoder(nn.Module):
    """
    Top-down pixel decoder that exposes multi-scale features, attention masks,
    and positional encodings for the Mask2Former transformer decoder.
    """

    def __init__(
        self,
        in_channels_list: List[int],
        conv_dim: int = 256,
        mask_dim: int = 256,
        num_feature_levels: int = 3,
    ) -> None:
        super().__init__()
        if len(in_channels_list) != num_feature_levels:
            raise ValueError(
                f"in_channels_list ({len(in_channels_list)}) must match num_feature_levels ({num_feature_levels})"
            )

        self.num_feature_levels = num_feature_levels
        self.conv_dim = conv_dim
        self.mask_dim = mask_dim

        self.lateral_convs = nn.ModuleList()
        self.output_convs = nn.ModuleList()
        for in_channels in in_channels_list:
            self.lateral_convs.append(nn.Sequential(
                nn.Conv2d(in_channels, conv_dim, kernel_size=1),
                nn.GroupNorm(32, conv_dim),
                nn.ReLU(inplace=True),
            ))
            self.output_convs.append(nn.Sequential(
                nn.Conv2d(conv_dim, conv_dim, kernel_size=3, padding=1),
                nn.GroupNorm(32, conv_dim),
                nn.ReLU(inplace=True),
            ))

        self.mask_projection = nn.Conv2d(conv_dim, mask_dim, kernel_size=1)
        self.pos_embedder = PositionEmbeddingSine(conv_dim // 2, normalize=True)

    def _order_features(self, fpn_feats: Dict[str, torch.Tensor]) -> List[torch.Tensor]:
        keys = sorted(fpn_feats.keys(), key=lambda k: int(k[1:]), reverse=True)
        feats: List[torch.Tensor] = [fpn_feats[k] for k in keys]
        if len(feats) != self.num_feature_levels:
            raise ValueError(
                f"Expected {self.num_feature_levels} pyramid features, got {len(feats)} ({list(fpn_feats.keys())})"
            )
        return feats

    def forward(self, fpn_feats: Dict[str, torch.Tensor]) -> Dict[str, List[torch.Tensor]]:
        pyramid_feats = self._order_features(fpn_feats)

        outputs: List[torch.Tensor] = []
        prev: torch.Tensor = None  # type: ignore
        for lateral_conv, output_conv, feat in zip(self.lateral_convs, self.output_convs, pyramid_feats):
            cur = lateral_conv(feat)
            if prev is not None:
                cur = cur + F.interpolate(prev, size=cur.shape[-2:], mode='bilinear', align_corners=False)
            cur = output_conv(cur)
            outputs.append(cur)
            prev = cur

        # outputs are from coarse->fine, reverse to fine->coarse (stride 4,8,16,...)
        outputs = outputs[::-1]

        mask_features = self.mask_projection(outputs[0])

        multi_scale_features: List[torch.Tensor] = []
        multi_scale_masks: List[torch.Tensor] = []
        multi_scale_positional_embeddings: List[torch.Tensor] = []
        for feat in outputs:
            B, _, H, W = feat.shape
            attn_mask = torch.zeros((B, H, W), dtype=torch.bool, device=feat.device)
            pos_emb = self.pos_embedder(attn_mask).to(feat.dtype)
            multi_scale_features.append(feat)
            multi_scale_masks.append(attn_mask)
            multi_scale_positional_embeddings.append(pos_emb)

        return {
            'mask_features': mask_features,
            'multi_scale_features': multi_scale_features,
            'multi_scale_attention_masks': multi_scale_masks,
            'multi_scale_positional_embeddings': multi_scale_positional_embeddings,
        }


__all__ = [
    'SimplePixelDecoder',
    'Mask2FormerPixelDecoder',
    'PositionEmbeddingSine',
]
