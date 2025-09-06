import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class SimplePixelDecoder(nn.Module):
    """
    A lite pixel decoder that fuses FPN features into a single 1/4 resolution feature map.
    Assumes FPN outputs a list of feature maps from high to low resolution with same channels.
    """
    def __init__(self, in_channels: int = 256, out_channels: int = 256):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        # Lateral convs to unify channels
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
        # Accept dict from FPN {'p2','p3','p4','p5'} or list/tuple
        if isinstance(fpn_feats, dict):
            ordered = []
            for k in ['p2', 'p3', 'p4', 'p5']:
                if k in fpn_feats:
                    ordered.append(fpn_feats[k])
            feats = ordered
        else:
            feats = list(fpn_feats)
        assert len(feats) >= 1, "FPN features required"
        # Ensure we have matching number of projection convs
        convs = self.proj_convs[:len(feats)]
        proj = [proj_conv(f) for proj_conv, f in zip(convs, feats)]
        # Upsample all to stride of highest resolution (P2 ~ 1/4)
        target = proj[0]
        up_feats = [target]
        for x in proj[1:]:
            up_feats.append(F.interpolate(x, size=target.shape[-2:], mode='bilinear', align_corners=False))
        fused = torch.stack(up_feats, dim=0).sum(dim=0)
        return self.smooth(fused)


