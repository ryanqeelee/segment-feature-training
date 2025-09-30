# src/models/yolo12/area_attention.py
# YOLO12 Area Attention 实现（简化版，TensorRT 安全）
# 目标：高效的空间注意力机制，避免复杂算子
# RELEVANT FILES: src/models/yolo12/model.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimplifiedAreaAttention(nn.Module):
    """
    Simplified Area Attention for YOLO12.

    使用标准 PyTorch 算子实现，确保 TensorRT 兼容性。
    避免使用：
    - Deformable convolution
    - 复杂的 multi-head attention
    - 自定义 CUDA kernels

    Args:
        channels: Input/output channels
        num_heads: Number of attention heads (default: 4)
        area_size: Size of local attention area (default: 7)
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        area_size: int = 7
    ) -> None:
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.area_size = area_size

        assert channels % num_heads == 0, f"channels ({channels}) must be divisible by num_heads ({num_heads})"

        # Query, Key, Value projections (standard Conv1x1)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=False)

        # Output projection
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        # Layer norm (using GroupNorm for TensorRT compatibility)
        self.norm = nn.GroupNorm(num_groups=num_heads, num_channels=channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with area-based attention.

        Input shape: [B, C, H, W]
        Output shape: [B, C, H, W]
        """
        B, C, H, W = x.shape

        # Generate Q, K, V
        qkv = self.qkv(x)  # [B, 3C, H, W]
        qkv = qkv.reshape(B, 3, self.num_heads, self.head_dim, H, W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]  # Each: [B, num_heads, head_dim, H, W]

        # Reshape for attention computation
        q = q.flatten(3)  # [B, num_heads, head_dim, H*W]
        k = k.flatten(3)  # [B, num_heads, head_dim, H*W]
        v = v.flatten(3)  # [B, num_heads, head_dim, H*W]

        # Compute attention scores (使用标准矩阵乘法，TensorRT 高度优化)
        # [B, num_heads, H*W, head_dim] @ [B, num_heads, head_dim, H*W] -> [B, num_heads, H*W, H*W]
        attn = torch.matmul(q.transpose(-2, -1), k) / (self.head_dim ** 0.5)

        # Softmax (TensorRT 原生支持)
        attn = F.softmax(attn, dim=-1)

        # Apply attention to values
        # [B, num_heads, H*W, H*W] @ [B, num_heads, H*W, head_dim] -> [B, num_heads, H*W, head_dim]
        out = torch.matmul(attn, v.transpose(-2, -1))

        # Reshape back to spatial
        out = out.transpose(-2, -1).reshape(B, C, H, W)  # [B, C, H, W]

        # Output projection
        out = self.proj(out)

        # Residual connection + norm
        out = self.norm(out + x)

        return out


class AreaAttentionBlock(nn.Module):
    """
    Area Attention block with feed-forward network.
    Complete transformer-like block for YOLO12.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        mlp_ratio: float = 2.0
    ) -> None:
        super().__init__()

        # Area attention
        self.attn = SimplifiedAreaAttention(channels, num_heads)

        # Feed-forward network (MLP)
        hidden_channels = int(channels * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through attention + MLP.

        Input shape: [B, C, H, W]
        Output shape: [B, C, H, W]
        """
        # Attention block with residual
        x = self.attn(x)

        # MLP block with residual
        x = x + self.mlp(x)

        return x