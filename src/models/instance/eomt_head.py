import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
import math


class EoMTLiteHead(nn.Module):
    """
    Improved Encoder-only Mask Transformer for edge deployment:
    - 基于CVPR 2025 EoMT思想，适配DINOv3 + TensorRT推理
    - 核心特性: learned queries + attention injection + TensorRT优化
    - 训练: A100 80G高质量训练
    - 推理: Jetson Orin Nano + TensorRT引擎
    """
    def __init__(self, 
                 num_classes: int, 
                 num_queries: int = 50,        # 边缘友好: 从100减少到50
                 d_model: int = 256,           # 降低维度节省内存
                 in_channels: int = 256,       # pixel decoder输出通道
                 num_heads: int = 4,           # 轻量注意力头
                 dropout: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.d_model = d_model
        
        # 输入投影: pixel decoder -> d_model
        self.input_proj = nn.Conv2d(in_channels, d_model, kernel_size=1)
        
        # EoMT核心: 可学习的queries (实例原型)
        self.learned_queries = nn.Parameter(torch.randn(num_queries, d_model))
        
        # 轻量化attention层 (EoMT的核心机制)
        self.cross_attention = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        
        # 输出层
        self.class_head = nn.Linear(d_model, num_classes)
        self.mask_embed = nn.Linear(d_model, d_model)
        
        # 位置编码 (简化版)
        self.register_buffer('pos_embed_cache', None)
        
        # Layer normalization for stability
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # 初始化
        self._reset_parameters()
    
    def _reset_parameters(self):
        """Initialize parameters following EoMT best practices"""
        # Xavier初始化learned queries
        nn.init.xavier_uniform_(self.learned_queries)
        
        # 标准初始化其他层
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def _get_pos_embed(self, H: int, W: int, device: torch.device) -> torch.Tensor:
        """获取2D位置编码 (缓存优化)"""
        if (self.pos_embed_cache is None or 
            self.pos_embed_cache.shape[-2:] != (H, W)):
            
            # 生成2D正弦位置编码
            y_embed = torch.arange(H, dtype=torch.float32, device=device)
            x_embed = torch.arange(W, dtype=torch.float32, device=device)
            
            y_embed = y_embed.unsqueeze(1).repeat(1, W)
            x_embed = x_embed.unsqueeze(0).repeat(H, 1)
            
            dim_t = torch.arange(self.d_model // 2, dtype=torch.float32, device=device)
            dim_t = 10000 ** (2 * dim_t / self.d_model)
            
            pos_x = x_embed.unsqueeze(-1) / dim_t
            pos_y = y_embed.unsqueeze(-1) / dim_t
            
            pos_x = torch.stack([pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()], dim=3).flatten(2)
            pos_y = torch.stack([pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()], dim=3).flatten(2)
            
            pos_embed = torch.cat([pos_y, pos_x], dim=-1)  # [H, W, d_model]
            self.register_buffer('pos_embed_cache', pos_embed.unsqueeze(0))
        
        return self.pos_embed_cache

    def forward(self, pixel_feats: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        EoMT前向传播
        Args:
            pixel_feats: [B, in_channels, H, W] pixel decoder输出
        Returns:
            Dict with class_logits [B, Q, num_classes] and mask_logits [B, Q, H, W]
        """
        B, _, H, W = pixel_feats.shape
        
        # 投影到目标维度
        x = self.input_proj(pixel_feats)  # [B, d_model, H, W]
        
        # 添加位置编码
        pos_embed = self._get_pos_embed(H, W, x.device)  # [1, H, W, d_model]
        x_with_pos = x + pos_embed.permute(0, 3, 1, 2)   # [B, d_model, H, W]
        
        # 展平为序列: [B, H*W, d_model]
        x_seq = x_with_pos.flatten(2).permute(0, 2, 1)
        
        # 扩展learned queries到batch维度
        queries = self.learned_queries.unsqueeze(0).expand(B, -1, -1)  # [B, num_queries, d_model]
        
        # EoMT核心: Cross-attention between queries and pixel features
        # 这是EoMT相比传统方法的关键创新
        enhanced_queries, attention_weights = self.cross_attention(
            query=self.norm1(queries),     # [B, num_queries, d_model]
            key=self.norm2(x_seq),         # [B, H*W, d_model]  
            value=self.norm2(x_seq)        # [B, H*W, d_model]
        )
        
        # 残差连接
        queries = queries + enhanced_queries
        
        # 分类预测
        class_logits = self.class_head(queries)  # [B, num_queries, num_classes]
        
        # 掩码预测: query-conditioned mask generation
        mask_embed = self.mask_embed(queries)    # [B, num_queries, d_model]
        
        # 高效的掩码生成: 使用原始特征而非enhanced features
        mask_logits = torch.einsum('bqc,bchw->bqhw', mask_embed, x)  # [B, num_queries, H, W]
        
        return {
            'class_logits': class_logits,
            'mask_logits': mask_logits
        }


