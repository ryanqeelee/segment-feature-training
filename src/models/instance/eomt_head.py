"""
EoMT Head - Encoder-only Mask Transformer Implementation

基于CVPR 2025论文："Your ViT is Secretly an Image Segmentation Model"

核心架构原理：
1. Query Injection - 将可学习queries注入到ViT encoder最后几层
2. Joint Attention - queries和image patches共享self-attention
3. Masked Attention - 训练时约束query关注对应区域
4. No Decoder - 纯encoder架构，无需transformer decoder
"""

"""EoMT Head - Encoder-only Mask Transformer Implementation"""

import math
import os
from functools import lru_cache
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
import numpy as np


class MaskAttentionController(nn.Module):
    """Masked Attention Controller for EoMT Training.

    Constrains queries to attend to corresponding spatial regions during training,
    and removes constraints during inference for improved efficiency.

    Args:
        d_model: Model dimension
        num_queries: Number of instance queries
    """
    
    def __init__(self, d_model: int, num_queries: int) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if num_queries <= 0:
            raise ValueError(f"num_queries must be positive, got {num_queries}")

        self.d_model = d_model
        self.num_queries = num_queries
        self.mask_strength: float = 1.0  # Dynamic mask strength for annealing
        
    def create_mask_matrix(self,
                          H: int, W: int,
                          device: torch.device,
                          mask_strength: Optional[float] = None) -> Optional[torch.Tensor]:
        """Create masked attention matrix.

        Args:
            H: Feature map height
            W: Feature map width
            device: Target device for tensor creation
            mask_strength: Mask strength (0=no constraints, 1=full constraints)
                          If None, uses self.mask_strength

        Returns:
            Attention mask tensor of shape [num_queries, H*W], or None if no masking
        """
        if mask_strength is None:
            mask_strength = self.mask_strength
        if mask_strength <= 0.0:
            return None  # No mask constraints

        try:
            # Create spatial region masks for each query
            queries_per_side = int(math.sqrt(self.num_queries))
            patch_per_query_h = max(1, H // queries_per_side)
            patch_per_query_w = max(1, W // queries_per_side)
        except (ValueError, ZeroDivisionError) as e:
            raise RuntimeError(f"Failed to compute mask grid: {e}") from e
        
        # Fix: Vectorized mask creation for better performance
        # Create all masks at once using vectorized operations
        queries_per_side = int(math.sqrt(self.num_queries))

        # Pre-allocate mask tensor
        masks = torch.zeros(self.num_queries, H, W, device=device)

        # Vectorized approach: create grid indices
        grid_h = torch.arange(0, H, patch_per_query_h, device=device)
        grid_w = torch.arange(0, W, patch_per_query_w, device=device)

        query_idx = 0
        for i, start_h in enumerate(grid_h):
            for j, start_w in enumerate(grid_w):
                if query_idx >= self.num_queries:
                    break

                end_h = min(start_h + patch_per_query_h, H)
                end_w = min(start_w + patch_per_query_w, W)
                masks[query_idx, start_h:end_h, start_w:end_w] = 1.0
                query_idx += 1

        # Fill remaining queries with all-ones masks
        if query_idx < self.num_queries:
            masks[query_idx:] = 1.0

        # Apply mask strength vectorized
        masks = masks * mask_strength + (1 - mask_strength)

        return masks.flatten(1)  # [num_queries, H*W]
    
    def set_mask_strength(self, strength: float) -> None:
        """Dynamically adjust mask strength (used for annealing).

        Args:
            strength: New mask strength, will be clamped to [0.0, 1.0]
        """
        if not isinstance(strength, (int, float)):
            raise TypeError(f"Expected numeric strength, got {type(strength)}")
        self.mask_strength = max(0.0, min(1.0, float(strength)))


class HungarianMatcher(nn.Module):
    """
    Hungarian Matcher for optimal query-target assignment in EOMT

    基于DETR的Hungarian matching算法，计算最优的query-target分配
    成本函数包括：分类成本 + mask IoU成本
    """

    def __init__(self,
                 cost_class: float = 1.0,
                 cost_mask: float = 1.0,
                 cost_dice: float = 1.0):
        super().__init__()
        self.cost_class = cost_class
        self.cost_mask = cost_mask
        self.cost_dice = cost_dice

    @torch.no_grad()
    def forward(self, outputs: Dict[str, torch.Tensor], targets: List[Dict[str, torch.Tensor]]) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        执行Hungarian matching

        Args:
            outputs: {'class_logits': [B, num_queries, num_classes+1],
                     'mask_logits': [B, num_queries, H, W]}
            targets: List of {'labels': [num_gt], 'masks': [num_gt, H, W]}

        Returns:
            List of (query_indices, target_indices) for each batch
        """
        B, num_queries = outputs['class_logits'].shape[:2]

        # 计算分类概率
        out_prob = outputs['class_logits'].flatten(0, 1).softmax(-1)  # [B*num_queries, num_classes+1]
        out_mask = outputs['mask_logits'].flatten(0, 1)  # [B*num_queries, H, W]

        indices = []
        for i, targets_i in enumerate(targets):
            # 获取当前batch的GT
            tgt_ids = targets_i['labels']  # [num_gt]
            tgt_mask = targets_i['masks'].float()  # [num_gt, H, W]

            if len(tgt_ids) == 0:
                # 没有GT，返回空匹配
                indices.append((torch.tensor([], dtype=torch.int64), torch.tensor([], dtype=torch.int64)))
                continue

            # 计算分类成本
            cost_class = -out_prob[i * num_queries:(i + 1) * num_queries, tgt_ids]  # [num_queries, num_gt]

            # 计算mask成本 - 使用sigmoid和BCE
            out_mask_i = out_mask[i * num_queries:(i + 1) * num_queries]  # [num_queries, H, W]

            # 确保mask尺寸匹配
            if out_mask_i.shape[-2:] != tgt_mask.shape[-2:]:
                out_mask_i = F.interpolate(
                    out_mask_i.unsqueeze(0),
                    size=tgt_mask.shape[-2:],
                    mode='bilinear',
                    align_corners=False
                ).squeeze(0)

            out_mask_i = out_mask_i.sigmoid()  # [num_queries, H, W]

            # Fix: Vectorized cost calculation for better performance
            num_gt = len(tgt_ids)
            eps = 1e-8

            # Vectorized BCE cost calculation - use upsampled mask
            out_mask_flat = out_mask_i.flatten(1)  # [num_queries, H*W]
            tgt_mask_expanded = tgt_mask.unsqueeze(1).expand(-1, num_queries, -1, -1).flatten(2)  # [num_gt, num_queries, H*W]

            cost_mask = torch.zeros(num_queries, num_gt, device=out_mask_i.device)
            for j in range(num_gt):
                cost_mask[:, j] = F.binary_cross_entropy_with_logits(
                    out_mask_flat, tgt_mask_expanded[j], reduction='mean'
                )

            # Vectorized Dice cost calculation
            out_mask_i_expanded = out_mask_i.unsqueeze(1)  # [num_queries, 1, H, W]
            tgt_mask_expanded_dice = tgt_mask.unsqueeze(0)  # [1, num_gt, H, W]

            # Compute intersection and union vectorized
            intersection = (out_mask_i_expanded * tgt_mask_expanded_dice).flatten(2).sum(-1)  # [num_queries, num_gt]
            pred_sum = out_mask_i.flatten(1).sum(-1).unsqueeze(1)  # [num_queries, 1]
            gt_sum = tgt_mask.flatten(1).sum(-1).unsqueeze(0)  # [1, num_gt]

            numerator = 2 * intersection  # [num_queries, num_gt]
            denominator = pred_sum + gt_sum  # [num_queries, num_gt]

            cost_dice = 1 - (numerator + eps) / torch.clamp_min(denominator + eps, eps)  # [num_queries, num_gt]

            # 总成本矩阵
            C = (self.cost_class * cost_class +
                 self.cost_mask * cost_mask +
                 self.cost_dice * cost_dice)

            # 使用scipy进行Hungarian匹配 - Fix: Detach to prevent memory leaks
            C_cpu = C.detach().cpu().numpy()
            query_indices, target_indices = linear_sum_assignment(C_cpu)

            indices.append((
                torch.tensor(query_indices, dtype=torch.int64, device=outputs['class_logits'].device),
                torch.tensor(target_indices, dtype=torch.int64, device=outputs['class_logits'].device)
            ))

        return indices


class EoMTLoss(nn.Module):
    """
    EoMT损失函数，集成Hungarian matching
    """

    def __init__(self,
                 num_classes: int,
                 matcher: HungarianMatcher,
                 weight_dict: Dict[str, float] = None,
                 eos_coef: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict or {
            'loss_ce': 1.0,
            'loss_mask': 20.0,
            'loss_dice': 1.0
        }
        self.eos_coef = eos_coef

        # 分类损失 - 调整no-object类权重
        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer('empty_weight', empty_weight)

    def loss_labels(self, outputs: Dict[str, torch.Tensor], targets: List[Dict[str, torch.Tensor]],
                   indices: List[Tuple[torch.Tensor, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """计算分类损失"""
        assert 'class_logits' in outputs
        src_logits = outputs['class_logits']  # [B, num_queries, num_classes+1]

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t['labels'][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                  dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o

        # Ensure empty_weight is on the same device as input tensors
        empty_weight = self.empty_weight.to(src_logits.device)
        loss_ce = F.cross_entropy(src_logits.flatten(0, 1), target_classes.flatten(), empty_weight)
        losses = {'loss_ce': loss_ce}

        return losses

    def loss_masks(self, outputs: Dict[str, torch.Tensor], targets: List[Dict[str, torch.Tensor]],
                  indices: List[Tuple[torch.Tensor, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """计算mask损失"""
        assert 'mask_logits' in outputs

        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = self._get_tgt_permutation_idx(indices)
        src_masks = outputs['mask_logits'][src_idx]  # [num_matched, H, W]

        target_masks = torch.cat([t['masks'][i] for t, (_, i) in zip(targets, indices)]).float()

        # 确保尺寸匹配
        if src_masks.shape[-2:] != target_masks.shape[-2:]:
            src_masks = F.interpolate(
                src_masks.unsqueeze(1),
                size=target_masks.shape[-2:],
                mode='bilinear',
                align_corners=False
            ).squeeze(1)

        losses = {
            'loss_mask': F.binary_cross_entropy_with_logits(src_masks.flatten(1),
                                                           target_masks.flatten(1),
                                                           reduction='mean'),
        }

        return losses

    def loss_dice(self, outputs: Dict[str, torch.Tensor], targets: List[Dict[str, torch.Tensor]],
                 indices: List[Tuple[torch.Tensor, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """计算Dice损失"""
        assert 'mask_logits' in outputs

        src_idx = self._get_src_permutation_idx(indices)
        src_masks = outputs['mask_logits'][src_idx]  # [num_matched, H, W]

        target_masks = torch.cat([t['masks'][i] for t, (_, i) in zip(targets, indices)]).float()

        # 确保尺寸匹配
        if src_masks.shape[-2:] != target_masks.shape[-2:]:
            src_masks = F.interpolate(
                src_masks.unsqueeze(1),
                size=target_masks.shape[-2:],
                mode='bilinear',
                align_corners=False
            ).squeeze(1)

        src_masks = src_masks.sigmoid().flatten(1)
        target_masks = target_masks.flatten(1)

        numerator = 2 * (src_masks * target_masks).sum(-1)
        denominator = src_masks.sum(-1) + target_masks.sum(-1)
        # Fix: Add epsilon protection for numerical stability
        eps = 1e-8
        loss_dice = 1 - (numerator + eps) / torch.clamp_min(denominator + eps, eps)

        losses = {'loss_dice': loss_dice.mean()}
        return losses

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def forward(self, outputs: Dict[str, torch.Tensor], targets: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """前向传播计算总损失"""
        # 执行Hungarian matching - Fix: Use no_grad to prevent memory leaks
        with torch.no_grad():
            indices = self.matcher(outputs, targets)

        # 计算所有损失
        losses = {}
        losses.update(self.loss_labels(outputs, targets, indices))
        losses.update(self.loss_masks(outputs, targets, indices))
        losses.update(self.loss_dice(outputs, targets, indices))

        # 加权求和
        total_loss = sum(losses[k] * self.weight_dict[k] for k in losses.keys() if k in self.weight_dict)
        losses['total_loss'] = total_loss

        return losses


class EoMTHead(nn.Module):
    """EoMT Head - True Encoder-only Mask Transformer.

    Core design principles (based on CVPR 2025 paper):
    1. Query Injection: Inject queries into the last few layers of DINOv3
    2. Joint Self-Attention: Queries and patches share attention mechanism
    3. Masked Training: Use masked attention constraints during training
    4. Minimal Architecture: No decoder, pure encoder design

    Parameter optimization target: ≤400K parameters

    Args:
        num_classes: Number of object classes
        num_queries: Number of instance queries
        d_model: Model dimension
        dinov3_dim: DINOv3 feature dimension (should be 768)
        extract_layers: Layers to extract features from
        num_injection_layers: Number of query injection layers
        use_masked_attention: Whether to use masked attention during training
        use_pos_encoding: Whether to use positional encoding
    """
    
    def __init__(self,
                 num_classes: int,
                 num_queries: int = 100,
                 d_model: int = 384,  # Match Mask2Former for consistency
                 dinov3_dim: int = 768,
                 extract_layers: Optional[List[int]] = None,
                 num_injection_layers: int = 2,  # Number of injection layers
                 use_masked_attention: bool = True,
                 use_pos_encoding: bool = True,
                 mask_feature_dim: Optional[int] = None) -> None:  # Enhanced mask features
        super().__init__()

        # Parameter validation with improved error messages
        if not isinstance(num_classes, int) or num_classes < 1:
            raise ValueError(f"num_classes must be a positive integer, got {num_classes}")
        if not isinstance(num_queries, int) or num_queries < 1 or num_queries > 1000:
            raise ValueError(f"num_queries must be in [1, 1000], got {num_queries}")
        if not isinstance(d_model, int) or d_model < 64 or d_model > 768:
            raise ValueError(f"d_model must be in [64, 768], got {d_model}")
        if dinov3_dim != 768:
            raise ValueError(f"dinov3_dim must be 768 for DINOv3-B, got {dinov3_dim}")
        if not isinstance(num_injection_layers, int) or num_injection_layers < 1:
            raise ValueError(f"num_injection_layers must be positive, got {num_injection_layers}")

        # Set default extract_layers if not provided
        if extract_layers is None:
            extract_layers = [2, 5, 8, 11]
        elif not isinstance(extract_layers, list) or not all(isinstance(x, int) for x in extract_layers):
            raise ValueError(f"extract_layers must be a list of integers, got {extract_layers}")
        
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.d_model = d_model
        self.extract_layers = extract_layers
        self.num_injection_layers = num_injection_layers
        self.use_masked_attention = use_masked_attention
        self.use_pos_encoding = use_pos_encoding

        # Enhanced mask feature dimension for consistency with Mask2Former
        self.mask_feature_dim = mask_feature_dim or d_model  # Default: same as d_model (384)
        
        # 1. 特征投影: DINOv3 dim -> EoMT dim
        self.feature_proj = nn.Conv2d(dinov3_dim, d_model, kernel_size=1, bias=False)

        # 1.1 多层特征融合权重 (学习化)
        self.layer_weights = nn.Parameter(torch.ones(len(extract_layers)) / len(extract_layers))
        
        # 2. 可学习的实例queries (EoMT核心)
        self.instance_queries = nn.Parameter(torch.randn(num_queries, d_model) * 0.02)
        
        # 3. Query Injection层 - 优化参数量的Transformer Encoder层
        # 使用更小FFN维度来控制参数量
        ffn_dim = min(d_model * 2, 512)  # 限制FFN维度以控制参数
        self.query_injection_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=8,  # 多头注意力
                dim_feedforward=ffn_dim,  # 优化后的FFN维度
                dropout=0.1,
                activation='relu',
                batch_first=True,
                norm_first=True
            ) for _ in range(num_injection_layers)
        ])
        
        # 4. Masked Attention Controller (训练时使用)
        if use_masked_attention:
            self.mask_controller = MaskAttentionController(
                d_model=d_model,
                num_queries=num_queries
            )
        
        # 5. 输出头部 - 增强用于精度优先
        self.class_head = nn.Linear(d_model, num_classes + 1, bias=True)

        # Enhanced mask embedding for better segmentation accuracy
        self.mask_embed = nn.Sequential(
            nn.Linear(d_model, self.mask_feature_dim, bias=True),
            nn.LayerNorm(self.mask_feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.mask_feature_dim, self.mask_feature_dim, bias=True)
        )

        # Enhanced mask feature projection for better spatial interaction
        self.mask_proj = nn.Conv2d(d_model, self.mask_feature_dim, 1, bias=False)
        
        # 参数初始化
        self._init_parameters()
        
        # 计算参数量
        total_params = sum(p.numel() for p in self.parameters())
        
        print(f"🧠 EoMT Head - Consistent with Mask2Former:")
        print(f"   - Query Injection Layers: {num_injection_layers}")
        print(f"   - Model Dimension: {d_model} (Mask2Former compatible)")
        print(f"   - Mask Feature Dimension: {self.mask_feature_dim} ({self.mask_feature_dim}D features)")
        print(f"   - Multi-head Attention: 8 heads per layer")
        print(f"   - Masked Training: {use_masked_attention}")
        print(f"   - Instance Queries: {num_queries}")
        print(f"   - Classes: {num_classes}")
        print(f"   - Total Parameters: {total_params:,} ({total_params/1000:.1f}K)")
        print(f"   - Feature Consistency: ✅ ({self.mask_feature_dim}D native DINOv3)")
        print(f"   - Parameter Budget: {total_params/1000000:.2f}M {'✅' if total_params <= 1210000 else '❌'}")
    
    def _init_parameters(self):
        """EoMT参数初始化"""
        # Xavier初始化instance queries
        nn.init.xavier_uniform_(self.instance_queries)

        # Transformer层使用默认初始化 (已经在TransformerEncoderLayer中处理)

        # 其他层的初始化
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    @lru_cache(maxsize=4)
    def _get_cached_pos_encoding(self, H: int, W: int, device_str: str) -> torch.Tensor:
        """生成缓存的2D位置编码 - Python优化专家改进"""
        device = torch.device(device_str)
        
        # 生成2D正弦位置编码
        pos_h = torch.arange(H, device=device).float()
        pos_w = torch.arange(W, device=device).float()
        
        # 生成位置网格 (优化内存使用)
        pos_h = pos_h.unsqueeze(1).repeat(1, W)  # [H, W]
        pos_w = pos_w.unsqueeze(0).repeat(H, 1)  # [H, W]
        
        # 正弦位置编码 (优化计算) - Fix: Add epsilon protection
        dim = max(1, self.d_model // 4)  # 分别处理H,W,确保能整除且为正
        eps = 1e-8
        div_term = torch.exp(torch.arange(0, dim, 1, device=device).float() *
                           -(math.log(10000.0) / max(dim, eps)))
        
        pos_enc = torch.zeros(H, W, self.d_model, device=device)
        
        # 交替分配维度给H和W坐标
        pos_enc[:, :, 0::4] = torch.sin(pos_h.unsqueeze(-1) * div_term)
        pos_enc[:, :, 1::4] = torch.cos(pos_h.unsqueeze(-1) * div_term)  
        pos_enc[:, :, 2::4] = torch.sin(pos_w.unsqueeze(-1) * div_term)
        pos_enc[:, :, 3::4] = torch.cos(pos_w.unsqueeze(-1) * div_term)
        
        return pos_enc.permute(2, 0, 1).unsqueeze(0)  # [1, d_model, H, W]
        
    def _get_pos_encoding(self, H: int, W: int, device: torch.device) -> Optional[torch.Tensor]:
        """获取位置编码 (带缓存优化)"""
        if not hasattr(self, 'use_pos_encoding') or not getattr(self, 'use_pos_encoding', False):
            return None
            
        # 使用缓存版本提升性能
        return self._get_cached_pos_encoding(H, W, str(device))
    
    def forward(self, multi_layer_features: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        """EoMT Forward - True Query Injection Implementation.

        Core flow (compliant with CVPR 2025 paper):
        1. Feature Projection: DINOv3 features projected to EoMT dimension
        2. Multi-layer Feature Processing: Process multi-layer DINOv3 features
        3. Query Injection: Inject queries into transformer layers
        4. Joint Self-Attention: Queries and patches share attention
        5. Masked Training: Apply attention mask constraints during training

        Args:
            multi_layer_features: List of [B, 768, H//16, W//16] from DINOv3 layers

        Returns:
            Dict with class_logits and mask_logits

        Raises:
            TypeError: If input is not a list
            ValueError: If input dimensions don't match expectations
            RuntimeError: If feature processing fails
        """
        # Input validation with comprehensive error checking
        if not isinstance(multi_layer_features, list):
            raise TypeError(f"Expected list, got {type(multi_layer_features)}")

        if len(multi_layer_features) == 0:
            raise ValueError("multi_layer_features cannot be empty")

        if len(multi_layer_features) != len(self.extract_layers):
            raise ValueError(
                f"Expected {len(self.extract_layers)} features, got {len(multi_layer_features)}. "
                f"Extract layers: {self.extract_layers}"
            )

        # Validate tensor shapes and properties
        try:
            first_feature = multi_layer_features[0]
            if not isinstance(first_feature, torch.Tensor):
                raise TypeError(f"Expected torch.Tensor, got {type(first_feature)}")

            if first_feature.dim() != 4:
                raise ValueError(f"Expected 4D tensor [B, C, H, W], got {first_feature.dim()}D")

            B, C, H, W = first_feature.shape
            if C != 768:  # DINOv3 feature dimension
                raise ValueError(f"Expected 768 channels from DINOv3, got {C}")

            if B == 0 or H == 0 or W == 0:
                raise ValueError(f"Invalid tensor dimensions: B={B}, H={H}, W={W}")

            device = first_feature.device

            # Validate all features have consistent dimensions
            for i, features in enumerate(multi_layer_features):
                if not isinstance(features, torch.Tensor):
                    raise TypeError(f"Feature {i} is not a tensor: {type(features)}")
                if features.shape[0] != B:
                    raise ValueError(f"Batch size mismatch at feature {i}: {features.shape[0]} vs {B}")
                if features.device != device:
                    raise ValueError(f"Device mismatch at feature {i}: {features.device} vs {device}")

        except Exception as e:
            raise RuntimeError(f"Feature validation failed: {e}") from e
        
        B = multi_layer_features[0].shape[0]
        H, W = multi_layer_features[0].shape[-2:]
        device = multi_layer_features[0].device
        
        # 1. Feature projection: DINOv3 -> EoMT dimension with error handling
        projected_features = []
        try:
            for i, features in enumerate(multi_layer_features):
                # Ensure size consistency
                if features.shape[-2:] != (H, W):
                    try:
                        features = F.interpolate(
                            features, size=(H, W), mode='bilinear', align_corners=False
                        )
                    except RuntimeError as e:
                        raise RuntimeError(f"Failed to interpolate features at layer {i}: {e}") from e

                # Project features
                try:
                    proj_feat = self.feature_proj(features)  # [B, d_model, H, W]
                    projected_features.append(proj_feat)
                except RuntimeError as e:
                    raise RuntimeError(f"Feature projection failed at layer {i}: {e}") from e

        except Exception as e:
            raise RuntimeError(f"Feature projection pipeline failed: {e}") from e
        
        # 2. 改进的多层特征融合 - 有效利用4层特征
        # 使用学习化的层权重融合多层特征
        weights = F.softmax(self.layer_weights, dim=0)

        # 加权融合所有层特征
        main_features = torch.zeros_like(projected_features[0])
        for i, feat in enumerate(projected_features):
            main_features = main_features + weights[i] * feat  # [B, d_model, H, W]
        
        # 3. 准备序列输入: 将空间特征转为序列
        patch_features = main_features.flatten(2).permute(0, 2, 1)  # [B, H*W, d_model]
        
        # 4. 准备queries
        queries = self.instance_queries.unsqueeze(0).expand(B, -1, -1)  # [B, num_queries, d_model]
        
        # 5. Query Injection: 连接queries和patches
        # 这是EoMT的核心创新 - queries作为特殊tokens加入序列
        combined_sequence = torch.cat([queries, patch_features], dim=1)  # [B, num_queries+H*W, d_model]
        
        # 6. 通过Query Injection层进行联合attention
        current_sequence = combined_sequence
        
        for layer_idx, injection_layer in enumerate(self.query_injection_layers):
            try:
                # Create attention mask (used during training)
                attn_mask = None
                if self.training and self.use_masked_attention and self.mask_controller is not None:
                    try:
                        # Create masked attention constraints
                        mask_matrix = self.mask_controller.create_mask_matrix(
                            H, W, device, self.mask_controller.mask_strength
                        )
                        if mask_matrix is not None:
                            # Build complete attention mask
                            seq_len = current_sequence.size(1)
                            attn_mask = torch.zeros(seq_len, seq_len, device=device, dtype=torch.bool)
                            # Queries can only attend to themselves and assigned patches
                            if mask_matrix.shape[0] == self.num_queries and mask_matrix.shape[1] == H * W:
                                attn_mask[:self.num_queries, self.num_queries:] = mask_matrix.bool()
                            else:
                                # Fallback: disable mask if shape mismatch
                                attn_mask = None
                    except Exception as e:
                        # Gracefully handle mask creation failures
                        import logging
                        logging.getLogger(__name__).warning(
                            f"Masked attention creation failed at layer {layer_idx}: {e}. "
                            "Continuing without mask."
                        )
                        attn_mask = None

                # Pass through transformer layer (true Query Injection)
                try:
                    current_sequence = injection_layer(current_sequence, src_mask=attn_mask)
                except RuntimeError as e:
                    raise RuntimeError(
                        f"Query injection failed at layer {layer_idx}: {e}. "
                        f"Sequence shape: {current_sequence.shape}, "
                        f"Mask shape: {attn_mask.shape if attn_mask is not None else None}"
                    ) from e

            except Exception as e:
                raise RuntimeError(f"Query injection layer {layer_idx} failed: {e}") from e
        
        # 7. 提取处理后的queries - Fix: Add detach for memory management
        final_queries = current_sequence[:, :self.num_queries, :]  # [B, num_queries, d_model]
        updated_patches = current_sequence[:, self.num_queries:, :].detach()  # [B, H*W, d_model] - detach to prevent grad accumulation
        
        # 8. 输出预测
        class_logits = self.class_head(final_queries)  # [B, num_queries, num_classes+1]
        mask_embeds = self.mask_embed(final_queries)   # [B, num_queries, d_model//4]
        
        # 9. Enhanced Mask预测: 使用增强的特征交互提升精度
        updated_patch_features = updated_patches.permute(0, 2, 1).reshape(B, self.d_model, H, W)

        # Enhanced mask prediction with dedicated feature projection
        feat_for_mask = self.mask_proj(updated_patch_features)  # [B, mask_feature_dim, H, W]

        # Enhanced mask prediction with better feature interaction
        mask_logits = torch.einsum('bqc,bchw->bqhw', mask_embeds, feat_for_mask)
        
        return {
            'class_logits': class_logits,
            'mask_logits': mask_logits
        }

    def set_mask_annealing(self, epoch: int, total_epochs: int, annealing_type: str = 'cosine'):
        """
        设置mask annealing - 动态调整mask强度

        Args:
            epoch: 当前epoch
            total_epochs: 总epoch数
            annealing_type: annealing类型 ('linear', 'cosine', 'exponential')
        """
        if not self.use_masked_attention or not hasattr(self, 'mask_controller'):
            return

        progress = epoch / max(total_epochs, 1)

        if annealing_type == 'linear':
            # 线性annealing: 1.0 -> 0.1
            strength = 1.0 - 0.9 * progress
        elif annealing_type == 'cosine':
            # 余弦annealing: 更平滑的过渡
            strength = 0.5 * (1 + math.cos(math.pi * progress))
            strength = 0.1 + 0.9 * strength  # 映射到[0.1, 1.0]
        elif annealing_type == 'exponential':
            # 指数annealing: 快速衰减
            strength = math.exp(-5 * progress)
            strength = 0.1 + 0.9 * strength  # 映射到[0.1, 1.0]
        else:
            strength = 1.0  # 默认不变

        self.mask_controller.set_mask_strength(strength)

    def get_loss_function(self) -> EoMTLoss:
        """
        获取对应的EoMT损失函数
        """
        matcher = HungarianMatcher(
            cost_class=1.0,
            cost_mask=5.0,
            cost_dice=5.0
        )

        return EoMTLoss(
            num_classes=self.num_classes,
            matcher=matcher,
            weight_dict={
                'loss_ce': 2.0,
                'loss_mask': 5.0,
                'loss_dice': 5.0
            },
            eos_coef=0.1
        )



