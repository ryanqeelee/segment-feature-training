"""
Enhanced EoMT with Multi-Layer Feature Fusion
增强型EOMT：集成多层特征融合的最佳实践实现

核心改进：
1. 多层DINOv3特征提取 [2,5,8,11]  
2. FPN多尺度特征融合
3. 渐进式特征融合策略
4. 层次化查询注意力机制
5. 实例特征提取接口

Author: AI Assistant
Date: 2025-09-10
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union, Any
import math
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class EnhancedEoMTConfig:
    """增强EOMT配置"""
    num_classes: int = 60
    num_queries: int = 200
    input_size: int = 640
    
    # 多层特征配置
    extract_layers: List[int] = None  # [2, 5, 8, 11]
    fpn_channels: int = 256
    use_fpn: bool = True
    
    # 融合策略
    fusion_strategy: str = "progressive"  # "progressive", "attention", "concat"
    layer_weights: List[float] = None  # [0.1, 0.2, 0.3, 0.4]
    
    # 损失权重
    no_object_weight: float = 0.1
    class_weight: float = 2.0
    mask_weight: float = 5.0
    dice_weight: float = 5.0
    
    def __post_init__(self):
        if self.extract_layers is None:
            self.extract_layers = [2, 5, 8, 11]
        if self.layer_weights is None:
            self.layer_weights = [0.1, 0.2, 0.3, 0.4]  # 高层特征权重更大


class MultiLayerFeatureFusion(nn.Module):
    """多层特征融合模块"""
    
    def __init__(self, config: EnhancedEoMTConfig):
        super().__init__()
        self.config = config
        self.d_model = 768  # DINOv3 feature dimension
        self.fusion_strategy = config.fusion_strategy
        
        if config.use_fpn:
            # 集成现有FPN
            from ..fpn import create_fpn
            self.fpn = create_fpn(
                'standard',
                backbone_channels=[768] * 4,
                fpn_channels=config.fpn_channels,
                num_levels=4
            )
            
            # FPN输出转换为统一维度
            self.fpn_projections = nn.ModuleList([
                nn.Linear(config.fpn_channels, self.d_model)
                for _ in range(4)
            ])
        
        # 融合策略实现
        if self.fusion_strategy == "progressive":
            self.progressive_fusion = self._build_progressive_fusion()
        elif self.fusion_strategy == "attention":
            self.attention_fusion = self._build_attention_fusion()
        elif self.fusion_strategy == "concat":
            self.concat_fusion = nn.Linear(self.d_model * 4, self.d_model)
            
        # 层权重（可学习）
        self.layer_weights = nn.Parameter(
            torch.tensor(config.layer_weights, dtype=torch.float32)
        )
        
    def _build_progressive_fusion(self):
        """构建渐进式融合模块"""
        return nn.ModuleList([
            # Stage 1: Layer2 + Layer5
            nn.Sequential(
                nn.Linear(self.d_model * 2, self.d_model),
                nn.LayerNorm(self.d_model),
                nn.ReLU(),
                nn.Dropout(0.1)
            ),
            # Stage 2: Stage1_output + Layer8  
            nn.Sequential(
                nn.Linear(self.d_model * 2, self.d_model),
                nn.LayerNorm(self.d_model),
                nn.ReLU(),
                nn.Dropout(0.1)
            ),
            # Stage 3: Stage2_output + Layer11
            nn.Sequential(
                nn.Linear(self.d_model * 2, self.d_model),
                nn.LayerNorm(self.d_model),
                nn.ReLU(),
                nn.Dropout(0.1)
            )
        ])
    
    def _build_attention_fusion(self):
        """构建注意力融合模块"""
        return nn.ModuleDict({
            'cross_layer_attention': nn.MultiheadAttention(
                self.d_model, num_heads=12, batch_first=True
            ),
            'layer_norm': nn.LayerNorm(self.d_model),
            'ffn': nn.Sequential(
                nn.Linear(self.d_model, self.d_model * 4),
                nn.ReLU(),
                nn.Linear(self.d_model * 4, self.d_model),
                nn.Dropout(0.1)
            )
        })
    
    def forward(self, multi_layer_features: List[torch.Tensor]) -> torch.Tensor:
        """
        多层特征融合前向传播
        
        Args:
            multi_layer_features: [层2特征, 层5特征, 层8特征, 层11特征]
            每个特征: [B, 768, H, W]
            
        Returns:
            融合后的特征: [B, H*W, 768]
        """
        B = multi_layer_features[0].shape[0]
        
        if self.config.use_fpn:
            # 使用FPN处理多层特征
            fpn_features = self.fpn(multi_layer_features)
            
            # 转换FPN输出为sequence格式
            sequence_features = []
            for i, (name, fpn_feat) in enumerate(fpn_features.items()):
                # 投影到统一维度
                _, C, H, W = fpn_feat.shape
                feat_seq = fpn_feat.flatten(2).transpose(1, 2)  # [B, H*W, C]
                feat_projected = self.fpn_projections[i](feat_seq)  # [B, H*W, 768]
                sequence_features.append(feat_projected)
            
            # 将不同尺度特征resize到相同空间分辨率
            target_len = sequence_features[2].shape[1]  # 使用P4作为目标分辨率
            aligned_features = []
            
            for feat in sequence_features:
                if feat.shape[1] != target_len:
                    # 通过插值对齐序列长度
                    current_h = int(feat.shape[1] ** 0.5)
                    target_h = int(target_len ** 0.5)
                    feat_spatial = feat.transpose(1, 2).reshape(B, self.d_model, current_h, current_h)
                    feat_resized = F.interpolate(
                        feat_spatial, 
                        size=(target_h, target_h),
                        mode='bilinear', 
                        align_corners=False
                    )
                    feat_aligned = feat_resized.flatten(2).transpose(1, 2)
                else:
                    feat_aligned = feat
                aligned_features.append(feat_aligned)
            
            layer_features = aligned_features
            
        else:
            # 直接处理原始特征
            layer_features = []
            target_shape = multi_layer_features[0].shape[-2:]  # 使用第一层的空间尺寸
            
            for feat in multi_layer_features:
                if feat.shape[-2:] != target_shape:
                    feat = F.interpolate(feat, size=target_shape, mode='bilinear', align_corners=False)
                feat_seq = feat.flatten(2).transpose(1, 2)  # [B, H*W, 768]
                layer_features.append(feat_seq)
        
        # 应用融合策略
        if self.fusion_strategy == "progressive":
            return self._progressive_fusion_forward(layer_features)
        elif self.fusion_strategy == "attention":
            return self._attention_fusion_forward(layer_features)
        elif self.fusion_strategy == "concat":
            return self._concat_fusion_forward(layer_features)
        else:
            # 默认加权融合
            return self._weighted_fusion_forward(layer_features)
    
    def _progressive_fusion_forward(self, layer_features: List[torch.Tensor]) -> torch.Tensor:
        """渐进式融合"""
        # Stage 1: 融合低层特征 (Layer 2 + Layer 5)
        stage1_input = torch.cat([layer_features[0], layer_features[1]], dim=-1)
        stage1_output = self.progressive_fusion[0](stage1_input)
        
        # Stage 2: 融合中层特征 (Stage1 + Layer 8)
        stage2_input = torch.cat([stage1_output, layer_features[2]], dim=-1)
        stage2_output = self.progressive_fusion[1](stage2_input)
        
        # Stage 3: 融合高层特征 (Stage2 + Layer 11)
        stage3_input = torch.cat([stage2_output, layer_features[3]], dim=-1)
        final_output = self.progressive_fusion[2](stage3_input)
        
        return final_output
    
    def _attention_fusion_forward(self, layer_features: List[torch.Tensor]) -> torch.Tensor:
        """注意力融合"""
        # 将所有层特征拼接
        stacked_features = torch.stack(layer_features, dim=2)  # [B, H*W, 4, 768]
        B, HW, num_layers, D = stacked_features.shape
        
        # Reshape for attention
        features_for_attention = stacked_features.view(B * HW, num_layers, D)
        
        # 自注意力融合不同层
        attended_features, _ = self.attention_fusion['cross_layer_attention'](
            features_for_attention, features_for_attention, features_for_attention
        )
        
        # 加权求和
        weights = F.softmax(self.layer_weights, dim=0)
        weighted_features = (attended_features * weights.view(1, num_layers, 1)).sum(dim=1)
        
        # Reshape back
        fused_features = weighted_features.view(B, HW, D)
        
        # FFN
        fused_features = self.attention_fusion['layer_norm'](fused_features)
        fused_features = fused_features + self.attention_fusion['ffn'](fused_features)
        
        return fused_features
    
    def _concat_fusion_forward(self, layer_features: List[torch.Tensor]) -> torch.Tensor:
        """拼接融合"""
        concatenated = torch.cat(layer_features, dim=-1)  # [B, H*W, 768*4]
        return self.concat_fusion(concatenated)
    
    def _weighted_fusion_forward(self, layer_features: List[torch.Tensor]) -> torch.Tensor:
        """加权融合（基线方法）"""
        weights = F.softmax(self.layer_weights, dim=0)
        weighted_features = sum(w * feat for w, feat in zip(weights, layer_features))
        return weighted_features


class EnhancedEoMTModel(nn.Module):
    """
    增强型EOMT模型：集成多层特征融合
    """
    
    def __init__(self, config: Optional[EnhancedEoMTConfig] = None):
        super().__init__()
        
        self.config = config or EnhancedEoMTConfig()
        self.num_classes = self.config.num_classes
        self.num_queries = self.config.num_queries
        
        # 多层DINOv3 backbone
        try:
            from ..dinov3_frozen_backbone import DINOv3FrozenBackbone
            self.backbone = DINOv3FrozenBackbone(
                model_name='dinov3_vitb16',
                extract_layers=self.config.extract_layers,  # [2, 5, 8, 11]
                input_size=self.config.input_size
            )
            logger.info(f"Loaded multi-layer DINOv3 backbone: layers {self.config.extract_layers}")
        except ImportError:
            raise ImportError("DINOv3FrozenBackbone is required for Enhanced EoMT")
        
        # 多层特征融合模块
        self.feature_fusion = MultiLayerFeatureFusion(self.config)
        
        # Object Queries
        self.query_embed = nn.Parameter(torch.randn(self.num_queries, 768) * 0.02)
        
        # Cross-attention between queries and fused features
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=768, num_heads=12, dropout=0.1, batch_first=True
        )
        
        # Self-attention for query interactions
        self.self_attention = nn.MultiheadAttention(
            embed_dim=768, num_heads=12, dropout=0.1, batch_first=True
        )
        
        # Layer norms
        self.norm1 = nn.LayerNorm(768)
        self.norm2 = nn.LayerNorm(768)
        
        # Prediction heads
        self.class_head = nn.Linear(768, self.config.num_classes + 1)
        self.mask_head = nn.Sequential(
            nn.Linear(768, 768),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(768, 256)
        )
        
        # Spatial projection for mask generation
        self.spatial_proj = nn.Conv2d(768, 256, kernel_size=1)
        
        # Loss computation
        from ..eomt_unified import HungarianMatcher
        self.matcher = HungarianMatcher(
            cost_class=self.config.class_weight,
            cost_mask=self.config.mask_weight,
            cost_dice=self.config.dice_weight
        )
        
        self.loss_weights = {
            'loss_ce': self.config.class_weight,
            'loss_mask': self.config.mask_weight,
            'loss_dice': self.config.dice_weight
        }
        
        self._init_weights()
        logger.info(f"Enhanced EoMT: {self.num_classes} classes, {self.num_queries} queries, "
                   f"fusion={self.config.fusion_strategy}")
    
    def _init_weights(self):
        """初始化权重"""
        nn.init.xavier_uniform_(self.query_embed)
        
        # Class head bias
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(self.class_head.bias, bias_value)
        
        # Mask head
        for module in self.mask_head:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0)
    
    def forward(
        self,
        images: torch.Tensor,
        targets: Optional[List[Dict[str, torch.Tensor]]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播
        
        Args:
            images: [B, 3, H, W] 输入图像
            targets: 训练时的ground truth
            
        Returns:
            预测结果和损失
        """
        B = images.shape[0]
        
        # 1. 多层特征提取
        backbone_features = self.backbone(images)  # List of [B, 768, H//16, W//16]
        
        # 2. 多层特征融合
        fused_features = self.feature_fusion(backbone_features)  # [B, H*W, 768]
        
        # 3. Query processing
        query_tokens = self.query_embed.unsqueeze(0).expand(B, -1, -1)  # [B, 200, 768]
        
        # 4. Cross-attention: queries attend to fused features
        attended_queries, _ = self.cross_attention(
            query=query_tokens,
            key=fused_features,
            value=fused_features
        )
        query_features = self.norm1(attended_queries + query_tokens)
        
        # 5. Self-attention: queries interact with each other
        self_attended_queries, _ = self.self_attention(
            query=query_features,
            key=query_features,
            value=query_features
        )
        query_features = self.norm2(self_attended_queries + query_features)
        
        # 6. Generate predictions
        class_logits = self.class_head(query_features)  # [B, 200, num_classes+1]
        mask_embeddings = self.mask_head(query_features)  # [B, 200, 256]
        
        # 7. Generate masks using the highest-level spatial features
        spatial_features = backbone_features[-1]  # [B, 768, H//16, W//16] - Layer 11
        spatial_projected = self.spatial_proj(spatial_features)  # [B, 256, H//16, W//16]
        
        # Compute mask logits
        spatial_flat = spatial_projected.flatten(2)  # [B, 256, H*W]
        mask_logits_flat = torch.bmm(mask_embeddings, spatial_flat)  # [B, 200, H*W]
        
        H_mask, W_mask = spatial_projected.shape[-2:]
        mask_logits = mask_logits_flat.view(B, self.num_queries, H_mask, W_mask)
        
        # Upsample to input resolution
        mask_logits = F.interpolate(
            mask_logits,
            size=(self.config.input_size, self.config.input_size),
            mode='bilinear',
            align_corners=False
        )
        
        outputs = {
            'class_logits': class_logits,
            'mask_logits': mask_logits
        }
        
        # 8. Compute losses during training
        if self.training and targets is not None:
            from ..eomt_unified import TrueEoMTModel
            loss_computer = TrueEoMTModel(self.config)
            losses = loss_computer._compute_losses(outputs, targets)
            outputs.update(losses)
            
        return outputs
    
    def extract_instance_features(
        self,
        images: torch.Tensor,
        predictions: Dict[str, torch.Tensor],
        confidence_threshold: float = 0.5
    ) -> List[torch.Tensor]:
        """
        提取实例特征用于检索
        
        Args:
            images: [B, 3, H, W] 输入图像
            predictions: 模型预测结果
            confidence_threshold: 置信度阈值
            
        Returns:
            每个实例的特征向量列表
        """
        # 获取多层backbone特征
        backbone_features = self.backbone(images)
        
        # 使用多层特征的加权融合作为实例特征基础
        instance_features = []
        
        class_probs = F.softmax(predictions['class_logits'], dim=-1)
        mask_probs = torch.sigmoid(predictions['mask_logits'])
        
        for b in range(images.shape[0]):
            # 筛选高置信度实例
            max_probs, predicted_classes = class_probs[b].max(dim=-1)
            valid_instances = (max_probs > confidence_threshold) & (predicted_classes < self.num_classes)
            
            batch_instance_features = []
            
            for instance_idx in valid_instances.nonzero(as_tuple=True)[0]:
                # 获取实例mask
                instance_mask = mask_probs[b, instance_idx]  # [H, W]
                
                # 对每个backbone特征层进行mask pooling
                layer_features = []
                for layer_feat in backbone_features:
                    # Resize mask to match feature map
                    feat_h, feat_w = layer_feat.shape[-2:]
                    mask_resized = F.interpolate(
                        instance_mask.unsqueeze(0).unsqueeze(0),
                        size=(feat_h, feat_w),
                        mode='bilinear',
                        align_corners=False
                    ).squeeze()
                    
                    # Mask pooling
                    masked_feat = layer_feat[b] * mask_resized.unsqueeze(0)  # [768, H, W]
                    pooled_feat = masked_feat.sum(dim=(-2, -1)) / (mask_resized.sum() + 1e-6)
                    layer_features.append(pooled_feat)
                
                # 融合多层特征
                if self.config.fusion_strategy == "progressive":
                    # 简化的渐进融合
                    fused_feat = sum(w * feat for w, feat in zip(self.config.layer_weights, layer_features))
                else:
                    # 加权平均
                    fused_feat = sum(w * feat for w, feat in zip(self.config.layer_weights, layer_features))
                
                batch_instance_features.append(fused_feat)
            
            instance_features.extend(batch_instance_features)
        
        return instance_features
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'num_classes': self.num_classes,
            'num_queries': self.num_queries,
            'extract_layers': self.config.extract_layers,
            'fusion_strategy': self.config.fusion_strategy,
            'model_type': 'Enhanced_EoMT_MultiLayer'
        }


# Factory function
def create_enhanced_eomt(
    num_classes: int = 60,
    num_queries: int = 200,
    fusion_strategy: str = "progressive",
    **kwargs
) -> EnhancedEoMTModel:
    """创建增强型EoMT模型"""
    config = EnhancedEoMTConfig(
        num_classes=num_classes,
        num_queries=num_queries,
        fusion_strategy=fusion_strategy,
        **kwargs
    )
    
    return EnhancedEoMTModel(config)


if __name__ == "__main__":
    # 测试增强型EoMT
    print("Testing Enhanced EoMT with Multi-Layer Features...")
    
    config = EnhancedEoMTConfig(fusion_strategy="progressive")
    model = EnhancedEoMTModel(config)
    
    # 测试输入
    images = torch.randn(2, 3, 640, 640)
    
    # 前向传播
    with torch.no_grad():
        outputs = model(images)
    
    print(f"Class logits: {outputs['class_logits'].shape}")
    print(f"Mask logits: {outputs['mask_logits'].shape}")
    print(f"Model info: {model.get_model_info()}")
    
    print("✅ Enhanced EoMT test completed!")