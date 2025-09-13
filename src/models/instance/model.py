import torch
import torch.nn as nn
from typing import Dict, List, Optional

from ..dinov3_frozen_backbone import DINOv3FrozenBackbone
from ..fpn import create_fpn
from .pixel_decoder import SimplePixelDecoder
from .mask2former_head import Mask2FormerLiteHead
from .eomt_head import EoMTHead


class InstanceSegModel(nn.Module):
    def __init__(self,
                 head_type: str = 'mask2former',
                 num_classes: int = 60,
                 num_queries: int = 100,
                 frozen_backbone: bool = True,
                 head_d_model: int = 384,  # Fixed: match config default
                 head_num_layers: int = 3):
        super().__init__()
        # backbone (frozen by default)
        self.backbone = DINOv3FrozenBackbone(
            model_name="dinov3_vitb16",
            pretrained=True,
            input_size=640,
            cache_features=True,
            extract_layers=[2,5,8,11]
        )
        
        # EoMT默认使用多层特征，mask2former使用FPN
        self.use_multilayer_direct = (head_type == 'eomt')
        
        if not self.use_multilayer_direct:
            # Mask2Former路径：backbone -> FPN -> pixel decoder -> head
            self.fpn = create_fpn(
                fpn_type='standard',
                backbone_channels=[768,768,768,768],
                fpn_channels=256,
                num_levels=4
            )
            self.pixel_decoder = SimplePixelDecoder(in_channels=256, out_channels=256)
        else:
            # EoMT路径：backbone多层特征 -> 多层head (无FPN)
            self.fpn = None
            self.pixel_decoder = None
        
        # Instance head
        if head_type == 'mask2former':
            self.head = Mask2FormerLiteHead(num_classes=num_classes, num_queries=num_queries, d_model=head_d_model, num_layers=head_num_layers, in_channels=256)
        elif head_type == 'eomt':
            # EoMT: True Encoder-only Mask Transformer (CVPR 2025)
            # 参数验证和适配
            validated_d_model = max(64, min(768, head_d_model))  # 放宽限制
            if validated_d_model != head_d_model:
                print(f"Warning: Adjusted d_model from {head_d_model} to {validated_d_model} for EoMT compatibility")
            
            self.head = EoMTHead(
                num_classes=num_classes,
                num_queries=min(1000, max(1, num_queries)),
                d_model=validated_d_model,
                dinov3_dim=768,
                extract_layers=[2, 5, 8, 11],
                num_injection_layers=getattr(head_num_layers, 'num_injection_layers', 2),  # 默认2层
                use_masked_attention=True,  # 训练时启用
                use_pos_encoding=True       # 启用位置编码
            )
        else:
            raise ValueError(f"Unknown head_type: {head_type}")

        self.num_classes = num_classes
        self.num_queries = num_queries
        self.head_type = head_type
        self.head_d_model = head_d_model
        self.head_num_layers = head_num_layers

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # 获取backbone多层特征
        feats = self.backbone.get_intermediate_features(x, layer_indices=[2,5,8,11])
        
        if self.use_multilayer_direct:
            # 多层EoMT：直接使用backbone多层特征
            outputs = self.head(feats)
        else:
            # 传统路径：FPN -> pixel decoder -> head
            fpn_feats = self.fpn(feats)
            pixel_feats = self.pixel_decoder(fpn_feats)
            outputs = self.head(pixel_feats)
        
        return outputs

    def get_parameter_groups(self, base_lr: float = 1e-4) -> List[Dict]:
        param_groups = [
            { 'params': self.backbone.parameters(), 'lr': base_lr * 0.1, 'name': 'backbone' }
        ]
        
        # 添加neck组件参数 (如果存在)
        if not self.use_multilayer_direct:
            neck_params = list(self.fpn.parameters()) + list(self.pixel_decoder.parameters())
            param_groups.append({ 'params': neck_params, 'lr': base_lr * 1.0, 'name': 'neck' })
        
        # 头部参数
        param_groups.append({ 'params': self.head.parameters(), 'lr': base_lr * 1.0, 'name': 'head' })
        
        return param_groups

    def get_model_info(self) -> Dict:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        # 分模块统计参数量
        backbone_params = sum(p.numel() for p in self.backbone.parameters())
        head_params = sum(p.numel() for p in self.head.parameters())
        
        # FPN/Pixel Decoder参数（如果存在）
        neck_params = 0
        if not self.use_multilayer_direct:
            neck_params += sum(p.numel() for p in self.fpn.parameters())
            neck_params += sum(p.numel() for p in self.pixel_decoder.parameters())
        
        # 验证轻量化目标
        head_params_k = head_params / 1000
        target_achieved = head_params <= 400000  # 400K参数目标
        
        return {
            'model_name': f"DINOv3-Instance-{self.head_type}",
            'version': '0.1',
            'num_classes': self.num_classes,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'backbone_parameters': backbone_params,
            'head_parameters': head_params,
            'neck_parameters': neck_params,
            'head_d_model': self.head_d_model,
            'head_num_layers': self.head_num_layers,
            'lightweight_target_achieved': target_achieved,
            'head_params_k': f"{head_params_k:.1f}K",
        }


