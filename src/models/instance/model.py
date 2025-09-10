import torch
import torch.nn as nn
from typing import Dict, List, Optional
import warnings

from ..dinov3_frozen_backbone import DINOv3FrozenBackbone
from ..fpn import create_fpn
from .pixel_decoder import SimplePixelDecoder
from .mask2former_head import Mask2FormerLiteHead
from .eomt_head import EoMTLiteHead
from .eomt_model import EoMTModel


class InstanceSegModel(nn.Module):
    def __init__(self,
                 head_type: str = 'mask2former',
                 num_classes: int = 60,
                 num_queries: int = 100,
                 frozen_backbone: bool = True,
                 head_d_model: int = 256,
                 head_num_layers: int = 3):
        super().__init__()
        
        # 如果使用EoMT，重定向到真正的EoMT模型
        if head_type == 'eomt':
            warnings.warn(
                "Using legacy InstanceSegModel with 'eomt' head_type is deprecated. "
                "The model will be automatically upgraded to use the full EoMT implementation. "
                "For full EoMT features, consider using ModelFactory.create_model() with UnifiedConfig.",
                DeprecationWarning,
                stacklevel=2
            )
            
            # 使用模型工厂创建真正的EoMT模型
            try:
                from ..model_factory import LegacyModelFactory
                eomt_model = LegacyModelFactory.create_instance_model(
                    head_type=head_type,
                    num_classes=num_classes,
                    num_queries=num_queries,
                    frozen_backbone=frozen_backbone,
                    head_d_model=head_d_model,
                    head_num_layers=head_num_layers
                )
                
                # 复制EoMT模型的所有属性和方法到当前实例
                self.__dict__.update(eomt_model.__dict__)
                self.__class__ = eomt_model.__class__
                return
                
            except Exception as e:
                warnings.warn(
                    f"Failed to create EoMT model: {e}. "
                    "Falling back to legacy implementation with EoMTLiteHead.",
                    UserWarning
                )
                # 继续使用原有的错误实现作为fallback
        
        # backbone (frozen by default)
        self.backbone = DINOv3FrozenBackbone(
            model_name="dinov3_vitb16",
            pretrained=True,
            input_size=640,
            cache_features=True,
            extract_layers=[2,5,8,11]
        )
        # FPN
        self.fpn = create_fpn(
            fpn_type='standard',
            backbone_channels=[768,768,768,768],
            fpn_channels=256,
            num_levels=4
        )
        # Pixel decoder
        self.pixel_decoder = SimplePixelDecoder(in_channels=256, out_channels=256)
        # Instance head
        if head_type == 'mask2former':
            self.head = Mask2FormerLiteHead(num_classes=num_classes, num_queries=num_queries, d_model=head_d_model, num_layers=head_num_layers, in_channels=256)
        else:
            raise ValueError(f"Unknown head_type: {head_type}. Use 'mask2former' or switch to EoMTModel for EoMT support.")

        self.num_classes = num_classes
        self.num_queries = num_queries
        self.head_type = head_type
        self.head_d_model = head_d_model
        self.head_num_layers = head_num_layers

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.backbone.get_intermediate_features(x, layer_indices=[2,5,8,11])
        fpn_feats = self.fpn(feats)
        pixel_feats = self.pixel_decoder(fpn_feats)
        outputs = self.head(pixel_feats)
        return outputs

    def get_parameter_groups(self, base_lr: float = 1e-4) -> List[Dict]:
        return [
            { 'params': self.backbone.parameters(), 'lr': base_lr * 0.1, 'name': 'backbone' },
            { 'params': list(self.fpn.parameters()) + list(self.pixel_decoder.parameters()), 'lr': base_lr * 1.0, 'name': 'neck' },
            { 'params': self.head.parameters(), 'lr': base_lr * 1.0, 'name': 'head' }
        ]

    def get_model_info(self) -> Dict:
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            'model_name': f"DINOv3-Instance-{self.head_type}",
            'version': '0.1',
            'num_classes': self.num_classes,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'head_d_model': self.head_d_model,
            'head_num_layers': self.head_num_layers,
        }


