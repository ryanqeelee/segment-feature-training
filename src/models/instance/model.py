import torch
import torch.nn as nn
from typing import Dict, List, Optional
from pathlib import Path

from ..dinov3_frozen_backbone import DINOv3FrozenBackbone
from ..fpn import create_fpn
from .pixel_decoder import SimplePixelDecoder
from .mask2former_head import Mask2FormerLiteHead
from .eomt_head import EoMTHead
from .eomt_head import EoMTWrapper


class InstanceSegModel(nn.Module):
    def __init__(self,
                 head_type: str = 'mask2former',
                 num_classes: int = 60,
                 num_queries: int = 100,
                 frozen_backbone: bool = True,
                 head_d_model: int = 384,  # Fixed: match config default
                 head_num_layers: int = 3,
                 config_path: Optional[str] = None):  # Fix: Add config path parameter
        super().__init__()

        # Fix: Load configuration if path provided using existing secure loader
        if config_path is not None:
            try:
                from ...utils.security import load_config_securely
                config = load_config_securely(config_path)

                # Override parameters with config values including enhanced features
                model_config = config.get('model', {})
                head_config = model_config.get('head', {})

                num_classes = model_config.get('num_classes', num_classes)
                num_queries = model_config.get('num_queries', num_queries)
                head_d_model = head_config.get('d_model', head_d_model)
                head_num_layers = head_config.get('num_injection_layers', head_num_layers)

                # Extract feature dimensions to match Mask2Former
                mask_feature_dim = head_config.get('mask_feature_dim', None)
                if mask_feature_dim:
                    head_num_layers = {
                        'num_injection_layers': head_num_layers if isinstance(head_num_layers, int) else head_num_layers,
                        'mask_feature_dim': mask_feature_dim
                    }

                print(f"✓ Loaded EOMT configuration securely from: {config_path}")
                print(f"  - Classes: {num_classes}, Queries: {num_queries}")
                print(f"  - d_model: {head_d_model} (Mask2Former compatible)")
                print(f"  - Injection layers: {head_num_layers}")
                if mask_feature_dim:
                    print(f"  - Mask feature dim: {mask_feature_dim} (Mask2Former compatible)")
            except Exception as e:
                print(f"⚠ Warning: Failed to load config from {config_path}: {e}")
                print("  Using default parameters instead.")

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
            # ✨ 使用真正的EoMT实现
            print("🎯 创建真正的EoMT模型...")

            # 处理head配置参数
            if isinstance(head_num_layers, dict):
                num_blocks = head_num_layers.get('num_injection_layers', 4)
            elif isinstance(head_num_layers, int):
                num_blocks = max(1, min(6, head_num_layers))
            else:
                num_blocks = 4  # 默认最后4层

            # 🚀 创建真正的EoMTWrapper
            self.head = EoMTWrapper(
                backbone=self.backbone,  # 直接传递backbone避免递归
                num_classes=num_classes,
                num_queries=min(1000, max(1, num_queries)),
                num_blocks=num_blocks,
                masked_attn_enabled=False  # 专家建议：初次训练时关闭，确保基础模型稳定收敛
            )

            # 设置为EoMT模式
            self.use_eomt_wrapper = True
        else:
            raise ValueError(f"Unknown head_type: {head_type}")

        self.num_classes = num_classes
        self.num_queries = num_queries
        self.head_type = head_type
        self.head_d_model = head_d_model
        self.head_num_layers = head_num_layers

        # EoMT模式标志
        self.use_eomt_wrapper = getattr(self, 'use_eomt_wrapper', False)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if self.use_eomt_wrapper:
            # 🔥 真正的EoMT路径：EoMTWrapper直接处理原始图像
            # EoMTWrapper内部劫持DINOv3的forward过程 - Class-Agnostic版本
            mask_logits_per_layer, objectness_logits_per_layer = self.head(x)

            # 包装成标准输出格式以兼容训练流程 - 使用objectness
            outputs = {
                'mask_logits': mask_logits_per_layer,
                'objectness_logits': objectness_logits_per_layer  # 替代class_logits
            }
        elif self.use_multilayer_direct and self.head_type == 'eomt':
            # 传统EoMT路径（已弃用，保留以防需要）
            feats = self.backbone.get_intermediate_features(x, layer_indices=[2,5,8,11])
            highest_layer_features = feats[-1]  # Layer 11: [B, 768, H, W]
            outputs = self.head(highest_layer_features)
        else:
            # 传统路径：FPN -> pixel decoder -> head (Mask2Former等)
            feats = self.backbone.get_intermediate_features(x, layer_indices=[2,5,8,11])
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

    @classmethod
    def from_config(cls, config_path: str = "configs/instance_eomt.yml"):
        """Factory method to create InstanceSegModel from configuration file.

        Args:
            config_path: Path to YAML configuration file

        Returns:
            Configured InstanceSegModel instance
        """
        try:
            from ...utils.security import load_config_securely
            config = load_config_securely(config_path)

            model_config = config.get('model', {})
            head_config = model_config.get('head', {})

            # Add default values for EOMT parameters if missing - Match Mask2Former
            head_config.setdefault('d_model', 384)  # Match Mask2Former
            head_config.setdefault('num_injection_layers', 2)
            head_config.setdefault('mask_feature_dim', 384)  # Match Mask2Former features

            # Prepare enhanced head configuration
            head_layers_config = {
                'num_injection_layers': head_config.get('num_injection_layers', 2),
                'mask_feature_dim': head_config.get('mask_feature_dim', 128)
            }

            return cls(
                head_type=model_config.get('type', 'instance_eomt'),
                num_classes=model_config.get('num_classes', 60),
                num_queries=model_config.get('num_queries', 100),
                head_d_model=head_config.get('d_model', 384),  # Match Mask2Former
                head_num_layers=head_layers_config,
                config_path=config_path
            )
        except Exception as e:
            print(f"Error creating model from config: {e}")
            print("Falling back to default EOMT configuration...")
            return cls(head_type='eomt', num_classes=60, num_queries=100)


