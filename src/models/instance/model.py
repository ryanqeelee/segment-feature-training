import torch
import torch.nn as nn
from typing import Dict, List, Optional
from pathlib import Path

from ..dinov3_frozen_backbone import DINOv3FrozenBackbone
from ..fpn import create_fpn
from .pixel_decoder import Mask2FormerPixelDecoder, SimplePixelDecoder
from .mask2former_head import Mask2FormerHead, Mask2FormerSetCriterion, HungarianMatcher
from .eomt_head import EoMTHead
from utils.security import load_config_securely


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
        head_cfg: Dict = {}
        backbone_cfg: Dict = {}
        if config_path is not None:
            try:
                config = load_config_securely(config_path)

                # Override parameters with config values including enhanced features
                model_config = config.get('model', {})
                head_config = model_config.get('head', {})
                backbone_config = model_config.get('backbone', {})

                head_cfg = head_config if isinstance(head_config, dict) else {}
                backbone_cfg = backbone_config if isinstance(backbone_config, dict) else {}

                num_classes = model_config.get('num_classes', num_classes)
                num_queries = model_config.get('num_queries', num_queries)
                head_d_model = head_cfg.get('d_model', head_d_model)
                head_num_layers = head_cfg.get('num_injection_layers', head_num_layers)

                configured_head = model_config.get('type', head_type)
                print(f"✓ Loaded instance head configuration from: {config_path}")
                print(f"  - Head type: {configured_head}")
                print(f"  - Classes: {num_classes}, Queries: {num_queries}")
                print(f"  - d_model: {head_d_model}")
                print(f"  - Head layers: {head_num_layers}")
                if backbone_cfg:
                    ft_blocks = backbone_cfg.get('finetune_last_n_blocks', 0)
                    print(
                        f"  - Backbone fine-tune blocks: {ft_blocks}"
                    )
            except Exception as e:
                print(f"⚠ Warning: Failed to load config from {config_path}: {e}")
                print("  Using default parameters instead.")
                backbone_cfg = {}

        # 兼容旧配置中的实例化命名
        if head_type.startswith('instance_'):
            head_type = head_type[len('instance_'):]

        # backbone (frozen by default)
        backbone_kwargs = {
            'model_name': backbone_cfg.get('model_name', 'dinov3_vitb16'),
            'pretrained': backbone_cfg.get('pretrained', True),
            'input_size': backbone_cfg.get('input_size', 640),
            'cache_features': backbone_cfg.get('cache_features', True),
            'extract_layers': backbone_cfg.get('extract_layers', [2, 5, 8, 11]),
            'finetune_last_n_blocks': backbone_cfg.get('finetune_last_n_blocks', 0),
            'finetune_norm': backbone_cfg.get('finetune_norm', True),
            'finetune_patch_embed': backbone_cfg.get('finetune_patch_embed', False),
        }
        if not isinstance(backbone_kwargs['extract_layers'], list):
            backbone_kwargs['extract_layers'] = list(backbone_kwargs['extract_layers'])

        self.backbone = DINOv3FrozenBackbone(**backbone_kwargs)
        
        # EoMT默认使用多层特征，mask2former使用FPN
        self.use_multilayer_direct = (head_type == 'eomt')
        
        if head_type == 'eomt' and not head_cfg:
            head_d_model = min(head_d_model, 192)
            head_cfg['mask_feature_dim'] = 88
            head_cfg['feature_norm'] = False

        if not self.use_multilayer_direct:
            # Mask2Former路径：backbone -> FPN -> pixel decoder -> head
            self.fpn = create_fpn(
                fpn_type='standard',
                backbone_channels=[768,768,768,768],
                fpn_channels=256,
                num_levels=4
            )
            self.pixel_decoder = Mask2FormerPixelDecoder(
                in_channels_list=[256, 256, 256],
                conv_dim=head_d_model,
                mask_dim=head_d_model,
                num_feature_levels=3,
            )
        else:
            # EoMT路径：backbone多层特征 -> 多层head (无FPN)
            self.fpn = None
            self.pixel_decoder = None
        
        # Instance head
        if head_type == 'mask2former':
            include_background = head_cfg.get('include_background', True)
            self.head = Mask2FormerHead(
                num_classes=num_classes,
                num_queries=num_queries,
                hidden_dim=head_d_model,
                num_transformer_layers=head_num_layers,
                include_background=include_background,
                num_feature_levels=3,
            )
            self.include_background = include_background
        elif head_type == 'eomt':
            mask_feat_dim = head_cfg.get('mask_feature_dim', max(64, head_d_model // 2))
            self.head = EoMTHead(
                backbone=self.backbone,
                num_classes=num_classes,
                num_queries=num_queries,
                d_model=head_d_model,
                mask_feature_dim=mask_feat_dim,
                num_injection_layers=head_num_layers,
                patch_size=head_cfg.get('patch_size', 16),
                use_masked_attention=head_cfg.get('use_masked_attention', True),
                injection_start_block=head_cfg.get('injection_start_block', 8),
                feature_norm=head_cfg.get('feature_norm', False),
                attn_mask_threshold=head_cfg.get('attn_mask_threshold', 0.25),
            )
        else:
            raise ValueError(f"Unknown head_type: {head_type}")

        self.num_classes = num_classes
        self.num_queries = num_queries
        self.head_type = head_type
        self.head_d_model = head_d_model
        self.head_num_layers = head_num_layers

        # EoMT模式标志
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if self.head_type == 'eomt':
            outputs = self.head(x)
        else:
            # 传统路径：FPN -> pixel decoder -> head (Mask2Former等)
            feats = self.backbone.get_intermediate_features(x, layer_indices=[2,5,8,11])
            fpn_feats = self.fpn(feats)
            pixel_feats = self.pixel_decoder(fpn_feats)
            outputs = self.head(pixel_feats)

        return outputs

    def get_loss_function(self, loss_weights: Optional[Dict[str, float]] = None):
        if self.head_type != 'mask2former':
            raise NotImplementedError('Loss function helper only available for Mask2Former head')

        if loss_weights is None:
            loss_weights = {'loss_ce': 2.0, 'loss_mask': 5.0, 'loss_dice': 5.0}
        eos_coef = float(loss_weights.get('eos_coef', 0.1))
        matcher = HungarianMatcher(
            cost_class=float(loss_weights.get('loss_ce', 2.0)),
            cost_mask=float(loss_weights.get('loss_mask', 5.0)),
            cost_dice=float(loss_weights.get('loss_dice', 5.0)),
        )
        weight_dict = {
            'loss_ce': float(loss_weights.get('loss_ce', 2.0)),
            'loss_mask': float(loss_weights.get('loss_mask', 5.0)),
            'loss_dice': float(loss_weights.get('loss_dice', 5.0)),
        }
        criterion = Mask2FormerSetCriterion(
            num_classes=self.num_classes,
            matcher=matcher,
            weight_dict=weight_dict,
            eos_coef=eos_coef,
            include_background=getattr(self, 'include_background', True),
            aux_loss=True,
        )
        if loss_weights.get('use_focal'):
            setattr(criterion, 'use_focal_loss', True)
            setattr(criterion, 'focal_alpha', float(loss_weights.get('focal_alpha', 0.25)))
            setattr(criterion, 'focal_gamma', float(loss_weights.get('focal_gamma', 2.0)))
        return criterion

    def get_parameter_groups(self, base_lr: float = 1e-4) -> List[Dict]:
        backbone_params = list(self.backbone.parameters())
        backbone_param_ids = {id(p) for p in backbone_params}
        param_groups = [
            { 'params': backbone_params, 'lr': base_lr * 0.1, 'name': 'backbone' }
        ]
        
        # 添加neck组件参数 (如果存在)
        if not self.use_multilayer_direct:
            neck_params = list(self.fpn.parameters()) + list(self.pixel_decoder.parameters())
            param_groups.append({ 'params': neck_params, 'lr': base_lr * 1.0, 'name': 'neck' })
        
        # 头部参数
        head_params = [
            p for p in self.head.parameters()
            if p.requires_grad and id(p) not in backbone_param_ids
        ]
        if head_params:
            param_groups.append({ 'params': head_params, 'lr': base_lr * 2.0, 'name': 'head' })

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
            try:
                from ...utils.security import load_config_securely  # type: ignore[attr-defined]
            except ImportError:
                from utils.security import load_config_securely

            config = load_config_securely(config_path)

            model_config = config.get('model', {})
            head_config = model_config.get('head', {})

            return cls(
                head_type=model_config.get('type', 'instance_eomt'),
                num_classes=model_config.get('num_classes', 60),
                num_queries=model_config.get('num_queries', 100),
                head_d_model=head_config.get('d_model', 256),
                head_num_layers=head_config.get('num_injection_layers', 2),
                config_path=config_path
            )
        except Exception as e:
            print(f"Error creating model from config: {e}")
            print("Falling back to default EOMT configuration...")
            return cls(head_type='eomt', num_classes=60, num_queries=100)
