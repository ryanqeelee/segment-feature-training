"""
DINOv3 Frozen Backbone Implementation for Pure Linear Probing

专门为方案B激进改进设计的DINOv3 backbone，完全按照官方最佳实践：
- 永远冻结，不支持解冻
- 专注于高质量特征提取
- 优化内存和计算效率
- 多尺度特征输出
- Patch一致性保护
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Union, Tuple
import warnings


class DINOv3FrozenBackbone(nn.Module):
    """
    DINOv3 Frozen Backbone for Pure Linear Probing
    
    核心设计原则：
    1. 永远冻结，保护预训练特征质量
    2. 高效特征提取，不支持梯度计算
    3. 多尺度输出，支持FPN集成
    4. 内存优化，仅保留推理路径
    """
    
    def __init__(
        self,
        model_name: str = "dinov3_vitb16",
        pretrained: bool = True,
        extract_layers: List[int] = [2, 5, 8, 11],  # 最后4层
        input_size: int = 640,
        cache_features: bool = True,  # 缓存特征提升效率
        device: Optional[torch.device] = None
    ):
        super().__init__()
        
        self.model_name = model_name
        self.extract_layers = extract_layers
        self.input_size = input_size
        self.cache_features = cache_features
        
        # 加载预训练模型
        self._load_pretrained_model(pretrained)
        
        # 永久冻结所有参数
        self._freeze_permanently()
        
        # 设置为评估模式，永不改变
        self.eval()
        
        # 特征缓存
        self.feature_cache = {}
        
        print(f"✅ DINOv3 Frozen Backbone initialized:")
        print(f"   - Model: {model_name}")
        print(f"   - Extract layers: {extract_layers}")
        print(f"   - Input size: {input_size}")
        print(f"   - All parameters frozen permanently")
        
    def _load_pretrained_model(self, pretrained: bool):
        """加载预训练模型"""
        if pretrained:
            try:
                # 使用torch.hub加载DINOv3
                self.model = torch.hub.load(
                    'facebookresearch/dinov3', 
                    self.model_name,
                    pretrained=True
                )
                print(f"✅ Loaded pretrained {self.model_name} from torch.hub")
            except Exception as e:
                print(f"❌ Failed to load from torch.hub: {e}")
                raise RuntimeError(f"Cannot load DINOv3 model: {e}")
        else:
            raise ValueError("Pure Linear Probing requires pretrained weights!")
    
    def _freeze_permanently(self):
        """永久冻结所有参数，不可逆转"""
        for param in self.model.parameters():
            param.requires_grad = False
        
        # 移除所有优化器相关的状态
        for module in self.model.modules():
            if hasattr(module, 'training'):
                module.training = False
                
        print("🔒 All parameters permanently frozen for Linear Probing")
    
    def train(self, mode: bool = True):
        """覆写train方法，永远保持eval模式"""
        if mode:
            warnings.warn(
                "DINOv3FrozenBackbone is designed for Linear Probing and "
                "should always remain in eval mode. Ignoring train() call.",
                UserWarning
            )
        return self  # 永远保持eval模式
    
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        前向传播，提取多层特征用于FPN
        
        Args:
            x: [B, 3, H, W] 输入图像
            
        Returns:
            List of [B, 768, H//16, W//16] 特征图
        """
        B, C, H, W = x.shape
        
        # 验证输入尺寸
        if H != self.input_size or W != self.input_size:
            x = F.interpolate(x, size=(self.input_size, self.input_size), 
                            mode='bilinear', align_corners=False)
        
        # 使用no_grad确保不计算梯度，提升效率
        with torch.no_grad():
            # 获取patch embeddings
            x = self.model.patch_embed(x)  # [B, N, 768] where N = (H//16)*(W//16)
            
            # 添加位置编码
            if hasattr(self.model, 'pos_embed'):
                x = x + self.model.pos_embed
            
            # 如果有cls token，添加它
            if hasattr(self.model, 'cls_token'):
                cls_tokens = self.model.cls_token.expand(B, -1, -1)
                x = torch.cat((cls_tokens, x), dim=1)
            
            # 逐层提取特征
            features = []
            for i, layer in enumerate(self.model.blocks):
                x = layer(x)
                
                if i in self.extract_layers:
                    # 移除cls token，只保留patch tokens
                    if hasattr(self.model, 'cls_token'):
                        patch_tokens = x[:, 1:, :]  # 移除第一个cls token
                    else:
                        patch_tokens = x
                    
                    # 重塑为空间特征图
                    feat_dim = patch_tokens.size(-1)  # 768
                    patch_h = patch_w = int((patch_tokens.size(1)) ** 0.5)  # 40
                    
                    feature_map = patch_tokens.transpose(1, 2).reshape(
                        B, feat_dim, patch_h, patch_w
                    )  # [B, 768, 40, 40]
                    
                    features.append(feature_map)
            
            return features
    
    def get_feature_dimensions(self) -> Dict[str, int]:
        """获取特征维度信息"""
        return {
            'num_layers': len(self.extract_layers),
            'feature_dim': 768,
            'spatial_size': self.input_size // 16,  # 40 for 640
            'total_patches': (self.input_size // 16) ** 2  # 1600 for 640
        }
    
    def get_model_info(self) -> Dict[str, Union[str, int, float]]:
        """获取模型信息"""
        total_params = sum(p.numel() for p in self.model.parameters())
        
        return {
            'model_name': f'{self.model_name}_frozen',
            'architecture': 'DINOv3-ViTB16 (Frozen for Linear Probing)',
            'total_parameters': total_params,
            'trainable_parameters': 0,  # 全部冻结
            'input_size': self.input_size,
            'feature_dimensions': 768,
            'extract_layers': self.extract_layers,
            'training_strategy': 'Pure Linear Probing'
        }
    
    def enable_cache(self):
        """启用特征缓存"""
        self.cache_features = True
        
    def disable_cache(self):
        """禁用特征缓存"""
        self.cache_features = False
        self.feature_cache.clear()
    
    def clear_cache(self):
        """清空特征缓存"""
        self.feature_cache.clear()


def create_frozen_dinov3_backbone(
    model_name: str = "dinov3_vitb16",
    pretrained: bool = True,
    input_size: int = 640,
    extract_layers: List[int] = None,
    **kwargs
) -> DINOv3FrozenBackbone:
    """
    创建冻结的DINOv3 backbone (工厂函数)
    
    Args:
        model_name: DINOv3模型名称
        pretrained: 是否使用预训练权重 (必须为True)
        input_size: 输入图像尺寸
        extract_layers: 提取特征的层数
        
    Returns:
        冻结的DINOv3 backbone实例
    """
    if extract_layers is None:
        extract_layers = [2, 5, 8, 11]  # 最后4层
    
    if not pretrained:
        raise ValueError("Pure Linear Probing requires pretrained weights!")
    
    return DINOv3FrozenBackbone(
        model_name=model_name,
        pretrained=pretrained,
        extract_layers=extract_layers,
        input_size=input_size,
        **kwargs
    )


# 测试函数
if __name__ == "__main__":
    print("Testing DINOv3 Frozen Backbone...")
    
    # 创建模型
    backbone = create_frozen_dinov3_backbone()
    
    # 测试前向传播
    x = torch.randn(2, 3, 640, 640)
    features = backbone(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Number of feature levels: {len(features)}")
    for i, feat in enumerate(features):
        print(f"Feature {i}: {feat.shape}")
    
    # 打印模型信息
    info = backbone.get_model_info()
    for k, v in info.items():
        print(f"{k}: {v}")
    
    print("✅ DINOv3 Frozen Backbone test completed!")