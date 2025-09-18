# src/models/dinov3_frozen_backbone.py
# 冻结的 DINOv3 backbone 封装，提供查询注入与特征缓存能力
# 目标：为 EoMT 头部提供稳定的 patch/rope 信息，维持生产级推理路径
# RELEVANT FILES:src/models/instance/eomt_head.py,src/models/instance/model.py,src/training/instance_trainer.py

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
import os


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

        # 验证环境变量配置
        self._validate_environment_setup()

        # 加载预训练模型（本地权重优先，其次本地hub仓，最后远程hub）
        self._load_pretrained_model(pretrained)

        # 永久冻结所有参数
        self._freeze_permanently()

        # 设置为评估模式，永不改变
        self.eval()

        # 特征缓存
        self.feature_cache = {}
        # 标记为永久冻结，供训练策略判断
        self.is_permanently_frozen = True

        # 供EoMT使用的基础属性
        self.embed_dim = getattr(self.model, "embed_dim", 768)
        storage_tokens = getattr(self.model, "n_storage_tokens", None)
        if storage_tokens is None:
            storage_tokens = getattr(getattr(self.model, "config", object()), "num_register_tokens", 0)
        self.num_prefix_tokens = 1 + int(storage_tokens)
        self.patch_size = getattr(self.model, "patch_size", 16)

        print(f"✅ DINOv3 Frozen Backbone initialized:")
        print(f"   - Model: {model_name}")
        print(f"   - Extract layers: {extract_layers}")
        print(f"   - Input size: {input_size}")
        print(f"   - All parameters frozen permanently")

    def _validate_environment_setup(self):
        """验证环境变量配置，确保在训练机器上的正确设置"""
        # 检查本地路径
        local_paths = [
            '/data3/projects/aipos_training/models/facebook/dinov3-vitb16-pretrain-lvd1689m',  # 服务器路径
            '/Users/rui/projects/rongxun/aipos_training/models/facebook/dinov3-vitb16-pretrain-lvd1689m',  # 本地开发路径
        ]

        local_available = False
        for path in local_paths:
            if os.path.isdir(path) and os.path.isfile(os.path.join(path, 'model.safetensors')):
                local_available = True
                print(f"✅ DINOv3 local weights found: {path}")
                break

        if not local_available:
            weights_dir = os.environ.get('DINOV3_LOCAL_WEIGHTS')
            if weights_dir and os.path.isdir(weights_dir):
                print(f"✅ DINOv3 local weights from env: {weights_dir}")
                local_available = True
            else:
                print("⚠️  No local DINOv3 weights found, will attempt HuggingFace/remote loading")

        # 检查HuggingFace token
        hf_token = os.environ.get('HUGGINGFACE_TOKEN') or os.environ.get('HUGGINGFACE_ACCESS_TOKEN')
        if hf_token:
            print(f"✅ HuggingFace token configured")
        elif not local_available:
            print("⚠️  No HuggingFace token found. Set HUGGINGFACE_TOKEN for remote model access")

        # 环境变量标准化提示
        if os.environ.get('HUGGINGFACE_ACCESS_TOKEN') and not os.environ.get('HUGGINGFACE_TOKEN'):
            print("💡 Tip: Consider updating to HUGGINGFACE_TOKEN (HUGGINGFACE_ACCESS_TOKEN still supported)")

        return local_available
        
    def _load_pretrained_model(self, pretrained: bool):
        """加载预训练模型（优先本地 safetensors/Transformers，其次本地 hub，最后远程 hub）"""
        if not pretrained:
            raise ValueError("Pure Linear Probing requires pretrained weights!")

        import os

        # 1) 优先从本地 safetensors（HuggingFace 结构）加载
        # 先检查当前机器的路径
        local_paths = [
            '/data3/projects/aipos_training/models/facebook/dinov3-vitb16-pretrain-lvd1689m',  # 服务器路径
            '/Users/rui/projects/rongxun/aipos_training/models/facebook/dinov3-vitb16-pretrain-lvd1689m',  # 本地开发路径
        ]
        weights_dir = os.environ.get('DINOV3_LOCAL_WEIGHTS')
        if not weights_dir:
            # 找到第一个存在的路径
            for path in local_paths:
                if os.path.isdir(path):
                    weights_dir = path
                    break
        
        if weights_dir and os.path.isdir(weights_dir) and os.path.isfile(os.path.join(weights_dir, 'model.safetensors')):
            try:
                from transformers import AutoModel
                # 本地加载，不访问网络
                self.model = AutoModel.from_pretrained(weights_dir, local_files_only=True)
                # 使能中间层输出
                if hasattr(self.model, 'config'):
                    self.model.config.output_hidden_states = True
                self._backend = 'hf'
                print(f"✅ Loaded pretrained {self.model_name} from local HF dir: {weights_dir}")
                return
            except Exception as e:
                print(f"⚠️  Failed to load HF model from '{weights_dir}': {e}")
                # 继续尝试 hub

        # 2) 尝试本地源码仓（torch.hub，需包含 hubconf.py）
        local_repo = os.environ.get('DINOV3_LOCAL_REPO', 'models/facebook')
        if os.path.isdir(local_repo):
            # 1a) 该目录自身含 hubconf.py
            hubconf = os.path.join(local_repo, 'hubconf.py')
            candidate_paths = []
            if os.path.isfile(hubconf):
                candidate_paths.append(local_repo)
            else:
                # 1b) 扫描一级子目录，寻找含 hubconf.py 的仓库根
                try:
                    for entry in os.listdir(local_repo):
                        subdir = os.path.join(local_repo, entry)
                        if os.path.isdir(subdir) and os.path.isfile(os.path.join(subdir, 'hubconf.py')):
                            candidate_paths.append(subdir)
                    # 优先包含 dinov3 关键字的目录
                    candidate_paths.sort(key=lambda p: ('dinov3' not in p, p))
                except Exception:
                    pass

            for repo_path in candidate_paths:
                try:
                    self.model = torch.hub.load(
                        repo_path,
                        self.model_name,
                        source='local',
                        pretrained=True
                    )
                    print(f"✅ Loaded pretrained {self.model_name} from local repo: {repo_path}")
                    return
                except Exception as e:
                    print(f"⚠️  Failed to load from local repo '{repo_path}': {e}")
            # 若本地均失败，继续尝试 hub

        # 3) 尝试从 HuggingFace 加载 DINOv3
        # 标准化环境变量：优先使用HUGGINGFACE_TOKEN，向后兼容HUGGINGFACE_ACCESS_TOKEN
        hf_token = os.environ.get('HUGGINGFACE_TOKEN') or os.environ.get('HUGGINGFACE_ACCESS_TOKEN')
        if hf_token:
            try:
                from transformers import AutoModel, AutoImageProcessor
                # 使用 transformers 库加载 DINOv3-vitB16
                model_name = "facebook/dinov3-vitb16-pretrain-lvd1689m"
                self.model = AutoModel.from_pretrained(
                    model_name,
                    token=hf_token
                )
                print(f"✅ Loaded DINOv3-vitB16 from HuggingFace with token")
                self._backend = 'hf'
                return
            except Exception as e:
                print(f"⚠️  Failed to load from HuggingFace: {e}")

        # 4) 回退到 torch.hub 远程（需要外网或本地cache）
        try:
            self.model = torch.hub.load(
                'facebookresearch/dinov3',
                self.model_name,
                pretrained=True
            )
            print(f"✅ Loaded pretrained {self.model_name} from torch.hub")
            self._backend = 'hub'
        except Exception as e:
            print(f"❌ Failed to load from torch.hub: {e}")
            raise RuntimeError(f"Cannot load DINOv3 model: {e}")
    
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
            features: List[torch.Tensor] = []

            if getattr(self, '_backend', None) == 'hf':
                # Transformers 模型：使用 hidden_states 作为中间层输出
                outputs = self.model(pixel_values=x, output_hidden_states=True)
                hidden_states = outputs.hidden_states  # tuple: [embeddings, layer1, layer2, ...]
                # 选择目标层（对应transformer层索引），注意hidden_states[0]是 embeddings
                for idx in self.extract_layers:
                    # transformer 第 idx 层对应 hidden_states[idx+1]
                    hs = hidden_states[idx + 1]  # [B, N, C]
                    # 🔥 精确切片：DINOv3固定有1个CLS + 4个register tokens = 5个前缀tokens
                    # 专家建议：使用精确切片而非动态计算
                    patch_tokens = hs[:, 5:, :]  # 跳过前5个tokens (1 CLS + 4 register)
                    feat_dim = patch_tokens.size(-1)  # 768
                    patch_hw = int((patch_tokens.size(1)) ** 0.5)
                    feature_map = patch_tokens.transpose(1, 2).reshape(
                        B, feat_dim, patch_hw, patch_hw
                    )
                    features.append(feature_map)

                return features

            # hub 模型分支（原始 dinov3 实现）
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
            for i, layer in enumerate(self.model.blocks):
                x = layer(x)
                
                if i in self.extract_layers:
                    # 🔥 精确切片：DINOv3固定有1个CLS + 4个register tokens = 5个前缀tokens
                    # 专家建议：使用精确切片而非动态计算
                    tokens = x
                    patch_tokens = tokens[:, 5:, :]  # 跳过前5个tokens (1 CLS + 4 register)
                    
                    # 重塑为空间特征图
                    feat_dim = patch_tokens.size(-1)  # 768
                    patch_h = patch_w = int((patch_tokens.size(1)) ** 0.5)  # 40
                    
                    feature_map = patch_tokens.transpose(1, 2).reshape(
                        B, feat_dim, patch_h, patch_w
                    )  # [B, 768, 40, 40]
                    
                    features.append(feature_map)
            
            return features

    # ------------------------ Query Injection Support ---------------------

    def _ensure_hub_backend(self) -> None:
        if getattr(self, '_backend', None) != 'hub':
            raise NotImplementedError("Query injection currently requires torch.hub DINOv3 backbone")

    def _resize_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (self.input_size, self.input_size):
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode='bilinear', align_corners=False)
        return x

    def _prepare_tokens_with_prefix(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """Prepare tokens (cls + register + patch) before transformer blocks."""
        self._ensure_hub_backend()
        x = self._resize_input(x)
        if hasattr(self.model, 'prepare_tokens_with_masks'):
            tokens, hw = self.model.prepare_tokens_with_masks(x)
            return tokens, hw

        B = x.shape[0]
        tokens = self.model.patch_embed(x)
        pos_embed = getattr(self.model, 'pos_embed', None)
        if pos_embed is not None:
            if pos_embed.shape[1] == tokens.shape[1]:
                tokens = tokens + pos_embed
            elif pos_embed.shape[1] >= tokens.shape[1]:
                tokens = tokens + pos_embed[:, -tokens.shape[1]:, :]
        reg = getattr(self.model, 'register_tokens', None)
        if reg is not None:
            reg = reg.expand(B, -1, -1)
            tokens = torch.cat([reg, tokens], dim=1)
        cls = getattr(self.model, 'cls_token', None)
        if cls is not None:
            cls = cls.expand(B, -1, -1)
            tokens = torch.cat([cls, tokens], dim=1)
        grid = (self.input_size // self.patch_size, self.input_size // self.patch_size)
        return tokens, grid

    def prepare_tokens_with_grid(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """公开接口：返回tokens与patch网格大小。"""
        if getattr(self, '_backend', None) == 'hub':
            return self._prepare_tokens_with_prefix(x)
        # HuggingFace transformers 路径
        if getattr(self, '_backend', None) == 'hf':
            return self._prepare_tokens_hf(x)
        if hasattr(self.model, 'prepare_tokens_with_masks'):
            x_resized = self._resize_input(x)
            tokens, hw = self.model.prepare_tokens_with_masks(x_resized)
            return tokens, hw

        raise NotImplementedError("Current backbone backend does not support token preparation")

    def _prepare_tokens_hf(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """HuggingFace DINOv3 token准备：返回 [B, prefix+N, C] tokens."""
        x_resized = self._resize_input(x)
        with torch.no_grad():
            tokens = self.model.embeddings(x_resized.to(dtype=self.model.embeddings.patch_embeddings.weight.dtype))
        grid = (x_resized.shape[-2] // self.patch_size, x_resized.shape[-1] // self.patch_size)
        return tokens, grid

    def get_rope_embeddings(self, x: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """返回与prepare_tokens匹配的RoPE张量。"""
        if getattr(self, '_backend', None) == 'hf':
            x_resized = self._resize_input(x)
            cos, sin = self.model.rope_embeddings(x_resized.to(dtype=self.model.embeddings.patch_embeddings.weight.dtype))
            return cos, sin
        rope_fn = getattr(self.model, 'rope_embed', None)
        if rope_fn is not None:
            grid = self.input_size // self.patch_size
            return rope_fn(H=grid, W=grid)
        return None

    def forward_with_query_injection(self,
                                     x: torch.Tensor,
                                     query_embed: torch.Tensor,
                                     start_block: int,
                                     num_blocks: int,
                                     mask_strength: float = 1.0
                                     ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Run DINOv3 blocks with query injection.

        Args:
            x: input image [B,3,H,W]
            query_embed: [num_queries, embed_dim]
            start_block: index to start injection (e.g., 8)
            num_blocks: number of blocks to inject (e.g., 2)
            mask_strength: scaling for query tokens (annealing)
        Returns:
            query_states: list of query tensors per injected block [B,Q,C]
            patch_tokens: list of patch tokens per injected block [B,L,C]
        """
        self._ensure_hub_backend()
        tokens, hw = self._prepare_tokens_with_prefix(x)
        tokens = tokens.detach()  # [B, prefix+L, C]
        B, total_tokens, embed_dim = tokens.shape
        queries = query_embed.unsqueeze(0).expand(B, -1, -1) * float(mask_strength)

        query_states: List[torch.Tensor] = []
        patch_states: List[torch.Tensor] = []

        prefix_len = 0
        if getattr(self.model, 'cls_token', None) is not None:
            prefix_len += 1
        reg_tokens = getattr(self.model, 'register_tokens', None)
        if reg_tokens is not None:
            prefix_len += reg_tokens.shape[1]
        for idx, block in enumerate(self.model.blocks):
            if idx < start_block:
                tokens = block(tokens)
            else:
                if len(query_states) >= num_blocks:
                    tokens = block(tokens)
                    continue
                tok_len = tokens.size(1)
                combined = torch.cat([tokens, queries], dim=1)
                combined = block(combined)
                tokens = combined[:, :tok_len, :]
                queries = combined[:, tok_len:, :]
                query_states.append(queries)
                patch_states.append(tokens[:, prefix_len:, :])

        return query_states, patch_states
    def get_intermediate_features(self, x: torch.Tensor, layer_indices: Optional[List[int]] = None) -> List[torch.Tensor]:
        """与 segmentation_model 期望的接口对齐，返回多层特征图列表。

        Args:
            x: 输入图像 [B,3,H,W]
            layer_indices: 需要提取的 transformer 层索引（如 [3,6,9,11]）
        Returns:
            List[Tensor]: 多尺度特征，每个为 [B,768,h,w]
        """
        B, C, H, W = x.shape
        if H != self.input_size or W != self.input_size:
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode='bilinear', align_corners=False)
        indices = layer_indices if layer_indices is not None else self.extract_layers

        with torch.no_grad():
            features: List[torch.Tensor] = []

            if getattr(self, '_backend', None) == 'hf':
                outputs = self.model(pixel_values=x, output_hidden_states=True)
                hidden_states = outputs.hidden_states
                for idx in indices:
                    hs = hidden_states[idx + 1]  # [B, N, C]
                    N = hs.size(1)
                    expected_patches = (self.input_size // 16) * (self.input_size // 16)
                    reg_tokens = max(N - 1 - expected_patches, 0)
                    start = 1 + reg_tokens
                    patch_tokens = hs[:, start:, :]
                    feat_dim = patch_tokens.size(-1)
                    patch_hw = int((patch_tokens.size(1)) ** 0.5)
                    feature_map = patch_tokens.transpose(1, 2).reshape(B, feat_dim, patch_hw, patch_hw)
                    features.append(feature_map)
                return features

            # hub 分支
            x_tokens = self.model.patch_embed(x)
            if hasattr(self.model, 'pos_embed'):
                x_tokens = x_tokens + self.model.pos_embed
            if hasattr(self.model, 'cls_token'):
                cls_tokens = self.model.cls_token.expand(B, -1, -1)
                x_tokens = torch.cat((cls_tokens, x_tokens), dim=1)

            for i, layer in enumerate(self.model.blocks):
                x_tokens = layer(x_tokens)
                if i in indices:
                    N = x_tokens.size(1)
                    expected_patches = (self.input_size // 16) * (self.input_size // 16)
                    if hasattr(self.model, 'cls_token'):
                        reg_tokens = max(N - 1 - expected_patches, 0)
                        start = 1 + reg_tokens
                        patch_tokens = x_tokens[:, start:, :]
                    else:
                        patch_tokens = x_tokens[:, -expected_patches:, :]
                    feat_dim = patch_tokens.size(-1)
                    patch_h = patch_w = int((patch_tokens.size(1)) ** 0.5)
                    feature_map = patch_tokens.transpose(1, 2).reshape(B, feat_dim, patch_h, patch_w)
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

    def get_transformer_blocks(self) -> List[nn.Module]:
        """返回Transformer block 列表，兼容HF与torch.hub实现。"""
        if hasattr(self.model, 'blocks'):
            return list(self.model.blocks)
        if hasattr(self.model, 'layer'):
            return list(self.model.layer)
        raise NotImplementedError("Unsupported DINOv3 implementation: no blocks/layer attribute")
    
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
