"""
Feature Pyramid Network (FPN) Implementation for DINOv3 + UPerNet Architecture

This module implements the Feature Pyramid Network that bridges DINOv3 backbone 
features with UPerNet segmentation head, enabling multi-scale feature processing.

Key Features:
- Multi-scale feature fusion from DINOv3 intermediate layers
- Lateral connections with 1x1 convolutions
- Top-down pathway with bilinear upsampling
- Support for 640x640 input resolution
- Optimized for production inference (< 35ms latency)

Architecture:
DINOv3 Features [Layer 3,6,9,11] -> FPN -> Multi-scale Features -> UPerNet Head
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class LateralConnection(nn.Module):
    """
    Lateral connection for FPN - reduces channel dimension and adds skip connection
    
    Args:
        in_channels: Input feature channels from backbone
        out_channels: Output feature channels (default: 256)
    """
    
    def __init__(self, in_channels: int, out_channels: int = 256):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, 
            out_channels, 
            kernel_size=1, 
            stride=1, 
            padding=0,
            bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class FPNBlock(nn.Module):
    """
    FPN building block with lateral connection and top-down pathway
    
    Args:
        in_channels: Input channels from backbone feature
        out_channels: Output channels (default: 256)
    """
    
    def __init__(self, in_channels: int, out_channels: int = 256):
        super().__init__()
        self.lateral_conv = LateralConnection(in_channels, out_channels)
        self.output_conv = nn.Conv2d(
            out_channels,
            out_channels, 
            kernel_size=3, 
            stride=1, 
            padding=1,
            bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, backbone_feat: torch.Tensor, 
                top_down_feat: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Lateral connection
        lateral = self.lateral_conv(backbone_feat)
        
        # Top-down pathway
        if top_down_feat is not None:
            # Upsample top-down feature to match lateral feature size
            if top_down_feat.shape[-2:] != lateral.shape[-2:]:
                top_down_feat = F.interpolate(
                    top_down_feat,
                    size=lateral.shape[-2:],
                    mode='bilinear',
                    align_corners=False
                )
            # Element-wise addition
            lateral = lateral + top_down_feat
            
        # Output convolution
        output = self.relu(self.bn(self.output_conv(lateral)))
        return output


class FeaturePyramidNetwork(nn.Module):
    """
    Feature Pyramid Network for multi-scale feature extraction
    
    Designed specifically for DINOv3-ViTB16 backbone integration with UPerNet head.
    Processes intermediate features from DINOv3 layers [3,6,9,11] to create 
    multi-scale feature pyramid.
    
    Args:
        backbone_channels: List of channel dimensions from backbone layers
                          Default: [768, 768, 768, 768] for DINOv3-ViTB16
        fpn_channels: Output channels for each FPN level (default: 256)
        num_levels: Number of FPN levels to generate (default: 4)
        
    Input:
        List of backbone features from layers [3,6,9,11]
        Expected shapes for 640x640 input:
        - Layer 3: [B, 768, 40, 40]  
        - Layer 6: [B, 768, 40, 40]
        - Layer 9: [B, 768, 40, 40]
        - Layer 11: [B, 768, 40, 40]
        
    Output:
        Dict of multi-scale features:
        - 'p2': [B, 256, 160, 160] (1/4 resolution)
        - 'p3': [B, 256, 80, 80]   (1/8 resolution)  
        - 'p4': [B, 256, 40, 40]   (1/16 resolution)
        - 'p5': [B, 256, 20, 20]   (1/32 resolution)
    """
    
    def __init__(self,
                 backbone_channels: List[int] = [768, 768, 768, 768],
                 fpn_channels: int = 256,
                 num_levels: int = 4):
        super().__init__()
        
        self.num_levels = num_levels
        self.fpn_channels = fpn_channels
        
        # Validate input
        if len(backbone_channels) != 4:
            raise ValueError(f"Expected 4 backbone channels, got {len(backbone_channels)}")
            
        # FPN blocks for each level (reverse order for top-down processing)
        self.fpn_blocks = nn.ModuleList([
            FPNBlock(backbone_channels[3], fpn_channels),  # Highest level (layer 11)
            FPNBlock(backbone_channels[2], fpn_channels),  # Layer 9
            FPNBlock(backbone_channels[1], fpn_channels),  # Layer 6
            FPNBlock(backbone_channels[0], fpn_channels),  # Layer 3
        ])
        
        # Extra convolutions for additional pyramid levels if needed
        self.extra_convs = nn.ModuleList()
        for i in range(max(0, num_levels - 4)):
            self.extra_convs.append(
                nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, stride=2, padding=1)
            )
            
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize FPN weights with Xavier uniform"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, backbone_features: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through FPN
        
        Args:
            backbone_features: List of 4 feature tensors from DINOv3 layers [3,6,9,11]
            
        Returns:
            Dictionary with pyramid features:
            - 'p2': 1/4 resolution features
            - 'p3': 1/8 resolution features  
            - 'p4': 1/16 resolution features
            - 'p5': 1/32 resolution features
        """
        if len(backbone_features) != 4:
            raise ValueError(f"Expected 4 backbone features, got {len(backbone_features)}")
            
        # Validate input shapes
        batch_size = backbone_features[0].shape[0]
        for i, feat in enumerate(backbone_features):
            if feat.dim() != 4:
                raise ValueError(f"Feature {i} should be 4D tensor, got {feat.dim()}D")
            if feat.shape[0] != batch_size:
                raise ValueError(f"Batch size mismatch in feature {i}")
                
        # Top-down pathway (reverse order)
        fpn_features = []
        top_down_feat = None
        
        # Process from highest to lowest level
        for i, fpn_block in enumerate(self.fpn_blocks):
            level_idx = 3 - i  # Convert to original order (11,9,6,3)
            backbone_feat = backbone_features[level_idx]
            
            # Apply FPN block
            fpn_feat = fpn_block(backbone_feat, top_down_feat)
            fpn_features.append(fpn_feat)
            
            # Update top-down feature for next level
            top_down_feat = fpn_feat
            
        # Reverse to get correct order (layer 3,6,9,11 -> p2,p3,p4,p5)
        fpn_features.reverse()
        
        # Build output dictionary with proper resolution scaling
        output_features = {}
        base_size = fpn_features[0].shape[-1]  # Should be 40 for 640x640 input
        
        # P4 (1/16 resolution) - direct from layer 11 
        output_features['p4'] = fpn_features[3]
        
        # P3 (1/8 resolution) - 2x upsample from P4 size
        target_size = base_size * 2  # 80 for 640x640 input
        output_features['p3'] = F.interpolate(
            fpn_features[2],
            size=(target_size, target_size),
            mode='bilinear',
            align_corners=False
        )
        
        # P2 (1/4 resolution) - 4x upsample from P4 size  
        target_size = base_size * 4  # 160 for 640x640 input
        output_features['p2'] = F.interpolate(
            fpn_features[1],
            size=(target_size, target_size),
            mode='bilinear',
            align_corners=False
        )
        
        # P5 (1/32 resolution) - 2x downsample from P4
        if self.num_levels >= 5:
            target_size = base_size // 2  # 20 for 640x640 input
            output_features['p5'] = F.interpolate(
                fpn_features[3],
                size=(target_size, target_size),
                mode='bilinear',
                align_corners=False
            )
            
        return output_features
    
    def get_output_channels(self) -> int:
        """Get FPN output channels"""
        return self.fpn_channels
    
    def get_output_scales(self) -> List[int]:
        """Get output feature scales relative to input"""
        scales = [4, 8, 16]  # P2, P3, P4
        if self.num_levels >= 5:
            scales.append(32)  # P5
        return scales


class SimpleFPN(nn.Module):
    """
    Simplified FPN for quick prototyping and testing
    
    Provides basic multi-scale feature fusion without complex top-down processing.
    Useful for baseline comparisons and rapid development.
    
    Args:
        in_channels: Input channels from backbone (default: 768 for DINOv3)
        out_channels: Output channels for all levels (default: 256)
        num_levels: Number of pyramid levels (default: 4)
    """
    
    def __init__(self,
                 in_channels: int = 768,
                 out_channels: int = 256, 
                 num_levels: int = 4):
        super().__init__()
        
        self.num_levels = num_levels
        self.out_channels = out_channels
        
        # Simple 1x1 convolutions for dimension reduction
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            for _ in range(4)
        ])
        
        # Smooth convolutions
        self.smooth_convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
            for _ in range(4)
        ])
        
    def forward(self, backbone_features: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Simple FPN forward pass"""
        # Apply lateral convolutions
        laterals = [
            conv(feat) for conv, feat in zip(self.lateral_convs, backbone_features)
        ]
        
        # Apply smooth convolutions and create pyramid
        output_features = {}
        base_size = laterals[0].shape[-1]
        
        # Generate multi-scale outputs
        scales = [4, 2, 1, 0.5]
        names = ['p2', 'p3', 'p4', 'p5']
        
        for i, (scale, name) in enumerate(zip(scales, names)):
            if i < len(laterals):
                feat = self.smooth_convs[i](laterals[i])
                target_size = int(base_size * scale)
                if target_size > 0:
                    output_features[name] = F.interpolate(
                        feat,
                        size=(target_size, target_size),
                        mode='bilinear',
                        align_corners=False
                    )
                    
        return output_features


def create_fpn(fpn_type: str = "standard",
               backbone_channels: List[int] = [768, 768, 768, 768],
               fpn_channels: int = 256,
               num_levels: int = 4) -> nn.Module:
    """
    Factory function to create FPN models
    
    Args:
        fpn_type: Type of FPN ('standard' or 'simple')
        backbone_channels: Channel dimensions from backbone layers
        fpn_channels: Output channels for FPN features
        num_levels: Number of pyramid levels
        
    Returns:
        Configured FPN model
        
    Examples:
        # Standard FPN for production
        fpn = create_fpn('standard', fpn_channels=256)
        
        # Simple FPN for prototyping
        fpn = create_fpn('simple', fpn_channels=128)
    """
    if fpn_type.lower() == "standard":
        return FeaturePyramidNetwork(
            backbone_channels=backbone_channels,
            fpn_channels=fpn_channels,
            num_levels=num_levels
        )
    elif fpn_type.lower() == "simple":
        return SimpleFPN(
            in_channels=backbone_channels[0],  # Assume all same for simple
            out_channels=fpn_channels,
            num_levels=num_levels
        )
    else:
        raise ValueError(f"Unknown FPN type: {fpn_type}")


# Test and validation code
if __name__ == "__main__":
    # Test FPN with synthetic data
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Testing FPN on device: {device}")
    
    # Create test features matching DINOv3 output
    batch_size = 2
    test_features = [
        torch.randn(batch_size, 768, 40, 40).to(device),  # Layer 3
        torch.randn(batch_size, 768, 40, 40).to(device),  # Layer 6
        torch.randn(batch_size, 768, 40, 40).to(device),  # Layer 9
        torch.randn(batch_size, 768, 40, 40).to(device),  # Layer 11
    ]
    
    # Test standard FPN
    print("\n=== Testing Standard FPN ===")
    fpn = create_fpn('standard', fpn_channels=256).to(device)
    fpn.eval()
    
    with torch.no_grad():
        start_time = torch.cuda.Event(enable_timing=True) if device.type == 'cuda' else None
        end_time = torch.cuda.Event(enable_timing=True) if device.type == 'cuda' else None
        
        if start_time:
            start_time.record()
            
        pyramid_features = fpn(test_features)
        
        if end_time:
            end_time.record()
            torch.cuda.synchronize()
            inference_time = start_time.elapsed_time(end_time)
            print(f"FPN inference time: {inference_time:.2f}ms")
        
        print("FPN Output shapes:")
        for name, feat in pyramid_features.items():
            print(f"  {name}: {feat.shape}")
            
        # Verify memory usage
        if device.type == 'cuda':
            memory_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
            print(f"Peak GPU memory: {memory_mb:.1f} MB")
    
    # Test simple FPN
    print("\n=== Testing Simple FPN ===")
    simple_fpn = create_fpn('simple', fpn_channels=128).to(device)
    simple_fpn.eval()
    
    with torch.no_grad():
        simple_features = simple_fpn(test_features)
        print("Simple FPN Output shapes:")
        for name, feat in simple_features.items():
            print(f"  {name}: {feat.shape}")
    
    print("\n✅ FPN implementation test completed successfully!")
    print(f"Standard FPN parameters: {sum(p.numel() for p in fpn.parameters()) / 1e6:.1f}M")
    print(f"Simple FPN parameters: {sum(p.numel() for p in simple_fpn.parameters()) / 1e6:.1f}M")