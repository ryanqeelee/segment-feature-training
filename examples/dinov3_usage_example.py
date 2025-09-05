"""
DINOv3-ViTB16 Backbone Usage Examples

This script demonstrates various usage patterns for the DINOv3-ViTB16 backbone
in different computer vision scenarios including:

1. Basic feature extraction
2. Multi-scale feature pyramid
3. Transfer learning workflows
4. Memory optimization techniques
5. Integration with downstream tasks

Requirements:
- torch >= 1.11.0
- torchvision >= 0.12.0
- Internet connection (for downloading pretrained weights)

Author: ModelKit Team
Version: 0.1.0
"""

import sys
import os
import time
import logging
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import torchvision.transforms as transforms

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.dinov3_backbone import (
    DINOv3ViTB16Backbone,
    create_dinov3_vitb16_backbone
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FeaturePyramidNetwork(nn.Module):
    """
    Example implementation of a Feature Pyramid Network using DINOv3 backbone.
    
    This demonstrates how to build multi-scale features for object detection
    or segmentation tasks.
    """
    
    def __init__(self, feature_dim: int = 768, fpn_dim: int = 256):
        super().__init__()
        
        self.backbone = create_dinov3_vitb16_backbone(
            pretrained=True,
            freeze_backbone=True,
            input_size=640
        )
        
        # Lateral connections for FPN
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(feature_dim, fpn_dim, 1) for _ in range(4)
        ])
        
        # Output convolutions for FPN
        self.fpn_convs = nn.ModuleList([
            nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1) for _ in range(4)
        ])
        
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Forward pass through FPN.
        
        Args:
            x: Input tensor [B, 3, 640, 640]
            
        Returns:
            List of feature maps at different scales
        """
        # Extract multi-scale features from DINOv3
        backbone_features = self.backbone.get_features(
            x, layer_indices=[3, 6, 9, 11]
        )
        
        # Apply lateral connections
        lateral_features = []
        for feat, lateral_conv in zip(backbone_features, self.lateral_convs):
            lateral_features.append(lateral_conv(feat))
        
        # Top-down pathway
        fpn_features = []
        prev_feat = None
        
        for i in range(len(lateral_features) - 1, -1, -1):
            if prev_feat is not None:
                # Upsample and add
                upsampled = F.interpolate(
                    prev_feat, 
                    size=lateral_features[i].shape[-2:],
                    mode='bilinear',
                    align_corners=False
                )
                feat = lateral_features[i] + upsampled
            else:
                feat = lateral_features[i]
            
            # Apply output convolution
            feat = self.fpn_convs[i](feat)
            fpn_features.insert(0, feat)
            prev_feat = feat
        
        return fpn_features


class ClassificationHead(nn.Module):
    """
    Example classification head for transfer learning scenarios.
    """
    
    def __init__(self, num_classes: int = 1000, feature_dim: int = 768):
        super().__init__()
        
        self.backbone = create_dinov3_vitb16_backbone(
            pretrained=True,
            freeze_backbone=True,
            input_size=640
        )
        
        # Global average pooling + classifier
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for classification."""
        # Extract features
        features = self.backbone(x)  # [B, 768, 40, 40]
        
        # Global pooling
        pooled = self.global_pool(features).flatten(1)  # [B, 768]
        
        # Classification
        logits = self.classifier(pooled)  # [B, num_classes]
        
        return logits


def example_1_basic_feature_extraction():
    """
    Example 1: Basic feature extraction from images.
    
    This demonstrates the simplest use case - extracting dense features
    from high-resolution images for downstream processing.
    """
    print("=== Example 1: Basic Feature Extraction ===")
    
    # Create backbone
    backbone = create_dinov3_vitb16_backbone(
        pretrained=True,
        freeze_backbone=True,
        input_size=640
    )
    
    # Move to GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    backbone = backbone.to(device)
    backbone.eval()
    
    print(f"Model device: {device}")
    print(f"Model info: {backbone}")
    
    # Create sample images
    batch_size = 2
    images = torch.randn(batch_size, 3, 640, 640, device=device)
    print(f"Input shape: {images.shape}")
    
    # Extract features
    with torch.no_grad():
        start_time = time.time()
        features = backbone(images)
        inference_time = time.time() - start_time
    
    print(f"Output shape: {features.shape}")
    print(f"Inference time: {inference_time:.3f}s")
    print(f"Memory usage: {torch.cuda.max_memory_allocated() / 1e9:.2f}GB" if torch.cuda.is_available() else "CPU mode")
    
    # Analyze features
    print(f"Feature statistics:")
    print(f"  Mean: {features.mean().item():.6f}")
    print(f"  Std: {features.std().item():.6f}")
    print(f"  Min: {features.min().item():.6f}")
    print(f"  Max: {features.max().item():.6f}")
    
    print()
    return features


def example_2_multi_scale_features():
    """
    Example 2: Multi-scale feature extraction.
    
    This demonstrates how to extract features from multiple layers
    to build feature pyramids for object detection or segmentation.
    """
    print("=== Example 2: Multi-scale Feature Extraction ===")
    
    # Create backbone
    backbone = create_dinov3_vitb16_backbone(
        pretrained=True,
        freeze_backbone=True,
        input_size=640
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    backbone = backbone.to(device)
    backbone.eval()
    
    # Create sample images
    images = torch.randn(1, 3, 640, 640, device=device)
    
    # Extract multi-scale features
    layer_indices = [2, 5, 8, 11]  # Early, mid, and late features
    
    with torch.no_grad():
        start_time = time.time()
        multi_features = backbone.get_features(images, layer_indices=layer_indices)
        inference_time = time.time() - start_time
    
    print(f"Extracted features from {len(multi_features)} layers")
    print(f"Inference time: {inference_time:.3f}s")
    
    for i, (layer_idx, features) in enumerate(zip(layer_indices, multi_features)):
        print(f"Layer {layer_idx}: {features.shape}")
        print(f"  Feature diversity (std): {features.std().item():.6f}")
        
        # Compute spatial activation patterns
        spatial_mean = features.mean(dim=1, keepdim=True)  # [1, 1, 40, 40]
        activation_strength = spatial_mean.max().item() - spatial_mean.min().item()
        print(f"  Spatial activation range: {activation_strength:.6f}")
    
    print()
    return multi_features


def example_3_transfer_learning_workflow():
    """
    Example 3: Transfer learning workflow.
    
    This demonstrates a complete transfer learning setup with:
    - Frozen backbone feature extraction
    - Progressive unfreezing
    - Custom classification head
    """
    print("=== Example 3: Transfer Learning Workflow ===")
    
    # Create classification model
    num_classes = 10
    model = ClassificationHead(num_classes=num_classes)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    print(f"Created classification model for {num_classes} classes")
    
    # Check parameter counts
    total_params, trainable_params = model.backbone.get_parameter_count()
    print(f"Backbone parameters: {trainable_params:,}/{total_params:,} trainable")
    
    # Create dummy dataset
    batch_size = 8
    num_samples = 32
    images = torch.randn(num_samples, 3, 640, 640)
    labels = torch.randint(0, num_classes, (num_samples,))
    dataset = TensorDataset(images, labels)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Setup optimizer (only for classification head initially)
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    print(f"\\nPhase 1: Training classification head only")
    model.train()
    
    epoch_loss = 0.0
    for batch_idx, (batch_images, batch_labels) in enumerate(dataloader):
        batch_images = batch_images.to(device)
        batch_labels = batch_labels.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            logits = model(batch_images)
            loss = criterion(logits, batch_labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
        
        if batch_idx == 0:  # Just show first batch
            accuracy = (logits.argmax(dim=1) == batch_labels).float().mean()
            print(f"  Batch {batch_idx}: Loss={loss.item():.4f}, Acc={accuracy.item():.4f}")
    
    avg_loss = epoch_loss / len(dataloader)
    print(f"  Average loss: {avg_loss:.4f}")
    
    # Phase 2: Unfreeze last layers for fine-tuning
    print(f"\\nPhase 2: Fine-tuning last 2 backbone layers")
    model.backbone.unfreeze_layers(num_layers=2)
    
    total_params, trainable_params = model.backbone.get_parameter_count()
    print(f"  Backbone parameters: {trainable_params:,}/{total_params:,} trainable")
    
    # Update optimizer to include backbone parameters
    optimizer = torch.optim.Adam([
        {'params': model.classifier.parameters(), 'lr': 1e-3},
        {'params': [p for p in model.backbone.parameters() if p.requires_grad], 'lr': 1e-4}
    ])
    
    # Train one more step
    batch_images, batch_labels = next(iter(dataloader))
    batch_images = batch_images.to(device)
    batch_labels = batch_labels.to(device)
    
    optimizer.zero_grad()
    logits = model(batch_images)
    loss = criterion(logits, batch_labels)
    loss.backward()
    optimizer.step()
    
    accuracy = (logits.argmax(dim=1) == batch_labels).float().mean()
    print(f"  Fine-tuning step: Loss={loss.item():.4f}, Acc={accuracy.item():.4f}")
    
    print()


def example_4_memory_optimization():
    """
    Example 4: Memory optimization techniques.
    
    This demonstrates various memory optimization strategies including:
    - Gradient checkpointing
    - Mixed precision training
    - Batch size optimization
    """
    print("=== Example 4: Memory Optimization ===")
    
    backbone = create_dinov3_vitb16_backbone(
        pretrained=True,
        freeze_backbone=False,  # Allow training for gradient checkpointing demo
        use_checkpoint=False,   # Start without checkpointing
        input_size=640
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    backbone = backbone.to(device)
    backbone.train()
    
    # Test different batch sizes
    batch_sizes = [1, 2, 4] if torch.cuda.is_available() else [1, 2]
    
    for batch_size in batch_sizes:
        print(f"\\nTesting batch size: {batch_size}")
        
        # Clear cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        
        try:
            images = torch.randn(batch_size, 3, 640, 640, device=device, requires_grad=True)
            
            # Forward pass without gradient checkpointing
            backbone.disable_gradient_checkpointing()
            
            start_time = time.time()
            features = backbone(images)
            forward_time = time.time() - start_time
            
            # Dummy backward pass
            loss = features.sum()
            
            start_time = time.time()
            loss.backward()
            backward_time = time.time() - start_time
            
            if torch.cuda.is_available():
                memory_used = torch.cuda.max_memory_allocated() / 1e9
                print(f"  Without checkpointing: {memory_used:.2f}GB, "
                      f"Forward: {forward_time:.3f}s, Backward: {backward_time:.3f}s")
            
            # Clear gradients
            backbone.zero_grad()
            
            # Test with gradient checkpointing
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            
            backbone.enable_gradient_checkpointing()
            
            start_time = time.time()
            features = backbone(images)
            forward_time = time.time() - start_time
            
            loss = features.sum()
            
            start_time = time.time()
            loss.backward()
            backward_time = time.time() - start_time
            
            if torch.cuda.is_available():
                memory_used = torch.cuda.max_memory_allocated() / 1e9
                print(f"  With checkpointing:    {memory_used:.2f}GB, "
                      f"Forward: {forward_time:.3f}s, Backward: {backward_time:.3f}s")
            
        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"  Batch size {batch_size}: Out of memory!")
            else:
                print(f"  Batch size {batch_size}: Error - {e}")
    
    print()


def example_5_feature_pyramid_network():
    """
    Example 5: Feature Pyramid Network integration.
    
    This demonstrates how to build a complete FPN using DINOv3 features
    for multi-scale object detection or segmentation tasks.
    """
    print("=== Example 5: Feature Pyramid Network ===")
    
    # Create FPN model
    fpn_model = FeaturePyramidNetwork(feature_dim=768, fpn_dim=256)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    fpn_model = fpn_model.to(device)
    fpn_model.eval()
    
    # Model info
    total_params = sum(p.numel() for p in fpn_model.parameters())
    backbone_params, _ = fpn_model.backbone.get_parameter_count()
    fpn_params = total_params - backbone_params
    
    print(f"FPN Model:")
    print(f"  Backbone parameters: {backbone_params:,}")
    print(f"  FPN head parameters: {fpn_params:,}")
    print(f"  Total parameters: {total_params:,}")
    
    # Test FPN forward pass
    images = torch.randn(1, 3, 640, 640, device=device)
    
    with torch.no_grad():
        start_time = time.time()
        fpn_features = fpn_model(images)
        inference_time = time.time() - start_time
    
    print(f"\\nFPN Output:")
    print(f"  Inference time: {inference_time:.3f}s")
    print(f"  Number of feature levels: {len(fpn_features)}")
    
    for i, features in enumerate(fpn_features):
        print(f"  Level {i}: {features.shape}")
        
        # Analyze feature activation patterns
        activation_mean = features.mean()
        activation_std = features.std()
        print(f"    Mean activation: {activation_mean:.6f}")
        print(f"    Activation diversity: {activation_std:.6f}")
    
    print()
    return fpn_features


def benchmark_performance():
    """
    Comprehensive performance benchmark.
    
    This function measures various performance metrics including:
    - Inference speed across different batch sizes
    - Memory usage patterns
    - Feature extraction overhead
    """
    print("=== Performance Benchmark ===")
    
    backbone = create_dinov3_vitb16_backbone(
        pretrained=True,
        freeze_backbone=True,
        input_size=640
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    backbone = backbone.to(device)
    backbone.eval()
    
    print(f"Device: {device}")
    print(f"Model: {backbone}")
    
    # Benchmark different batch sizes
    batch_sizes = [1, 2, 4, 8] if torch.cuda.is_available() else [1, 2, 4]
    num_warmup = 5
    num_benchmark = 20
    
    results = {}
    
    for batch_size in batch_sizes:
        print(f"\\nBenchmarking batch size {batch_size}...")
        
        try:
            # Create test data
            images = torch.randn(batch_size, 3, 640, 640, device=device)
            
            # Clear cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            
            # Warmup
            with torch.no_grad():
                for _ in range(num_warmup):
                    _ = backbone(images)
            
            # Benchmark
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            start_time = time.time()
            
            with torch.no_grad():
                for _ in range(num_benchmark):
                    features = backbone(images)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            end_time = time.time()
            
            # Calculate metrics
            total_time = end_time - start_time
            avg_time_per_batch = total_time / num_benchmark
            avg_time_per_image = avg_time_per_batch / batch_size
            throughput = batch_size * num_benchmark / total_time
            
            if torch.cuda.is_available():
                max_memory = torch.cuda.max_memory_allocated() / 1e9
            else:
                max_memory = 0
            
            results[batch_size] = {
                'avg_time_per_batch': avg_time_per_batch,
                'avg_time_per_image': avg_time_per_image,
                'throughput': throughput,
                'max_memory': max_memory,
                'output_shape': features.shape
            }
            
            print(f"  Avg time per batch: {avg_time_per_batch*1000:.2f}ms")
            print(f"  Avg time per image: {avg_time_per_image*1000:.2f}ms")
            print(f"  Throughput: {throughput:.2f} images/sec")
            if torch.cuda.is_available():
                print(f"  Peak memory: {max_memory:.2f}GB")
            print(f"  Output shape: {features.shape}")
            
        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"  Batch size {batch_size}: Out of memory!")
                results[batch_size] = {'error': 'OOM'}
            else:
                print(f"  Batch size {batch_size}: Error - {e}")
                results[batch_size] = {'error': str(e)}
    
    # Summary
    print(f"\\nBenchmark Summary:")
    print(f"{'Batch Size':<12} {'Time/Batch':<12} {'Time/Image':<12} {'Throughput':<15} {'Memory':<10}")
    print("-" * 70)
    
    for batch_size, result in results.items():
        if 'error' not in result:
            print(f"{batch_size:<12} {result['avg_time_per_batch']*1000:<12.2f} "
                  f"{result['avg_time_per_image']*1000:<12.2f} "
                  f"{result['throughput']:<15.2f} {result['max_memory']:<10.2f}")
        else:
            print(f"{batch_size:<12} {result['error']}")
    
    print()
    return results


def main():
    """
    Main function to run all examples.
    """
    print("DINOv3-ViTB16 Backbone Usage Examples")
    print("=" * 50)
    print()
    
    try:
        # Example 1: Basic feature extraction
        example_1_basic_feature_extraction()
        
        # Example 2: Multi-scale features
        example_2_multi_scale_features()
        
        # Example 3: Transfer learning workflow
        example_3_transfer_learning_workflow()
        
        # Example 4: Memory optimization
        if torch.cuda.is_available():
            example_4_memory_optimization()
        else:
            print("=== Example 4: Memory Optimization ===")
            print("Skipping memory optimization example (CUDA not available)")
            print()
        
        # Example 5: Feature Pyramid Network
        example_5_feature_pyramid_network()
        
        # Performance benchmark
        benchmark_performance()
        
        print("All examples completed successfully!")
        
    except Exception as e:
        logger.error(f"Error running examples: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()