#!/usr/bin/env python3
"""
Framework Components Test Script

This script tests all implemented components of the DINOv3+FPN+UPerNet
training framework to ensure everything works together correctly.

Components tested:
- DINOv3-ViTB16 Backbone
- Feature Pyramid Network (FPN)
- UPerNet Segmentation Head
- Complete Segmentation Model
- MVTec-D2S Dataset Loader (if dataset available)
- Polygon to Mask Conversion
"""

import torch
import numpy as np
import sys
import logging
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from models.dinov3_backbone import create_dinov3_backbone
from models.fpn import create_fpn
from models.upernet import create_upernet_head
from models.segmentation_model import create_segmentation_model
from utils.mask_utils import PolygonToMaskConverter

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_backbone():
    """Test DINOv3 backbone"""
    print("\n" + "="*50)
    print("TESTING DINOV3 BACKBONE")
    print("="*50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    try:
        # Create backbone
        backbone = create_dinov3_backbone(
            pretrained=True,
            freeze=True,
            input_size=640
        )
        backbone.to(device)
        backbone.eval()
        
        # Test input
        batch_size = 2
        test_input = torch.randn(batch_size, 3, 640, 640).to(device)
        
        with torch.no_grad():
            # Test forward pass
            features = backbone(test_input)
            print(f"✓ Forward pass successful")
            print(f"  Input shape: {test_input.shape}")
            print(f"  Output shape: {features.shape}")
            
            # Test intermediate features
            intermediate_features = backbone.get_intermediate_features(
                test_input, layer_indices=[3, 6, 9, 11]
            )
            print(f"✓ Intermediate features extraction successful")
            print(f"  Number of feature levels: {len(intermediate_features)}")
            for i, feat in enumerate(intermediate_features):
                print(f"    Level {i}: {feat.shape}")
        
        print(f"✓ BACKBONE TEST PASSED")
        return True
        
    except Exception as e:
        print(f"✗ BACKBONE TEST FAILED: {str(e)}")
        return False


def test_fpn():
    """Test Feature Pyramid Network"""
    print("\n" + "="*50)
    print("TESTING FEATURE PYRAMID NETWORK")
    print("="*50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        # Create FPN
        fpn = create_fpn(
            fpn_type='standard',
            backbone_channels=[768, 768, 768, 768],
            fpn_channels=256,
            num_levels=4
        )
        fpn.to(device)
        fpn.eval()
        
        # Create synthetic backbone features
        batch_size = 2
        backbone_features = [
            torch.randn(batch_size, 768, 40, 40).to(device),  # Layer 3
            torch.randn(batch_size, 768, 40, 40).to(device),  # Layer 6
            torch.randn(batch_size, 768, 40, 40).to(device),  # Layer 9
            torch.randn(batch_size, 768, 40, 40).to(device),  # Layer 11
        ]
        
        with torch.no_grad():
            fpn_features = fpn(backbone_features)
            
            print(f"✓ FPN forward pass successful")
            print(f"  Input features: {len(backbone_features)} levels")
            print(f"  Output features: {len(fpn_features)} levels")
            
            for level_name, feat in fpn_features.items():
                print(f"    {level_name}: {feat.shape}")
        
        print(f"✓ FPN TEST PASSED")
        return True
        
    except Exception as e:
        print(f"✗ FPN TEST FAILED: {str(e)}")
        return False


def test_upernet_head():
    """Test UPerNet segmentation head"""
    print("\n" + "="*50)
    print("TESTING UPERNET HEAD")
    print("="*50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        # Create UPerNet head
        head = create_upernet_head(
            head_type='standard',
            fpn_channels=256,
            num_classes=62,
            ppm_channels=512
        )
        head.to(device)
        head.eval()
        
        # Create synthetic FPN features
        batch_size = 2
        fpn_features = {
            'p2': torch.randn(batch_size, 256, 160, 160).to(device),
            'p3': torch.randn(batch_size, 256, 80, 80).to(device),
            'p4': torch.randn(batch_size, 256, 40, 40).to(device),
            'p5': torch.randn(batch_size, 256, 20, 20).to(device),
        }
        
        with torch.no_grad():
            # Test main prediction
            logits = head(fpn_features)
            print(f"✓ UPerNet forward pass successful")
            print(f"  Output logits shape: {logits.shape}")
            
            # Test auxiliary prediction
            main_logits, aux_logits = head(fpn_features, return_aux=True)
            print(f"✓ Auxiliary prediction successful")
            print(f"  Main logits: {main_logits.shape}")
            print(f"  Aux logits: {aux_logits.shape}")
        
        print(f"✓ UPERNET HEAD TEST PASSED")
        return True
        
    except Exception as e:
        print(f"✗ UPERNET HEAD TEST FAILED: {str(e)}")
        return False


def test_complete_model():
    """Test complete segmentation model"""
    print("\n" + "="*50)
    print("TESTING COMPLETE SEGMENTATION MODEL")
    print("="*50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        # Create complete model
        model = create_segmentation_model(
            model_type='training',
            num_classes=62
        )
        model.to(device)
        model.eval()
        
        # Get model info
        info = model.get_model_info()
        print(f"✓ Model creation successful")
        print(f"  Model: {info['model_name']} v{info['version']}")
        print(f"  Total parameters: {info['total_parameters'] / 1e6:.1f}M")
        print(f"  Backbone frozen: {info['backbone_frozen']}")
        
        # Test inference
        batch_size = 1  # Use smaller batch for memory efficiency
        test_input = torch.randn(batch_size, 3, 640, 640).to(device)
        
        with torch.no_grad():
            # Basic inference
            logits = model(test_input)
            print(f"✓ Model inference successful")
            print(f"  Input shape: {test_input.shape}")
            print(f"  Output shape: {logits.shape}")
            
            # Prediction interface
            predictions = model.predict(test_input)
            print(f"✓ Prediction interface successful")
            print(f"  Predictions shape: {predictions.shape}")
            
            # Segmentation masks
            masks = model.get_segmentation_masks(test_input)
            print(f"✓ Mask generation successful")
            print(f"  Masks shape: {masks.shape}")
            print(f"  Unique classes: {torch.unique(masks).tolist()}")
        
        print(f"✓ COMPLETE MODEL TEST PASSED")
        return True
        
    except Exception as e:
        print(f"✗ COMPLETE MODEL TEST FAILED: {str(e)}")
        return False


def test_mask_conversion():
    """Test polygon to mask conversion"""
    print("\n" + "="*50)
    print("TESTING POLYGON TO MASK CONVERSION")
    print("="*50)
    
    try:
        # Create converter
        converter = PolygonToMaskConverter(
            image_size=(640, 640),
            num_classes=63,  # 62 + background
            min_area=50
        )
        
        # Test simple polygon
        test_polygon = [100, 100, 200, 100, 200, 200, 100, 200]  # Rectangle
        mask = converter.polygon_to_mask([test_polygon], class_id=1)
        
        print(f"✓ Single polygon conversion successful")
        print(f"  Mask shape: {mask.shape}")
        print(f"  Polygon pixels: {np.sum(mask == 1)}")
        
        # Test multiple annotations
        annotations = [
            {
                'category_id': 1,
                'segmentation': [[150, 150, 300, 150, 300, 300, 150, 300]],
                'area': 22500
            },
            {
                'category_id': 2,
                'segmentation': [[400, 400, 500, 400, 500, 500, 400, 500]],
                'area': 10000
            }
        ]
        
        category_mapping = {1: 1, 2: 2}
        multi_mask = converter.annotations_to_mask(
            annotations, 
            category_mapping=category_mapping
        )
        
        print(f"✓ Multiple annotations conversion successful")
        print(f"  Multi-mask shape: {multi_mask.shape}")
        print(f"  Unique classes: {np.unique(multi_mask)}")
        
        # Validate mask
        validation = converter.validate_mask(multi_mask)
        print(f"✓ Mask validation successful")
        print(f"  Is valid: {validation['is_valid']}")
        print(f"  Class counts: {validation['statistics']['class_counts'][:5]}...")
        
        print(f"✓ MASK CONVERSION TEST PASSED")
        return True
        
    except Exception as e:
        print(f"✗ MASK CONVERSION TEST FAILED: {str(e)}")
        return False


def test_memory_usage():
    """Test memory usage and performance"""
    print("\n" + "="*50)
    print("TESTING MEMORY USAGE & PERFORMANCE")
    print("="*50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if device.type == 'cuda':
        try:
            # Reset memory stats
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()
            
            # Create model
            model = create_segmentation_model('training', num_classes=62)
            model.to(device)
            model.eval()
            
            # Test with different batch sizes
            batch_sizes = [1, 2, 4]
            for batch_size in batch_sizes:
                torch.cuda.reset_peak_memory_stats()
                
                test_input = torch.randn(batch_size, 3, 640, 640).to(device)
                
                with torch.no_grad():
                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)
                    
                    start_event.record()
                    logits = model(test_input)
                    end_event.record()
                    
                    torch.cuda.synchronize()
                    elapsed_time = start_event.elapsed_time(end_event)
                    memory_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
                    
                    print(f"✓ Batch size {batch_size}:")
                    print(f"    Inference time: {elapsed_time:.2f}ms")
                    print(f"    Peak memory: {memory_mb:.1f}MB")
                    print(f"    Throughput: {1000.0 / elapsed_time:.1f} FPS")
            
            print(f"✓ MEMORY & PERFORMANCE TEST PASSED")
            return True
            
        except Exception as e:
            print(f"✗ MEMORY & PERFORMANCE TEST FAILED: {str(e)}")
            return False
    else:
        print("⚠️  GPU not available, skipping memory test")
        return True


def run_all_tests():
    """Run all component tests"""
    print("🚀 STARTING FRAMEWORK COMPONENTS TEST")
    print("This will test all implemented components of the training framework")
    
    tests = [
        ("Backbone", test_backbone),
        ("FPN", test_fpn),
        ("UPerNet Head", test_upernet_head),
        ("Complete Model", test_complete_model),
        ("Mask Conversion", test_mask_conversion),
        ("Memory & Performance", test_memory_usage),
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"\n✗ UNEXPECTED ERROR in {test_name}: {str(e)}")
            results[test_name] = False
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    passed = sum(results.values())
    total = len(results)
    
    for test_name, result in results.items():
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"{test_name:<25} {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 ALL TESTS PASSED! Framework is ready for training.")
        return True
    else:
        print(f"\n⚠️  {total - passed} tests failed. Please check the errors above.")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)