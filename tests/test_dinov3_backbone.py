"""
Comprehensive unit tests for DINOv3-ViTB16 backbone implementation.

This test suite covers:
- Model initialization and configuration
- Input validation and error handling
- Forward pass functionality
- Feature extraction capabilities
- Parameter management (freeze/unfreeze)
- Memory optimization features
- Device compatibility
- Edge cases and error conditions

Author: ModelKit Team
Version: 0.1.0
"""

import pytest
import torch
import torch.nn as nn
import logging
from typing import List, Tuple
from unittest.mock import patch, MagicMock

# Import the module under test
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.dinov3_backbone import (
    DINOv3ViTB16Backbone,
    create_dinov3_vitb16_backbone
)


class TestDINOv3ViTB16BackboneInitialization:
    """Test cases for model initialization and configuration."""
    
    def test_default_initialization(self):
        """Test default initialization parameters."""
        with patch('torch.hub.load') as mock_hub_load:
            mock_model = MagicMock()
            mock_model.embed_dim = 768
            mock_hub_load.return_value = mock_model
            
            backbone = DINOv3ViTB16Backbone()
            
            assert backbone.input_size == 640
            assert backbone.patch_size == 16
            assert backbone.feature_dim == 768
            assert backbone.num_patches_per_side == 40
            assert backbone.total_patches == 1600
            assert backbone.is_frozen == True
            assert backbone.use_checkpoint == False
    
    def test_custom_initialization(self):
        """Test initialization with custom parameters."""
        with patch('torch.hub.load') as mock_hub_load:
            mock_model = MagicMock()
            mock_model.embed_dim = 768
            mock_hub_load.return_value = mock_model
            
            backbone = DINOv3ViTB16Backbone(
                pretrained=False,
                freeze_backbone=False,
                use_checkpoint=True,
                input_size=512,
                patch_size=16
            )
            
            assert backbone.input_size == 512
            assert backbone.num_patches_per_side == 32
            assert backbone.total_patches == 1024
            assert backbone.is_frozen == False
            assert backbone.use_checkpoint == True
    
    def test_invalid_input_size(self):
        """Test initialization with invalid input size."""
        with pytest.raises(ValueError, match="Input size .* must be divisible by patch size"):
            DINOv3ViTB16Backbone(input_size=641, patch_size=16)
    
    def test_hub_load_failure(self):
        """Test handling of torch.hub.load failure."""
        with patch('torch.hub.load', side_effect=RuntimeError("Hub load failed")):
            with pytest.raises(RuntimeError, match="Could not load DINOv3-ViTB16 model"):
                DINOv3ViTB16Backbone()
    
    def test_pretrained_loading(self):
        """Test pretrained model loading."""
        with patch('torch.hub.load') as mock_hub_load:
            mock_model = MagicMock()
            mock_model.embed_dim = 768
            mock_hub_load.return_value = mock_model
            
            backbone = DINOv3ViTB16Backbone(pretrained=True)
            
            mock_hub_load.assert_called_with(
                'facebookresearch/dinov2',
                'dinov2_vitb14',
                pretrained=True,
                trust_repo=True
            )
    
    def test_non_pretrained_loading(self):
        """Test non-pretrained model loading."""
        with patch('torch.hub.load') as mock_hub_load:
            mock_model = MagicMock()
            mock_model.embed_dim = 768
            mock_hub_load.return_value = mock_model
            
            backbone = DINOv3ViTB16Backbone(pretrained=False)
            
            mock_hub_load.assert_called_with(
                'facebookresearch/dinov2',
                'dinov2_vitb14',
                pretrained=False,
                trust_repo=True
            )


class TestDINOv3ViTB16BackboneInputValidation:
    """Test cases for input validation."""
    
    @pytest.fixture
    def backbone(self):
        """Create a mock backbone for testing."""
        with patch('torch.hub.load') as mock_hub_load:
            mock_model = MagicMock()
            mock_model.embed_dim = 768
            mock_hub_load.return_value = mock_model
            
            return DINOv3ViTB16Backbone()
    
    def test_valid_input(self, backbone):
        """Test validation with valid input."""
        x = torch.randn(2, 3, 640, 640)
        # Should not raise any exception
        backbone._validate_input(x)
    
    def test_invalid_input_type(self, backbone):
        """Test validation with invalid input type."""
        with pytest.raises(TypeError, match="Expected torch.Tensor"):
            backbone._validate_input("invalid_input")
    
    def test_invalid_input_dimensions(self, backbone):
        """Test validation with wrong number of dimensions."""
        x = torch.randn(2, 3, 640)  # 3D instead of 4D
        with pytest.raises(ValueError, match="Expected 4D tensor"):
            backbone._validate_input(x)
    
    def test_invalid_channels(self, backbone):
        """Test validation with wrong number of channels."""
        x = torch.randn(2, 4, 640, 640)  # 4 channels instead of 3
        with pytest.raises(ValueError, match="Expected 3 channels"):
            backbone._validate_input(x)
    
    def test_size_mismatch_warning(self, backbone, caplog):
        """Test warning for input size mismatch."""
        x = torch.randn(2, 3, 224, 224)  # Wrong size
        
        with caplog.at_level(logging.WARNING):
            backbone._validate_input(x)
        
        assert "Input size mismatch" in caplog.text


class TestDINOv3ViTB16BackboneForwardPass:
    """Test cases for forward pass functionality."""
    
    @pytest.fixture
    def backbone(self):
        """Create a mock backbone for testing."""
        with patch('torch.hub.load') as mock_hub_load:
            mock_model = MagicMock()
            mock_model.embed_dim = 768
            
            # Mock forward_features to return expected shape
            def mock_forward_features(x):
                batch_size = x.size(0)
                # Return shape [B, num_patches + 1, embed_dim] (with CLS token)
                return torch.randn(batch_size, 1601, 768)
            
            mock_model.forward_features = mock_forward_features
            mock_hub_load.return_value = mock_model
            
            return DINOv3ViTB16Backbone()
    
    def test_forward_pass_shape(self, backbone):
        """Test forward pass output shape."""
        x = torch.randn(2, 3, 640, 640)
        
        with torch.no_grad():
            features = backbone(x)
        
        expected_shape = (2, 768, 40, 40)
        assert features.shape == expected_shape
    
    def test_forward_pass_without_cls_token(self, backbone):
        """Test forward pass when model doesn't include CLS token."""
        x = torch.randn(2, 3, 640, 640)
        
        # Mock model to return features without CLS token
        def mock_forward_features_no_cls(x):
            batch_size = x.size(0)
            return torch.randn(batch_size, 1600, 768)  # No CLS token
        
        backbone.backbone.forward_features = mock_forward_features_no_cls
        
        with torch.no_grad():
            features = backbone(x)
        
        expected_shape = (2, 768, 40, 40)
        assert features.shape == expected_shape
    
    def test_gradient_checkpointing(self, backbone):
        """Test gradient checkpointing during training."""
        backbone.enable_gradient_checkpointing()
        backbone.train()
        
        x = torch.randn(2, 3, 640, 640, requires_grad=True)
        
        with patch('torch.utils.checkpoint.checkpoint') as mock_checkpoint:
            mock_checkpoint.return_value = torch.randn(2, 768, 40, 40)
            
            features = backbone(x)
            
            assert mock_checkpoint.called
            assert features.shape == (2, 768, 40, 40)
    
    def test_no_gradient_checkpointing_inference(self, backbone):
        """Test that gradient checkpointing is not used during inference."""
        backbone.enable_gradient_checkpointing()
        backbone.eval()
        
        x = torch.randn(2, 3, 640, 640)
        
        with patch('torch.utils.checkpoint.checkpoint') as mock_checkpoint:
            with torch.no_grad():
                features = backbone(x)
            
            assert not mock_checkpoint.called


class TestDINOv3ViTB16BackboneFeatureExtraction:
    """Test cases for intermediate feature extraction."""
    
    @pytest.fixture
    def backbone(self):
        """Create a mock backbone for testing."""
        with patch('torch.hub.load') as mock_hub_load:
            mock_model = MagicMock()
            mock_model.embed_dim = 768
            
            # Mock transformer blocks
            mock_blocks = []
            for i in range(12):  # 12 transformer layers
                block = MagicMock()
                block.return_value = torch.randn(2, 1601, 768)  # Include CLS token
                mock_blocks.append(block)
            
            mock_model.blocks = mock_blocks
            
            # Mock prepare_tokens
            def mock_prepare_tokens(x):
                batch_size = x.size(0)
                return torch.randn(batch_size, 1601, 768)  # With CLS token
            
            mock_model.prepare_tokens = mock_prepare_tokens
            mock_hub_load.return_value = mock_model
            
            return DINOv3ViTB16Backbone()
    
    def test_get_features_default_layers(self, backbone):
        """Test feature extraction with default layer indices."""
        x = torch.randn(2, 3, 640, 640)
        
        with torch.no_grad():
            features = backbone.get_features(x)
        
        assert len(features) == 4  # Default: [3, 6, 9, 11]
        for feat in features:
            assert feat.shape == (2, 768, 40, 40)
    
    def test_get_features_custom_layers(self, backbone):
        """Test feature extraction with custom layer indices."""
        x = torch.randn(2, 3, 640, 640)
        layer_indices = [0, 5, 11]
        
        with torch.no_grad():
            features = backbone.get_features(x, layer_indices=layer_indices)
        
        assert len(features) == 3
        for feat in features:
            assert feat.shape == (2, 768, 40, 40)
    
    def test_get_features_invalid_layer_index(self, backbone):
        """Test feature extraction with invalid layer index."""
        x = torch.randn(2, 3, 640, 640)
        layer_indices = [15]  # Out of range for 12-layer model
        
        with pytest.raises(ValueError, match="Layer index .* out of range"):
            backbone.get_features(x, layer_indices=layer_indices)
    
    def test_get_features_empty_list(self, backbone):
        """Test feature extraction with empty layer list."""
        x = torch.randn(2, 3, 640, 640)
        layer_indices = []
        
        with torch.no_grad():
            features = backbone.get_features(x, layer_indices=layer_indices)
        
        assert len(features) == 0


class TestDINOv3ViTB16BackboneParameterManagement:
    """Test cases for parameter management (freeze/unfreeze)."""
    
    @pytest.fixture
    def backbone(self):
        """Create a mock backbone for testing."""
        with patch('torch.hub.load') as mock_hub_load:
            mock_model = MagicMock()
            mock_model.embed_dim = 768
            
            # Create mock parameters
            mock_params = []
            for i in range(10):
                param = nn.Parameter(torch.randn(10, 10))
                mock_params.append(param)
            
            mock_model.parameters.return_value = mock_params
            
            # Create mock transformer blocks
            mock_blocks = []
            for i in range(12):
                block = MagicMock()
                block_params = [nn.Parameter(torch.randn(5, 5)) for _ in range(2)]
                block.parameters.return_value = block_params
                mock_blocks.append(block)
            
            mock_model.blocks = mock_blocks
            
            # Mock layer norm
            mock_norm = MagicMock()
            norm_params = [nn.Parameter(torch.randn(768))]
            mock_norm.parameters.return_value = norm_params
            mock_model.norm = mock_norm
            
            mock_hub_load.return_value = mock_model
            
            return DINOv3ViTB16Backbone(freeze_backbone=False)
    
    def test_freeze_backbone(self, backbone):
        """Test freezing backbone parameters."""
        backbone.freeze_backbone()
        
        assert backbone.is_frozen == True
        
        # Check that all parameters are frozen
        for param in backbone.backbone.parameters():
            assert param.requires_grad == False
    
    def test_unfreeze_backbone(self, backbone):
        """Test unfreezing all backbone parameters."""
        backbone.freeze_backbone()  # First freeze
        backbone.unfreeze_backbone()  # Then unfreeze
        
        assert backbone.is_frozen == False
        
        # Check that all parameters are unfrozen
        for param in backbone.backbone.parameters():
            assert param.requires_grad == True
    
    def test_unfreeze_layers_valid(self, backbone):
        """Test unfreezing last N layers."""
        backbone.unfreeze_layers(num_layers=2)
        
        assert backbone.is_frozen == False
        
        # Check that last 2 blocks have trainable parameters
        for block in backbone.backbone.blocks[-2:]:
            for param in block.parameters():
                assert param.requires_grad == True
        
        # Check that norm layer is unfrozen
        for param in backbone.backbone.norm.parameters():
            assert param.requires_grad == True
    
    def test_unfreeze_layers_invalid_number(self, backbone):
        """Test unfreezing with invalid number of layers."""
        with pytest.raises(ValueError, match="num_layers must be between 1 and 12"):
            backbone.unfreeze_layers(num_layers=0)
        
        with pytest.raises(ValueError, match="num_layers must be between 1 and 12"):
            backbone.unfreeze_layers(num_layers=15)
    
    def test_parameter_count(self, backbone):
        """Test parameter counting."""
        total, trainable = backbone.get_parameter_count()
        
        assert isinstance(total, int)
        assert isinstance(trainable, int)
        assert total >= trainable
        assert total > 0


class TestDINOv3ViTB16BackboneUtilities:
    """Test cases for utility methods and properties."""
    
    @pytest.fixture
    def backbone(self):
        """Create a mock backbone for testing."""
        with patch('torch.hub.load') as mock_hub_load:
            mock_model = MagicMock()
            mock_model.embed_dim = 768
            mock_hub_load.return_value = mock_model
            
            return DINOv3ViTB16Backbone()
    
    def test_gradient_checkpointing_enable_disable(self, backbone):
        """Test enabling and disabling gradient checkpointing."""
        # Initially disabled
        assert backbone.use_checkpoint == False
        
        # Enable
        backbone.enable_gradient_checkpointing()
        assert backbone.use_checkpoint == True
        
        # Disable
        backbone.disable_gradient_checkpointing()
        assert backbone.use_checkpoint == False
    
    def test_repr_method(self, backbone):
        """Test string representation of the model."""
        repr_str = str(backbone)
        
        assert "DINOv3ViTB16Backbone" in repr_str
        assert "input_size=640" in repr_str
        assert "feature_dim=768" in repr_str
        assert "frozen=True" in repr_str
    
    def test_device_compatibility(self, backbone):
        """Test device compatibility."""
        # Test CPU
        backbone_cpu = backbone.cpu()
        assert next(backbone_cpu.parameters()).device.type == 'cpu'
        
        # Test CUDA (if available)
        if torch.cuda.is_available():
            backbone_cuda = backbone.cuda()
            assert next(backbone_cuda.parameters()).device.type == 'cuda'


class TestFactoryFunction:
    """Test cases for the factory function."""
    
    def test_create_dinov3_vitb16_backbone(self):
        """Test factory function with default parameters."""
        with patch('torch.hub.load') as mock_hub_load:
            mock_model = MagicMock()
            mock_model.embed_dim = 768
            mock_hub_load.return_value = mock_model
            
            backbone = create_dinov3_vitb16_backbone()
            
            assert isinstance(backbone, DINOv3ViTB16Backbone)
            assert backbone.input_size == 640
            assert backbone.is_frozen == True
    
    def test_create_dinov3_vitb16_backbone_custom(self):
        """Test factory function with custom parameters."""
        with patch('torch.hub.load') as mock_hub_load:
            mock_model = MagicMock()
            mock_model.embed_dim = 768
            mock_hub_load.return_value = mock_model
            
            backbone = create_dinov3_vitb16_backbone(
                pretrained=False,
                freeze_backbone=False,
                use_checkpoint=True,
                input_size=512
            )
            
            assert isinstance(backbone, DINOv3ViTB16Backbone)
            assert backbone.input_size == 512
            assert backbone.is_frozen == False
            assert backbone.use_checkpoint == True


class TestIntegrationScenarios:
    """Integration test cases for real-world scenarios."""
    
    @pytest.fixture
    def backbone(self):
        """Create a mock backbone for testing."""
        with patch('torch.hub.load') as mock_hub_load:
            mock_model = MagicMock()
            mock_model.embed_dim = 768
            
            # Mock forward_features to return expected shape
            def mock_forward_features(x):
                batch_size = x.size(0)
                return torch.randn(batch_size, 1601, 768)
            
            mock_model.forward_features = mock_forward_features
            mock_hub_load.return_value = mock_model
            
            return DINOv3ViTB16Backbone()
    
    def test_training_workflow(self, backbone):
        """Test typical training workflow."""
        # Start with frozen backbone
        assert backbone.is_frozen == True
        
        # Unfreeze last 2 layers for fine-tuning
        backbone.unfreeze_layers(num_layers=2)
        assert backbone.is_frozen == False
        
        # Enable gradient checkpointing for memory efficiency
        backbone.enable_gradient_checkpointing()
        assert backbone.use_checkpoint == True
        
        # Forward pass
        x = torch.randn(2, 3, 640, 640)
        features = backbone(x)
        assert features.shape == (2, 768, 40, 40)
    
    def test_inference_workflow(self, backbone):
        """Test typical inference workflow."""
        backbone.eval()
        
        # Disable gradient checkpointing for inference
        backbone.disable_gradient_checkpointing()
        
        x = torch.randn(1, 3, 640, 640)
        
        with torch.no_grad():
            features = backbone(x)
            multi_features = backbone.get_features(x, layer_indices=[6, 11])
        
        assert features.shape == (1, 768, 40, 40)
        assert len(multi_features) == 2
        for feat in multi_features:
            assert feat.shape == (1, 768, 40, 40)
    
    def test_feature_pyramid_extraction(self, backbone):
        """Test feature pyramid extraction for multi-scale processing."""
        x = torch.randn(1, 3, 640, 640)
        
        # Extract features at different scales
        pyramid_layers = [2, 5, 8, 11]  # Different depths
        
        with torch.no_grad():
            pyramid_features = backbone.get_features(x, layer_indices=pyramid_layers)
        
        assert len(pyramid_features) == 4
        for feat in pyramid_features:
            assert feat.shape == (1, 768, 40, 40)
            assert feat.dtype == torch.float32


# Performance benchmarking (not run automatically)
class TestPerformanceBenchmark:
    """Performance benchmark tests (run manually)."""
    
    @pytest.mark.slow
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_forward_pass_performance(self):
        """Benchmark forward pass performance."""
        with patch('torch.hub.load') as mock_hub_load:
            mock_model = MagicMock()
            mock_model.embed_dim = 768
            
            def mock_forward_features(x):
                batch_size = x.size(0)
                return torch.randn(batch_size, 1601, 768, device=x.device)
            
            mock_model.forward_features = mock_forward_features
            mock_hub_load.return_value = mock_model
            
            backbone = DINOv3ViTB16Backbone().cuda()
            backbone.eval()
            
            x = torch.randn(4, 3, 640, 640, device='cuda')
            
            # Warmup
            for _ in range(5):
                with torch.no_grad():
                    _ = backbone(x)
            
            # Benchmark
            torch.cuda.synchronize()
            import time
            start_time = time.time()
            
            with torch.no_grad():
                for _ in range(100):
                    features = backbone(x)
            
            torch.cuda.synchronize()
            end_time = time.time()
            
            avg_time = (end_time - start_time) / 100
            print(f"Average forward pass time: {avg_time * 1000:.2f}ms")
            
            # Should be reasonable for real-time applications
            assert avg_time < 0.1  # Less than 100ms for batch of 4


if __name__ == "__main__":
    """Run the test suite."""
    pytest.main([__file__, "-v", "--tb=short"])