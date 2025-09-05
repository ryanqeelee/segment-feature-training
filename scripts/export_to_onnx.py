#!/usr/bin/env python3
"""
Model Export Script

Export trained PyTorch models to ONNX format for deployment.
"""

import os
import sys
import argparse
import logging
from pathlib import Path

import torch
import torch.onnx
import onnx
import onnxruntime as ort
import numpy as np

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from models import SegmentationModel


def setup_logging(log_level: str = 'INFO') -> logging.Logger:
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)


def load_model_from_checkpoint(checkpoint_path: str) -> tuple:
    """Load model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    config = checkpoint.get('config', {})
    
    model = SegmentationModel(config.get('model', {}))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model, config


def export_to_onnx(
    model: torch.nn.Module,
    onnx_path: str,
    input_shape: tuple = (1, 3, 512, 512),
    opset_version: int = 11,
    dynamic_axes: bool = True
) -> None:
    """Export PyTorch model to ONNX format."""
    
    logger = logging.getLogger(__name__)
    
    # Create dummy input
    dummy_input = torch.randn(input_shape)
    
    # Define dynamic axes for flexible input sizes
    if dynamic_axes:
        dynamic_axes_dict = {
            'input': {0: 'batch_size', 2: 'height', 3: 'width'},
            'output': {0: 'batch_size', 2: 'height', 3: 'width'}
        }
    else:
        dynamic_axes_dict = None
    
    logger.info(f'Exporting model to ONNX format...')
    logger.info(f'Input shape: {input_shape}')
    logger.info(f'Output path: {onnx_path}')
    
    # Export model
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes=dynamic_axes_dict,
        verbose=False
    )
    
    logger.info('ONNX export completed successfully!')


def verify_onnx_model(
    onnx_path: str,
    pytorch_model: torch.nn.Module,
    input_shape: tuple = (1, 3, 512, 512),
    tolerance: float = 1e-5
) -> bool:
    """Verify ONNX model output matches PyTorch model."""
    
    logger = logging.getLogger(__name__)
    logger.info('Verifying ONNX model...')
    
    # Load ONNX model
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    
    # Create ONNX Runtime session
    ort_session = ort.InferenceSession(onnx_path)
    
    # Create test input
    test_input = torch.randn(input_shape)
    
    # Get PyTorch output
    pytorch_model.eval()
    with torch.no_grad():
        pytorch_output = pytorch_model(test_input).numpy()
    
    # Get ONNX output
    onnx_output = ort_session.run(
        None,
        {'input': test_input.numpy()}
    )[0]
    
    # Compare outputs
    max_diff = np.max(np.abs(pytorch_output - onnx_output))
    logger.info(f'Maximum difference between PyTorch and ONNX: {max_diff}')
    
    if max_diff < tolerance:
        logger.info('✓ ONNX model verification passed!')
        return True
    else:
        logger.error(f'✗ ONNX model verification failed! Difference: {max_diff} > {tolerance}')
        return False


def optimize_onnx_model(onnx_path: str, optimized_path: str = None) -> str:
    """Optimize ONNX model for inference."""
    
    logger = logging.getLogger(__name__)
    logger.info('Optimizing ONNX model...')
    
    if optimized_path is None:
        optimized_path = onnx_path.replace('.onnx', '_optimized.onnx')
    
    # Load model
    model = onnx.load(onnx_path)
    
    # Apply optimizations
    from onnxoptimizer import optimize
    
    # Available passes
    passes = [
        'eliminate_deadend',
        'eliminate_identity',
        'eliminate_nop_transpose',
        'eliminate_unused_initializer',
        'extract_constant_to_initializer',
        'fuse_add_bias_into_conv',
        'fuse_bn_into_conv',
        'fuse_consecutive_squeezes',
        'fuse_consecutive_transposes',
        'fuse_matmul_add_bias_into_gemm',
        'fuse_pad_into_conv',
        'fuse_transpose_into_gemm'
    ]
    
    # Optimize model
    optimized_model = optimize(model, passes)
    
    # Save optimized model
    onnx.save(optimized_model, optimized_path)
    
    logger.info(f'Optimized model saved to: {optimized_path}')
    
    # Compare model sizes
    original_size = os.path.getsize(onnx_path) / 1024 / 1024  # MB
    optimized_size = os.path.getsize(optimized_path) / 1024 / 1024  # MB
    
    logger.info(f'Original model size: {original_size:.2f} MB')
    logger.info(f'Optimized model size: {optimized_size:.2f} MB')
    logger.info(f'Size reduction: {((original_size - optimized_size) / original_size * 100):.1f}%')
    
    return optimized_path


def benchmark_model(onnx_path: str, input_shape: tuple = (1, 3, 512, 512), num_runs: int = 100):
    """Benchmark ONNX model inference performance."""
    
    logger = logging.getLogger(__name__)
    logger.info(f'Benchmarking model with {num_runs} runs...')
    
    # Create session
    ort_session = ort.InferenceSession(onnx_path)
    
    # Warm up
    dummy_input = np.random.randn(*input_shape).astype(np.float32)
    for _ in range(10):
        ort_session.run(None, {'input': dummy_input})
    
    # Benchmark
    import time
    times = []
    
    for _ in range(num_runs):
        start_time = time.time()
        ort_session.run(None, {'input': dummy_input})
        end_time = time.time()
        times.append((end_time - start_time) * 1000)  # Convert to ms
    
    # Calculate statistics
    avg_time = np.mean(times)
    std_time = np.std(times)
    min_time = np.min(times)
    max_time = np.max(times)
    
    logger.info(f'Inference Performance:')
    logger.info(f'  Average: {avg_time:.2f} ms')
    logger.info(f'  Std Dev: {std_time:.2f} ms')
    logger.info(f'  Min: {min_time:.2f} ms')
    logger.info(f'  Max: {max_time:.2f} ms')
    logger.info(f'  Throughput: {1000/avg_time:.1f} FPS')


def main():
    parser = argparse.ArgumentParser(description='Export PyTorch Model to ONNX')
    parser.add_argument('--checkpoint', type=str, required=True,
                      help='Path to PyTorch checkpoint')
    parser.add_argument('--output', type=str, required=True,
                      help='Output ONNX file path')
    parser.add_argument('--input-size', type=int, nargs=2, default=[512, 512],
                      help='Input image size (height width)')
    parser.add_argument('--batch-size', type=int, default=1,
                      help='Batch size for export')
    parser.add_argument('--opset-version', type=int, default=11,
                      help='ONNX opset version')
    parser.add_argument('--dynamic-axes', action='store_true',
                      help='Enable dynamic axes for flexible input sizes')
    parser.add_argument('--optimize', action='store_true',
                      help='Optimize ONNX model after export')
    parser.add_argument('--verify', action='store_true',
                      help='Verify ONNX model against PyTorch model')
    parser.add_argument('--benchmark', action='store_true',
                      help='Benchmark ONNX model inference')
    parser.add_argument('--log-level', type=str, default='INFO',
                      choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging(args.log_level)
    
    # Create output directory
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Load PyTorch model
    logger.info(f'Loading PyTorch model from {args.checkpoint}')
    model, config = load_model_from_checkpoint(args.checkpoint)
    
    # Define input shape
    input_shape = (args.batch_size, 3, args.input_size[0], args.input_size[1])
    
    # Export to ONNX
    export_to_onnx(
        model=model,
        onnx_path=str(output_path),
        input_shape=input_shape,
        opset_version=args.opset_version,
        dynamic_axes=args.dynamic_axes
    )
    
    # Verify model if requested
    if args.verify:
        verification_passed = verify_onnx_model(
            onnx_path=str(output_path),
            pytorch_model=model,
            input_shape=input_shape
        )
        if not verification_passed:
            logger.error('ONNX verification failed!')
            return 1
    
    # Optimize model if requested
    optimized_path = str(output_path)
    if args.optimize:
        optimized_path = optimize_onnx_model(str(output_path))
    
    # Benchmark model if requested
    if args.benchmark:
        benchmark_model(optimized_path, input_shape)
    
    logger.info('Export completed successfully!')
    return 0


if __name__ == '__main__':
    exit(main())