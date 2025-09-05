"""
Polygon to Segmentation Mask Conversion Utilities

This module provides efficient tools for converting polygon annotations
to dense segmentation masks, optimized for MVTec-D2S dataset processing.

Key Features:
- High-performance polygon rasterization
- Multi-class mask generation
- Memory-efficient processing for large images
- Support for various annotation formats (COCO, custom polygons)
- Validation and quality checks
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional, Union, Any
import logging
from pathlib import Path
import json
from PIL import Image, ImageDraw
import pycocotools.mask as maskUtils
from concurrent.futures import ThreadPoolExecutor, as_completed
import multiprocessing as mp

logger = logging.getLogger(__name__)


class PolygonToMaskConverter:
    """
    Efficient converter for polygon annotations to segmentation masks
    
    Args:
        image_size: Target mask size (height, width)
        num_classes: Number of segmentation classes
        background_class: Background class index (default: 0)
        min_area: Minimum polygon area to include (default: 10)
        overlap_strategy: How to handle overlapping polygons ('largest_first', 'smallest_first', 'newest_first')
    """
    
    def __init__(self,
                 image_size: Tuple[int, int],
                 num_classes: int = 62,
                 background_class: int = 0,
                 min_area: float = 10.0,
                 overlap_strategy: str = 'largest_first'):
        
        self.image_size = image_size
        self.num_classes = num_classes
        self.background_class = background_class
        self.min_area = min_area
        self.overlap_strategy = overlap_strategy
        
        # Validate parameters
        if len(image_size) != 2:
            raise ValueError(f"image_size must be (height, width), got {image_size}")
        if overlap_strategy not in ['largest_first', 'smallest_first', 'newest_first']:
            raise ValueError(f"Unknown overlap strategy: {overlap_strategy}")
    
    def polygon_to_mask(self, 
                       polygons: List[List[float]], 
                       class_id: int,
                       image_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """
        Convert single polygon annotation to binary mask
        
        Args:
            polygons: List of polygon coordinates [x1, y1, x2, y2, ...]
            class_id: Class identifier for this polygon
            image_size: Override default image size
            
        Returns:
            Binary mask [H, W] with 1s inside polygon, 0s outside
        """
        if image_size is None:
            image_size = self.image_size
            
        height, width = image_size
        mask = np.zeros((height, width), dtype=np.uint8)
        
        for polygon in polygons:
            if len(polygon) < 6:  # Need at least 3 points (6 coordinates)
                continue
                
            # Reshape to (N, 2) format
            points = np.array(polygon).reshape(-1, 2)
            
            # Clip coordinates to image bounds
            points[:, 0] = np.clip(points[:, 0], 0, width - 1)
            points[:, 1] = np.clip(points[:, 1], 0, height - 1)
            
            # Calculate polygon area
            area = cv2.contourArea(points.astype(np.float32))
            if area < self.min_area:
                continue
            
            # Fill polygon
            cv2.fillPoly(mask, [points.astype(np.int32)], 1)
        
        return mask
    
    def annotations_to_mask(self,
                           annotations: List[Dict[str, Any]],
                           image_size: Optional[Tuple[int, int]] = None,
                           category_mapping: Optional[Dict[int, int]] = None) -> np.ndarray:
        """
        Convert multiple annotations to multi-class segmentation mask
        
        Args:
            annotations: List of annotation dictionaries (COCO format)
            image_size: Override default image size  
            category_mapping: Mapping from category IDs to class indices
            
        Returns:
            Multi-class segmentation mask [H, W] with class indices
        """
        if image_size is None:
            image_size = self.image_size
            
        height, width = image_size
        mask = np.full((height, width), self.background_class, dtype=np.uint8)
        
        # Filter and sort annotations based on overlap strategy
        valid_annotations = []
        for ann in annotations:
            if 'segmentation' not in ann or not ann['segmentation']:
                continue
                
            # Calculate area
            area = ann.get('area', 0)
            if area < self.min_area:
                continue
                
            valid_annotations.append(ann)
        
        # Sort annotations based on strategy
        if self.overlap_strategy == 'largest_first':
            valid_annotations.sort(key=lambda x: x.get('area', 0), reverse=True)
        elif self.overlap_strategy == 'smallest_first':
            valid_annotations.sort(key=lambda x: x.get('area', 0))
        # For 'newest_first', keep original order
        
        # Process each annotation
        for ann in valid_annotations:
            category_id = ann.get('category_id', 0)
            
            # Map category ID to class index
            if category_mapping:
                if category_id not in category_mapping:
                    logger.warning(f"Unknown category ID: {category_id}")
                    continue
                class_idx = category_mapping[category_id]
            else:
                class_idx = category_id
            
            # Ensure class index is valid
            if class_idx >= self.num_classes:
                logger.warning(f"Class index {class_idx} exceeds num_classes {self.num_classes}")
                continue
            
            # Convert segmentation to mask
            segmentation = ann['segmentation']
            
            if isinstance(segmentation, list):
                # Polygon format
                polygon_mask = self.polygon_to_mask(segmentation, class_idx, image_size)
                mask[polygon_mask == 1] = class_idx
                
            elif isinstance(segmentation, dict):
                # RLE format
                if 'counts' in segmentation:
                    rle_mask = maskUtils.decode(segmentation)
                    if rle_mask.shape[:2] != (height, width):
                        rle_mask = cv2.resize(rle_mask, (width, height), interpolation=cv2.INTER_NEAREST)
                    mask[rle_mask == 1] = class_idx
        
        return mask
    
    def coco_annotations_to_mask(self,
                                coco_data: Dict[str, Any],
                                image_id: int,
                                image_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """
        Convert COCO annotations for specific image to segmentation mask
        
        Args:
            coco_data: COCO dataset dictionary
            image_id: Target image ID
            image_size: Override image size
            
        Returns:
            Segmentation mask [H, W]
        """
        # Get image info
        image_info = None
        for img in coco_data['images']:
            if img['id'] == image_id:
                image_info = img
                break
        
        if image_info is None:
            raise ValueError(f"Image ID {image_id} not found in COCO data")
        
        if image_size is None:
            image_size = (image_info['height'], image_info['width'])
        
        # Get annotations for this image
        annotations = [ann for ann in coco_data['annotations'] if ann['image_id'] == image_id]
        
        # Build category mapping
        category_mapping = {cat['id']: idx for idx, cat in enumerate(coco_data['categories'])}
        
        return self.annotations_to_mask(annotations, image_size, category_mapping)
    
    def validate_mask(self, mask: np.ndarray) -> Dict[str, Any]:
        """
        Validate generated segmentation mask
        
        Args:
            mask: Segmentation mask to validate
            
        Returns:
            Dictionary with validation results
        """
        validation_results = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'statistics': {}
        }
        
        # Check mask shape
        if mask.shape != self.image_size:
            validation_results['is_valid'] = False
            validation_results['errors'].append(
                f"Mask shape {mask.shape} doesn't match expected {self.image_size}"
            )
        
        # Check class indices
        unique_classes = np.unique(mask)
        invalid_classes = unique_classes[unique_classes >= self.num_classes]
        if len(invalid_classes) > 0:
            validation_results['is_valid'] = False
            validation_results['errors'].append(
                f"Invalid class indices found: {invalid_classes}"
            )
        
        # Calculate statistics
        class_counts = np.bincount(mask.flatten(), minlength=self.num_classes)
        total_pixels = mask.size
        
        validation_results['statistics'] = {
            'unique_classes': unique_classes.tolist(),
            'class_counts': class_counts.tolist(),
            'class_percentages': (class_counts / total_pixels * 100).tolist(),
            'background_percentage': class_counts[self.background_class] / total_pixels * 100,
            'total_pixels': total_pixels
        }
        
        # Check for potential issues
        if validation_results['statistics']['background_percentage'] > 95:
            validation_results['warnings'].append(
                f"High background percentage: {validation_results['statistics']['background_percentage']:.1f}%"
            )
        
        if len(unique_classes) <= 1:
            validation_results['warnings'].append("Mask contains only background class")
        
        return validation_results


class BatchPolygonConverter:
    """Batch processor for converting multiple polygon annotations to masks"""
    
    def __init__(self, 
                 converter: PolygonToMaskConverter,
                 max_workers: Optional[int] = None):
        self.converter = converter
        self.max_workers = max_workers or min(mp.cpu_count(), 8)
    
    def process_image_batch(self,
                           image_annotations: List[Tuple[int, List[Dict[str, Any]]]],
                           image_sizes: Dict[int, Tuple[int, int]],
                           category_mapping: Dict[int, int]) -> Dict[int, np.ndarray]:
        """
        Process multiple images in parallel
        
        Args:
            image_annotations: List of (image_id, annotations) tuples
            image_sizes: Dictionary mapping image_id to (height, width)
            category_mapping: Category ID to class index mapping
            
        Returns:
            Dictionary mapping image_id to segmentation mask
        """
        results = {}
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all tasks
            future_to_image_id = {}
            for image_id, annotations in image_annotations:
                image_size = image_sizes.get(image_id, self.converter.image_size)
                future = executor.submit(
                    self.converter.annotations_to_mask,
                    annotations,
                    image_size,
                    category_mapping
                )
                future_to_image_id[future] = image_id
            
            # Collect results
            for future in as_completed(future_to_image_id):
                image_id = future_to_image_id[future]
                try:
                    mask = future.result()
                    results[image_id] = mask
                except Exception as e:
                    logger.error(f"Error processing image {image_id}: {str(e)}")
                    # Create empty mask as fallback
                    image_size = image_sizes.get(image_id, self.converter.image_size)
                    results[image_id] = np.zeros(image_size, dtype=np.uint8)
        
        return results


def create_mask_from_polygons(polygons: List[List[float]],
                             image_size: Tuple[int, int],
                             class_id: int = 1) -> np.ndarray:
    """
    Utility function to create mask from polygon coordinates
    
    Args:
        polygons: List of polygon coordinate lists
        image_size: Target mask size (height, width)
        class_id: Class identifier to fill polygon with
        
    Returns:
        Binary mask with polygons filled
    """
    converter = PolygonToMaskConverter(image_size)
    return converter.polygon_to_mask(polygons, class_id, image_size)


def visualize_polygon_conversion(image_path: str,
                                polygons: List[List[float]], 
                                mask: np.ndarray,
                                save_path: Optional[str] = None) -> None:
    """
    Visualize polygon to mask conversion
    
    Args:
        image_path: Path to original image
        polygons: Original polygon annotations
        mask: Generated segmentation mask
        save_path: Path to save visualization
    """
    import matplotlib.pyplot as plt
    
    # Load original image
    if isinstance(image_path, (str, Path)):
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        image = image_path
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Original image with polygon overlay
    axes[1].imshow(image)
    for polygon in polygons:
        if len(polygon) >= 6:
            points = np.array(polygon).reshape(-1, 2)
            axes[1].plot(points[:, 0], points[:, 1], 'r-', linewidth=2)
            axes[1].plot([points[-1, 0], points[0, 0]], [points[-1, 1], points[0, 1]], 'r-', linewidth=2)
    axes[1].set_title('Polygons Overlay')
    axes[1].axis('off')
    
    # Generated mask
    axes[2].imshow(mask, cmap='tab20', alpha=0.8)
    axes[2].set_title('Generated Mask')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Visualization saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()


# Test and validation code
if __name__ == "__main__":
    # Test polygon to mask conversion
    print("Testing Polygon to Mask Conversion")
    
    # Create test data
    image_size = (640, 640)
    converter = PolygonToMaskConverter(
        image_size=image_size,
        num_classes=63,  # 62 + background
        min_area=50
    )
    
    # Test simple polygon
    test_polygon = [100, 100, 200, 100, 200, 200, 100, 200]  # Rectangle
    mask = converter.polygon_to_mask([test_polygon], class_id=1)
    
    print(f"Generated mask shape: {mask.shape}")
    print(f"Unique values: {np.unique(mask)}")
    print(f"Polygon area in mask: {np.sum(mask == 1)} pixels")
    
    # Test COCO-style annotations
    test_annotations = [
        {
            'category_id': 1,
            'segmentation': [[150, 150, 250, 150, 250, 250, 150, 250]],
            'area': 10000
        },
        {
            'category_id': 2, 
            'segmentation': [[300, 300, 400, 300, 400, 400, 300, 400]],
            'area': 10000
        }
    ]
    
    category_mapping = {1: 1, 2: 2}
    multi_mask = converter.annotations_to_mask(test_annotations, category_mapping=category_mapping)
    
    print(f"\nMulti-class mask:")
    print(f"Shape: {multi_mask.shape}")
    print(f"Unique classes: {np.unique(multi_mask)}")
    
    # Validate mask
    validation = converter.validate_mask(multi_mask)
    print(f"\nValidation results:")
    print(f"Is valid: {validation['is_valid']}")
    print(f"Errors: {validation['errors']}")
    print(f"Warnings: {validation['warnings']}")
    print(f"Class counts: {validation['statistics']['class_counts']}")
    
    # Test batch processing
    print("\nTesting batch processing...")
    batch_converter = BatchPolygonConverter(converter, max_workers=2)
    
    batch_data = [
        (1, test_annotations[:1]),
        (2, test_annotations[1:])
    ]
    image_sizes = {1: image_size, 2: image_size}
    
    batch_results = batch_converter.process_image_batch(
        batch_data, image_sizes, category_mapping
    )
    
    print(f"Batch results: {len(batch_results)} masks generated")
    for image_id, batch_mask in batch_results.items():
        print(f"  Image {image_id}: {batch_mask.shape}, classes {np.unique(batch_mask)}")
    
    print("\n✅ Polygon to mask conversion test completed successfully!")