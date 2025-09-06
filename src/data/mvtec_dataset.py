"""
MVTec-D2S Dataset Loader

This module implements the data loader for MVTec-D2S (Densely Segmented Supermarket)
dataset, handling 62-class product segmentation with polygon annotations.

Dataset Structure:
- Images: RGB product images (variable sizes)
- Annotations: COCO-format JSON with polygon segmentation masks
- Classes: 62 product categories for semantic segmentation

Key Features:
- Efficient polygon-to-mask conversion
- Multi-scale data augmentation
- Memory-optimized loading for large images
- Support for train/validation splits
"""

import torch
import os as _os
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
import random as _random
import logging
from PIL import Image

# Disable Albumentations online version check to avoid noisy warnings
_os.environ.setdefault("ALBUMENTATIONS_DISABLE_VERSION_CHECK", "1")
import albumentations as A
from albumentations.pytorch import ToTensorV2
import pycocotools.mask as maskUtils
from pycocotools.coco import COCO

logger = logging.getLogger(__name__)


class MVTecD2SDataset(Dataset):
    """
    MVTec-D2S Dataset for semantic segmentation
    
    This dataset loader handles the MVTec-D2S (Densely Segmented Supermarket)
    dataset with 60 product classes and polygon annotations.
    
    Args:
        data_root: Root directory of MVTec-D2S dataset
        split: Dataset split ('train' or 'val')
        image_size: Target image size (height, width)
        num_classes: Number of segmentation classes (default: 62)
        transforms: Data augmentation transforms
        return_polygons: Whether to return original polygon annotations
        
    Dataset Structure:
        data_root/
        ├── images/
        │   ├── train/
        │   └── val/
        └── annotations/
            ├── instances_train.json
            └── instances_val.json
    """
    
    def __init__(self,
                 data_root: str,
                 split: str = 'train',
                 image_size: Tuple[int, int] = (640, 640),
                 num_classes: int = 60,
                 transforms: Optional[A.Compose] = None,
                 return_polygons: bool = False,
                 min_area: int = 100,
                 augmentation: Optional[Dict[str, Any]] = None):
        
        self.data_root = Path(data_root)
        self.split = split
        self.image_size = image_size
        self.num_classes = num_classes
        self.transforms = transforms
        self.return_polygons = return_polygons
        self.min_area = min_area
        self.augmentation: Dict[str, Any] = augmentation or {}
        self._is_training: bool = (self.split == 'train')
        
        # Validate dataset structure
        self._validate_dataset_structure()
        
        # Load COCO annotations
        annotation_file = self.data_root / 'annotations' / f'instances_{split}.json'
        self.coco = COCO(str(annotation_file))
        
        # Get image IDs and build category mapping
        self.image_ids = list(self.coco.imgs.keys())
        self.category_mapping = self._build_category_mapping()
        
        logger.info(f"Loaded MVTec-D2S {split} split with {len(self.image_ids)} images")
        logger.info(f"Found {len(self.category_mapping)} categories")
        
    def _validate_dataset_structure(self):
        """Validate MVTec-D2S dataset structure"""
        required_dirs = [
            self.data_root / 'images' / self.split,
            self.data_root / 'annotations'
        ]
        
        for dir_path in required_dirs:
            if not dir_path.exists():
                raise FileNotFoundError(f"Required directory not found: {dir_path}")
        
        annotation_file = self.data_root / 'annotations' / f'instances_{self.split}.json'
        if not annotation_file.exists():
            raise FileNotFoundError(f"Annotation file not found: {annotation_file}")
    
    def _build_category_mapping(self) -> Dict[int, int]:
        """
        Build mapping from COCO category IDs to continuous class indices
        
        Returns:
            Dictionary mapping COCO category ID to class index (0-based)
        """
        categories = self.coco.loadCats(self.coco.getCatIds())
        
        # Sort categories by ID for consistent mapping
        categories = sorted(categories, key=lambda x: x['id'])
        
        # Create mapping: COCO category ID -> continuous class index
        category_mapping = {}
        for idx, cat in enumerate(categories):
            category_mapping[cat['id']] = idx
            
        # Validate we have expected number of classes
        if len(category_mapping) != self.num_classes:
            logger.warning(f"Expected {self.num_classes} classes, found {len(category_mapping)}")
            
        return category_mapping
    
    def _load_image(self, image_id: int) -> np.ndarray:
        """Load and preprocess image"""
        img_info = self.coco.imgs[image_id]
        img_path = self.data_root / 'images' / self.split / img_info['file_name']
        
        if not img_path.exists():
            raise FileNotFoundError(f"Image file not found: {img_path}")
            
        # Load image with OpenCV for better performance
        image = cv2.imread(str(img_path))
        if image is None:
            raise ValueError(f"Failed to load image: {img_path}")
            
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        return image
    
    def _create_segmentation_mask(self, image_id: int, image_shape: Tuple[int, int]) -> np.ndarray:
        """
        Create segmentation mask from COCO polygon annotations
        
        Args:
            image_id: COCO image ID
            image_shape: Image shape (height, width)
            
        Returns:
            Segmentation mask with class indices [H, W]
        """
        height, width = image_shape
        
        # Initialize mask with background class (0)
        mask = np.zeros((height, width), dtype=np.uint8)
        
        # Get all annotations for this image
        ann_ids = self.coco.getAnnIds(imgIds=image_id)
        anns = self.coco.loadAnns(ann_ids)
        
        # Sort annotations by area (larger objects first to avoid overlap issues)
        anns = sorted(anns, key=lambda x: x.get('area', 0), reverse=True)
        
        for ann in anns:
            # Skip small objects
            if ann.get('area', 0) < self.min_area:
                continue
                
            # Get class index
            category_id = ann['category_id']
            if category_id not in self.category_mapping:
                logger.warning(f"Unknown category ID: {category_id}")
                continue
                
            class_idx = self.category_mapping[category_id] + 1  # +1 for background class
            
            # Convert polygon to mask
            if 'segmentation' in ann and isinstance(ann['segmentation'], list):
                # Polygon segmentation
                for seg in ann['segmentation']:
                    if len(seg) < 6:  # Need at least 3 points (6 coordinates)
                        continue
                        
                    # Reshape to polygon format
                    polygon = np.array(seg).reshape(-1, 2)
                    
                    # Create mask from polygon
                    cv2.fillPoly(mask, [polygon.astype(np.int32)], class_idx)
                    
            elif 'segmentation' in ann and isinstance(ann['segmentation'], dict):
                # RLE segmentation (compressed)
                rle = ann['segmentation']
                binary_mask = maskUtils.decode(rle)
                mask[binary_mask == 1] = class_idx
        
        return mask
    
    def _get_class_weights(self) -> np.ndarray:
        """Calculate class weights for balanced training"""
        class_counts = np.zeros(self.num_classes + 1)  # +1 for background
        
        # Count pixels for each class across dataset
        for idx in range(len(self)):
            if idx % 100 == 0:
                logger.info(f"Computing class weights: {idx}/{len(self)}")
                
            try:
                # Load mask without transforms to get true distribution
                image_id = self.image_ids[idx]
                img_info = self.coco.imgs[image_id]
                image_shape = (img_info['height'], img_info['width'])
                mask = self._create_segmentation_mask(image_id, image_shape)
                
                # Count pixels for each class
                unique_classes, counts = np.unique(mask, return_counts=True)
                for cls, count in zip(unique_classes, counts):
                    if cls < len(class_counts):
                        class_counts[cls] += count
                        
            except Exception as e:
                logger.warning(f"Error processing image {idx}: {str(e)}")
                continue
        
        # Calculate inverse frequency weights
        total_pixels = np.sum(class_counts)
        class_weights = total_pixels / (class_counts + 1e-6)  # Avoid division by zero
        
        # Normalize weights
        class_weights = class_weights / np.sum(class_weights) * len(class_weights)
        
        return class_weights.astype(np.float32)
    
    def __len__(self) -> int:
        return len(self.image_ids)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get dataset item
        
        Returns:
            Dictionary containing:
            - 'image': RGB image tensor [C, H, W]
            - 'mask': Segmentation mask tensor [H, W] with class indices
            - 'image_id': Original image ID
            - 'polygons': Original polygon annotations (if return_polygons=True)
        """
        try:
            image_id = self.image_ids[idx]
            
            # Load image
            image = self._load_image(image_id)
            original_shape = image.shape[:2]  # (H, W)
            
            # Create segmentation mask
            mask = self._create_segmentation_mask(image_id, original_shape)
            
            # Optional CutMix before transforms
            try:
                cutmix_prob = float(self.augmentation.get('cutmix_prob', 0.0))
            except Exception:
                cutmix_prob = 0.0
            if self._is_training and cutmix_prob > 0.0 and _random.random() < cutmix_prob:
                try:
                    image, mask = self._apply_cutmix(image, mask)
                except Exception as _e:
                    logger.debug(f"CutMix skipped due to error: {str(_e)}")

            # Prepare return dictionary
            item = {
                'image': image,
                'mask': mask,
                'image_id': image_id
            }
            
            # Add polygon annotations if requested
            if self.return_polygons:
                ann_ids = self.coco.getAnnIds(imgIds=image_id)
                anns = self.coco.loadAnns(ann_ids)
                item['polygons'] = anns
            
            # Apply transforms
            if self.transforms:
                # Albumentations format
                transformed = self.transforms(image=image, mask=mask)
                item['image'] = transformed['image']
                # Ensure target dtype Long for CrossEntropy
                m = transformed['mask']
                try:
                    item['mask'] = m.long() if hasattr(m, 'long') else torch.from_numpy(m).long()
                except Exception:
                    item['mask'] = torch.as_tensor(m, dtype=torch.long)
            else:
                # Default: resize to target size and convert to tensor
                image_resized = cv2.resize(image, self.image_size[::-1])  # (W, H)
                mask_resized = cv2.resize(mask, self.image_size[::-1], interpolation=cv2.INTER_NEAREST)
                
                # Convert to tensors
                item['image'] = torch.from_numpy(image_resized).permute(2, 0, 1).float() / 255.0
                item['mask'] = torch.from_numpy(mask_resized).long()
            
            return item
            
        except Exception as e:
            logger.error(f"Error loading item {idx} (image_id: {self.image_ids[idx]}): {str(e)}")
            # Return a dummy item to avoid training interruption
            return self._get_dummy_item()
    
    def _get_dummy_item(self) -> Dict[str, Any]:
        """Get dummy item for error recovery"""
        dummy_image = torch.zeros(3, *self.image_size, dtype=torch.float32)
        dummy_mask = torch.zeros(self.image_size, dtype=torch.long)
        
        return {
            'image': dummy_image,
            'mask': dummy_mask,
            'image_id': -1
        }

    def _apply_cutmix(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply CutMix using a randomly selected second sample from the same split."""
        if len(self.image_ids) < 2:
            return image, mask
        # sample a different index
        base_idx = _random.randrange(0, len(self.image_ids))
        j = base_idx if base_idx != 0 else (1 if len(self.image_ids) > 1 else 0)
        j_image_id = self.image_ids[j]
        j_info = self.coco.imgs[j_image_id]
        j_image = self._load_image(j_image_id)
        j_mask = self._create_segmentation_mask(j_image_id, (j_info['height'], j_info['width']))

        H, W = image.shape[:2]
        if j_image.shape[:2] != (H, W):
            j_image = cv2.resize(j_image, (W, H))
            j_mask = cv2.resize(j_mask, (W, H), interpolation=cv2.INTER_NEAREST)

        lam = _random.random()
        cut_rat = np.sqrt(1.0 - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)
        cx = _random.randint(0, W)
        cy = _random.randint(0, H)
        x1 = np.clip(cx - cut_w // 2, 0, W)
        y1 = np.clip(cy - cut_h // 2, 0, H)
        x2 = np.clip(cx + cut_w // 2, 0, W)
        y2 = np.clip(cy + cut_h // 2, 0, H)
        if x2 <= x1 or y2 <= y1:
            return image, mask

        mixed_image = image.copy()
        mixed_mask = mask.copy()
        mixed_image[y1:y2, x1:x2] = j_image[y1:y2, x1:x2]
        mixed_mask[y1:y2, x1:x2] = j_mask[y1:y2, x1:x2]
        return mixed_image, mixed_mask
    
    def get_class_names(self) -> List[str]:
        """Get list of class names"""
        categories = self.coco.loadCats(self.coco.getCatIds())
        categories = sorted(categories, key=lambda x: x['id'])
        
        class_names = ['background'] + [cat['name'] for cat in categories]
        return class_names
    
    def visualize_sample(self, idx: int, save_path: Optional[str] = None) -> None:
        """Visualize a dataset sample with overlaid mask"""
        import matplotlib.pyplot as plt
        
        item = self[idx]
        image = item['image']
        mask = item['mask']
        
        # Convert tensor to numpy if needed
        if torch.is_tensor(image):
            image = image.permute(1, 2, 0).numpy()
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
        
        if torch.is_tensor(mask):
            mask = mask.numpy()
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(image)
        axes[0].set_title(f'Image (ID: {item["image_id"]})')
        axes[0].axis('off')
        
        # Segmentation mask
        axes[1].imshow(mask, cmap='tab20')
        axes[1].set_title('Segmentation Mask')
        axes[1].axis('off')
        
        # Overlay
        overlay = image.copy()
        colored_mask = plt.cm.tab20(mask / self.num_classes)[:, :, :3]
        overlay = cv2.addWeighted(overlay, 0.7, (colored_mask * 255).astype(np.uint8), 0.3, 0)
        axes[2].imshow(overlay)
        axes[2].set_title('Overlay')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Visualization saved to: {save_path}")
        else:
            plt.show()
        
        plt.close()


def create_mvtec_transforms(image_size: Tuple[int, int] = (640, 640),
                          is_training: bool = True,
                          augmentation: Optional[Dict[str, Any]] = None) -> A.Compose:
    """
    Create optimized data transforms for MVTec-D2S training
    
    Args:
        image_size: Target image size (height, width)
        is_training: Whether to apply training augmentations
        
    Returns:
        Albumentations composition
    """
    if is_training:
        augmentation = augmentation or {}
        geometric_prob = float(augmentation.get('geometric_prob', 0.5))
        photometric_prob = float(augmentation.get('photometric_prob', 0.3))
        multi_scale_training = bool(augmentation.get('multi_scale_training', False))
        scale_range = augmentation.get('scale_range', [0.8, 1.2])
        if not isinstance(scale_range, (list, tuple)) or len(scale_range) != 2:
            scale_range = [0.8, 1.2]

        base_geo = []
        if multi_scale_training:
            base_geo.append(A.RandomResizedCrop(height=image_size[0], width=image_size[1], scale=(float(scale_range[0]), float(scale_range[1])), ratio=(0.9, 1.1), p=1.0))
        else:
            base_geo.append(A.Resize(image_size[0], image_size[1]))
        base_geo.extend([
            A.RandomRotate90(p=min(0.3, geometric_prob)),
            A.HorizontalFlip(p=min(0.5, geometric_prob))
        ])

        photo = A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=1.0),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=1.0),
            A.RandomGamma(gamma_limit=(80, 120), p=1.0),
        ], p=photometric_prob)

        noise_blur = A.OneOf([
            A.GaussNoise(var_limit=(10, 50), p=1.0),
            A.GaussianBlur(blur_limit=3, p=1.0),
        ], p=0.2)

        transforms = A.Compose([
            *base_geo,
            photo,
            noise_blur,
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
    else:
        # Validation transforms
        transforms = A.Compose([
            A.Resize(image_size[0], image_size[1]),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
    
    return transforms


def create_mvtec_dataloader(data_root: str,
                           split: str = 'train',
                           batch_size: int = 8,
                           num_workers: int = 4,
                           image_size: Tuple[int, int] = (640, 640),
                           shuffle: Optional[bool] = None,
                           pin_memory: bool = True,
                           **dataset_kwargs) -> DataLoader:
    """
    Create MVTec-D2S DataLoader
    
    Args:
        data_root: Root directory of dataset
        split: Dataset split ('train' or 'val')
        batch_size: Batch size
        num_workers: Number of data loading workers
        image_size: Target image size
        shuffle: Whether to shuffle data (default: True for train, False for val)
        pin_memory: Whether to use pinned memory
        **dataset_kwargs: Additional dataset arguments
        
    Returns:
        Configured DataLoader
    """
    is_training = split == 'train'
    if shuffle is None:
        shuffle = is_training
    
    # Create transforms
    augmentation_cfg = dataset_kwargs.get('augmentation', None)
    transforms = create_mvtec_transforms(image_size, is_training, augmentation_cfg)
    
    # Create dataset
    dataset = MVTecD2SDataset(
        data_root=data_root,
        split=split,
        image_size=image_size,
        transforms=transforms,
        **dataset_kwargs
    )
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=is_training,  # Drop last batch for training to ensure consistent batch size
        persistent_workers=num_workers > 0
    )
    
    return dataloader


def create_mvtec_dataloaders(
    dataset_path: str,
    batch_size: int = 8,
    num_workers: int = 4,
    image_size: Tuple[int, int] = (640, 640),
    distributed: bool = False,
    pin_memory: bool = True,
    train_split: str = 'train',
    val_split: str = 'val',
    **dataset_kwargs
):
    """Create train and validation dataloaders for MVTec-D2S.

    Args:
        dataset_path: Root path to dataset (expects COCO-style structure)
        batch_size: Train batch size
        num_workers: Dataloader workers
        image_size: (H, W)
        distributed: If true, shuffling handled by sampler externally
        pin_memory: Pin memory for speed
        train_split: Name of train split directory
        val_split: Name of val split directory
        **dataset_kwargs: Forwarded to dataset

    Returns:
        (train_loader, val_loader)
    """
    # Sanitize dataset kwargs: only allow ctor-supported keys
    allowed_dataset_keys = {
        'num_classes', 'return_polygons', 'min_area', 'augmentation'
    }
    sanitized_kwargs = {k: v for k, v in dataset_kwargs.items() if k in allowed_dataset_keys}

    # Train loader
    train_loader = create_mvtec_dataloader(
        data_root=dataset_path,
        split=train_split,
        batch_size=batch_size,
        num_workers=num_workers,
        image_size=image_size,
        shuffle=not distributed,
        pin_memory=pin_memory,
        **sanitized_kwargs
    )

    # Val loader
    val_loader = create_mvtec_dataloader(
        data_root=dataset_path,
        split=val_split,
        batch_size=dataset_kwargs.get('val_batch_size', batch_size),
        num_workers=num_workers,
        image_size=image_size,
        shuffle=False,
        pin_memory=pin_memory,
        **sanitized_kwargs
    )

    return train_loader, val_loader


# Test and validation code
if __name__ == "__main__":
    # Test MVTec-D2S dataset loading
    data_root = "/path/to/mvtec-d2s"  # Update this path
    
    if Path(data_root).exists():
        print(f"Testing MVTec-D2S Dataset Loader")
        print(f"Dataset root: {data_root}")
        
        # Test dataset
        dataset = MVTecD2SDataset(
            data_root=data_root,
            split='train',
            image_size=(640, 640),
            transforms=create_mvtec_transforms((640, 640), is_training=True)
        )
        
        print(f"Dataset size: {len(dataset)}")
        print(f"Number of classes: {dataset.num_classes}")
        print(f"Class names: {dataset.get_class_names()[:10]}...")  # Show first 10
        
        # Test sample loading
        sample = dataset[0]
        print(f"\nSample shapes:")
        print(f"Image: {sample['image'].shape}")
        print(f"Mask: {sample['mask'].shape}")
        print(f"Image ID: {sample['image_id']}")
        
        # Test dataloader
        dataloader = create_mvtec_dataloader(
            data_root=data_root,
            split='train',
            batch_size=2,
            num_workers=2
        )
        
        # Test batch loading
        batch = next(iter(dataloader))
        print(f"\nBatch shapes:")
        print(f"Images: {batch['image'].shape}")
        print(f"Masks: {batch['mask'].shape}")
        print(f"Image IDs: {batch['image_id']}")
        
        print("\n✅ MVTec-D2S dataset loader test completed successfully!")
        
        # Optionally visualize sample
        # dataset.visualize_sample(0, save_path='sample_visualization.png')
    
    else:
        print(f"⚠️  Dataset path not found: {data_root}")
        print("Please update the data_root path to test the dataset loader")