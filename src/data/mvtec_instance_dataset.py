"""
MVTec-D2S Instance Segmentation Dataset (COCO format)

Returns per-image:
- image: FloatTensor [3,H,W] normalized to ImageNet stats
- masks: BoolTensor/LongTensor [N,H,W] of instance masks
- labels: LongTensor [N] category indices (0..num_classes-1)
- image_id: int
"""

from __future__ import annotations

import os as _os
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import json

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import cv2
import random

# Disable Albumentations online version check to avoid noisy warnings
_os.environ.setdefault("ALBUMENTATIONS_DISABLE_VERSION_CHECK", "1")
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pycocotools.coco import COCO
import pycocotools.mask as maskUtils


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class MVTecInstanceDataset(Dataset):
    def __init__(self,
                 data_root: str,
                 split: str = 'train',
                 image_size: Tuple[int, int] = (640, 640),
                 num_classes: int = 60,
                 min_area: int = 50,
                 augmentation: Optional[Dict[str, Any]] = None):
        self.data_root = Path(data_root)
        self.split = split
        self.image_size = image_size
        self.num_classes = num_classes
        self.min_area = min_area
        self.is_training = (split == 'train')
        self.augmentation = augmentation or {}

        ann_path = self.data_root / 'annotations' / f'instances_{split}.json'
        if not ann_path.exists():
            raise FileNotFoundError(f"Annotation file not found: {ann_path}")
        self.coco = COCO(str(ann_path))
        self.image_ids = list(self.coco.imgs.keys())
        # Build category id mapping (COCO cat id -> 0..num_classes-1 sorted by id)
        cats = self.coco.loadCats(self.coco.getCatIds())
        cats = sorted(cats, key=lambda c: c['id'])
        self.catid_to_idx = {c['id']: i for i, c in enumerate(cats)}
        self.idx_to_catid = {i: c['id'] for i, c in enumerate(cats)}

        self.transforms = self._build_transforms()
        self.copy_paste_cfg = None
        self.copy_paste_pool: List[Dict[str, Any]] = []
        if self.is_training:
            cp_cfg = self.augmentation.get('copy_paste')
            if isinstance(cp_cfg, dict) and float(cp_cfg.get('prob', 0.0)) > 0.0:
                self.copy_paste_cfg = cp_cfg
                self.copy_paste_pool = self._build_copy_paste_pool(cp_cfg)

    def _build_transforms(self) -> A.Compose:
        H, W = self.image_size
        aug = self.augmentation
        multi_scale = bool(aug.get('multi_scale_training', False))
        scale_range = aug.get('scale_range', [0.8, 1.2])
        if not isinstance(scale_range, (list, tuple)) or len(scale_range) != 2:
            scale_range = [0.8, 1.2]
        geometric_prob = float(aug.get('geometric_prob', 0.5))
        photometric_prob = float(aug.get('photometric_prob', 0.3))
        occlusion_prob = float(aug.get('occlusion_prob', 0.0))
        cutout_holes = int(aug.get('cutout_holes', 6))
        cutout_size = aug.get('cutout_size', [0.05, 0.2])
        if not isinstance(cutout_size, (list, tuple)) or len(cutout_size) != 2:
            cutout_size = [0.05, 0.2]

        if self.is_training:
            geos = []
            if multi_scale:
                geos.append(A.RandomResizedCrop(size=(H, W), scale=(float(scale_range[0]), float(scale_range[1])), ratio=(0.9,1.1), p=1.0))
            else:
                geos.append(A.Resize(H, W))
            geos.extend([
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
            occlusion = None
            if occlusion_prob > 0.0:
                occlusion_transforms = []
                if hasattr(A, "Cutout"):
                    occlusion_transforms.append(
                        A.Cutout(
                            num_holes=cutout_holes,
                            max_h_size=int(cutout_size[1] * H),
                            max_w_size=int(cutout_size[1] * W),
                            fill_value=0,
                            p=1.0,
                        )
                    )
                occlusion_transforms.append(
                    A.CoarseDropout(
                        max_holes=cutout_holes * 2,
                        max_height=cutout_size[1],
                        max_width=cutout_size[1],
                        min_height=cutout_size[0],
                        min_width=cutout_size[0],
                        fill_value=0,
                        p=1.0,
                    )
                )
                occlusion = A.OneOf(occlusion_transforms, p=occlusion_prob)

            pipeline = [*geos]
            if occlusion is not None:
                pipeline.append(occlusion)
            pipeline.extend([
                photo,
                noise_blur,
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2()
            ])
            return A.Compose(pipeline, is_check_shapes=False)
        else:
            return A.Compose([
                A.Resize(H, W),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2()
            ], is_check_shapes=False)

    def __len__(self) -> int:
        return len(self.image_ids)

    def _load_image(self, image_id: int) -> np.ndarray:
        info = self.coco.imgs[image_id]
        img_path = self.data_root / 'images' / self.split / info['file_name']
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def _instances_from_anns(self, image_id: int, image_shape: Tuple[int,int]) -> Tuple[List[np.ndarray], List[int]]:
        ann_ids = self.coco.getAnnIds(imgIds=image_id)
        anns = self.coco.loadAnns(ann_ids)
        masks: List[np.ndarray] = []
        labels: List[int] = []
        H, W = image_shape
        for ann in anns:
            if ann.get('area', 0) < self.min_area:
                continue
            cat = ann['category_id']
            # map to 0..num_classes-1 by sorting cats
            # rely on loader to remap consistently using coco cat order
            # here use cat id as-is; trainer/evaluator will interpret via categories
            if isinstance(ann.get('segmentation'), list):
                rles = maskUtils.frPyObjects(ann['segmentation'], H, W)
                rle = maskUtils.merge(rles)
            else:
                rle = ann['segmentation']
            m = maskUtils.decode(rle).astype(np.uint8)
            if m.sum() < self.min_area:
                continue
            masks.append(m)
            labels.append(self.catid_to_idx.get(cat, 0))
        return masks, labels

    def _build_copy_paste_pool(self, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        pool: List[Dict[str, Any]] = []
        pool_size = int(cfg.get('pool_size', 500))
        min_area = int(cfg.get('min_area', 0))
        if pool_size <= 0:
            return pool

        indices = np.random.permutation(len(self.image_ids))
        for idx in indices:
            image_id = self.image_ids[int(idx)]
            img = self._load_image(image_id)
            masks, labels = self._instances_from_anns(image_id, img.shape[:2])
            for mask, label in zip(masks, labels):
                if mask.sum() < min_area:
                    continue
                mask_uint8 = mask.astype(np.uint8)
                x, y, w, h = cv2.boundingRect(mask_uint8)
                if w <= 0 or h <= 0:
                    continue
                crop_img = img[y:y+h, x:x+w].copy()
                crop_mask = mask_uint8[y:y+h, x:x+w].copy()
                if crop_mask.sum() < min_area:
                    continue
                pool.append({'image': crop_img, 'mask': crop_mask, 'label': label})
                if len(pool) >= pool_size:
                    return pool
        return pool

    def _apply_copy_paste(
        self,
        img: np.ndarray,
        masks: List[np.ndarray],
        labels: List[int],
    ) -> Tuple[np.ndarray, List[np.ndarray], List[int]]:
        cfg = self.copy_paste_cfg or {}
        if random.random() >= float(cfg.get('prob', 0.0)):
            return img, masks, labels
        if not self.copy_paste_pool:
            return img, masks, labels

        H, W = img.shape[:2]
        max_paste = max(1, int(cfg.get('max_paste', 1)))
        scale_range = cfg.get('scale_range', [0.8, 1.2])
        if not isinstance(scale_range, (list, tuple)) or len(scale_range) != 2:
            scale_range = [0.8, 1.2]
        min_area = int(cfg.get('min_area', 0))
        mix_categories = bool(cfg.get('mix_categories', True))
        min_aspect_ratio = float(cfg.get('min_aspect_ratio', 0.2))
        max_aspect_ratio = float(cfg.get('max_aspect_ratio', 5.0))
        max_area_ratio = float(cfg.get('max_area_ratio', 1.0))

        masks = list(masks)
        labels = list(labels)
        pasted = 0
        attempts = 0
        max_attempts = max_paste * 5

        while pasted < max_paste and attempts < max_attempts:
            donor = random.choice(self.copy_paste_pool)
            attempts += 1

            if not mix_categories and donor['label'] not in labels:
                continue

            d_img = donor['image']
            d_mask = donor['mask']

            scale = random.uniform(scale_range[0], scale_range[1])
            new_w = max(1, int(d_img.shape[1] * scale))
            new_h = max(1, int(d_img.shape[0] * scale))
            pasted_img = cv2.resize(d_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            pasted_mask = cv2.resize(d_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

            if pasted_mask.sum() < min_area:
                continue

            aspect = new_w / max(new_h, 1)
            if aspect < min_aspect_ratio or aspect > max_aspect_ratio:
                continue

            if random.random() < 0.5:
                pasted_img = cv2.flip(pasted_img, 1)
                pasted_mask = cv2.flip(pasted_mask, 1)

            if new_w >= W or new_h >= H:
                continue

            x0 = random.randint(0, W - new_w)
            y0 = random.randint(0, H - new_h)

            region = img[y0:y0+new_h, x0:x0+new_w]
            mask_bool = pasted_mask.astype(bool)
            if mask_bool.sum() < min_area:
                continue

            new_mask = np.zeros((H, W), dtype=np.uint8)
            new_mask[y0:y0+new_h, x0:x0+new_w] = mask_bool.astype(np.uint8)

            if 0 < max_area_ratio < 1.0:
                if new_mask.sum() > max_area_ratio * (H * W):
                    continue

            # Skip if new mask overlaps too much with existing ones
            overlap_thresh = float(cfg.get('overlap_iou_threshold', 0.1))
            if overlap_thresh > 0:
                new_mask_bool = new_mask.astype(bool)
                conflict = False
                for existing in masks:
                    existing_bool = np.asarray(existing).astype(bool)
                    inter = np.logical_and(existing_bool, new_mask_bool).sum()
                    if inter == 0:
                        continue
                    union = existing_bool.sum() + new_mask_bool.sum() - inter
                    if union <= 0:
                        continue
                    if inter / union > overlap_thresh:
                        conflict = True
                        break
                if conflict:
                    continue

            np.copyto(region, pasted_img, where=mask_bool[..., None])

            masks.append(new_mask)
            labels.append(donor['label'])
            pasted += 1

        return img, masks, labels

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        image_id = self.image_ids[idx]
        img = self._load_image(image_id)
        H, W = img.shape[:2]
        masks, labels = self._instances_from_anns(image_id, (H, W))

        if self.copy_paste_cfg and self.copy_paste_pool and len(masks) > 0:
            img, masks, labels = self._apply_copy_paste(img, masks, labels)

        # Albumentations supports list of masks under key 'masks'
        if self.transforms and len(masks) > 0:
            transformed = self.transforms(image=img, masks=masks)
            img_t = transformed['image']  # [3,H,W] float
            masks_t = transformed['masks']
        else:
            img_r = cv2.resize(img, (self.image_size[1], self.image_size[0]))
            img_r = img_r.astype(np.float32) / 255.0
            img_r = (img_r - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
            img_t = torch.from_numpy(img_r).permute(2,0,1).float()
            masks_t = [cv2.resize(m, (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_NEAREST) for m in masks]

        if len(masks_t) == 0:
            # Return empty targets if no instances
            target_masks = torch.zeros((0, self.image_size[0], self.image_size[1]), dtype=torch.uint8)
            target_labels = torch.zeros((0,), dtype=torch.long)
        else:
            # masks_t may already be tensors when using ToTensorV2
            proc = []
            for m in masks_t:
                if isinstance(m, torch.Tensor):
                    t = (m > 0).to(torch.uint8)
                else:
                    t = torch.from_numpy((m > 0).astype(np.uint8))
                proc.append(t)
            target_masks = torch.stack(proc, dim=0)
            target_labels = torch.tensor(labels, dtype=torch.long)

        return {
            'image': img_t,
            'masks': target_masks,
            'labels': target_labels,
            'image_id': image_id,
            'catid_map': self.idx_to_catid,
            'orig_size': (H, W)
        }


def instance_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Global collate function for instance segmentation data that can be pickled"""
    images = torch.stack([b['image'] for b in batch], dim=0)
    masks = [b['masks'] for b in batch]
    labels = [b['labels'] for b in batch]
    image_id = [b['image_id'] for b in batch]
    # Preserve category id mapping for COCO eval
    catid_map = batch[0].get('catid_map', None)
    orig_size = [b.get('orig_size') for b in batch]
    return {'image': images, 'masks': masks, 'labels': labels, 'image_id': image_id, 'catid_map': catid_map, 'orig_size': orig_size}


def create_instance_dataloader(data_root: str,
                               split: str = 'train',
                               batch_size: int = 4,
                               num_workers: int = 4,
                               image_size: Tuple[int,int] = (640,640),
                               shuffle: Optional[bool] = None,
                               augmentation: Optional[Dict[str, Any]] = None) -> DataLoader:
    is_training = (split == 'train')
    if shuffle is None:
        shuffle = is_training
    dataset = MVTecInstanceDataset(
        data_root=data_root,
        split=split,
        image_size=image_size,
        augmentation=augmentation
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=is_training,
        persistent_workers=num_workers > 0,
        collate_fn=instance_collate_fn
    )


def create_instance_dataloaders(dataset_path: str,
                                batch_size: int = 4,
                                num_workers: int = 4,
                                image_size: Tuple[int,int] = (640,640),
                                distributed: bool = False,
                                **dataset_kwargs):
    aug = dataset_kwargs.get('augmentation', None)
    train_loader = create_instance_dataloader(dataset_path, 'train', batch_size, num_workers, image_size, shuffle=not distributed, augmentation=aug)
    val_loader = create_instance_dataloader(dataset_path, 'val', batch_size, num_workers, image_size, shuffle=False, augmentation=aug)
    return train_loader, val_loader
