#!/usr/bin/env python3
import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import cv2
import matplotlib.pyplot as plt

# Add src to path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

from data.mvtec_dataset import MVTecD2SDataset  # noqa: E402


def build_palette(num_classes: int) -> np.ndarray:
    rng = np.random.default_rng(12345)
    palette = rng.integers(0, 256, size=(num_classes + 1, 3), dtype=np.uint8)
    palette[0] = np.array([0, 0, 0], dtype=np.uint8)  # background = black
    return palette


def tensor_image_to_uint8(image_tensor: torch.Tensor) -> np.ndarray:
    # image_tensor: [C,H,W], float 0..1
    image = image_tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    image = (image * 255.0).astype(np.uint8)
    return image


def overlay_mask(image_bgr: np.ndarray, mask: np.ndarray, palette: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    # image_bgr: HxWx3 (uint8) in BGR
    # mask: HxW (int)
    color_mask = palette[np.clip(mask, 0, palette.shape[0] - 1)]  # RGB
    color_mask_bgr = color_mask[:, :, ::-1]  # to BGR for OpenCV blending
    overlay = cv2.addWeighted(image_bgr, 1.0 - alpha, color_mask_bgr, alpha, 0)
    return overlay


def main():
    parser = argparse.ArgumentParser(description='Visualize 3x3 random samples with masks')
    parser.add_argument('--dataset', type=str, default='dataset/mvtec-d2s', help='Path to COCO-style dataset root')
    parser.add_argument('--split', type=str, default='val', choices=['train', 'val'], help='Dataset split')
    parser.add_argument('--num', type=int, default=9, help='Number of samples to visualize (will make a grid)')
    parser.add_argument('--image-size', type=int, default=640, help='Resize size (square)')
    parser.add_argument('--output', type=str, default='tests/outputs/vis_grid.png', help='Output image path')
    args = parser.parse_args()

    ds = MVTecD2SDataset(
        data_root=args.dataset,
        split=args.split,
        image_size=(args.image_size, args.image_size),
        transforms=None  # use default resize + 0..1 scaling
    )

    n = min(args.num, len(ds))
    indices = random.sample(range(len(ds)), k=n)

    # Prepare grid dims (3x3 by default)
    grid = int(np.ceil(np.sqrt(n)))
    palette = build_palette(getattr(ds, 'num_classes', 62))

    plt.figure(figsize=(grid * 4, grid * 4))
    for i, idx in enumerate(indices):
        item = ds[idx]
        image_t = item['image']  # [C,H,W]
        mask_t = item['mask']    # [H,W]

        image = tensor_image_to_uint8(image_t)
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        mask = mask_t.detach().cpu().numpy().astype(np.int32)

        overlay = overlay_mask(image_bgr, mask, palette, alpha=0.35)
        overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

        ax = plt.subplot(grid, grid, i + 1)
        ax.imshow(overlay_rgb)
        ax.set_title(f"{args.split} idx={idx}")
        ax.axis('off')

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.output, dpi=150, bbox_inches='tight')
    print(f"Saved visualization grid to: {args.output}")


if __name__ == '__main__':
    main()


