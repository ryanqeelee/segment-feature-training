#!/usr/bin/env python3
import os
from pathlib import Path
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
import sys

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / 'src'))

from data.mvtec_instance_dataset import MVTecInstanceDataset

def color_map(k: int):
    import colorsys
    h = (k * 0.61803398875) % 1.0
    r,g,b = colorsys.hsv_to_rgb(h, 0.9, 1.0)
    return int(r*255), int(g*255), int(b*255)

def main():
    dataset_path = str(project_root / 'dataset/mvtec-d2s')
    ds = MVTecInstanceDataset(dataset_path, split='train', image_size=(640,640), augmentation=None)
    idxs = random.sample(range(len(ds)), 9)
    fig, axes = plt.subplots(3,3, figsize=(12,12))
    axes = axes.flatten()
    for ax, i in zip(axes, idxs):
        item = ds[i]
        img = item['image']
        if hasattr(img, 'permute'):
            img = img.permute(1,2,0).numpy()
            if img.max() <= 1.0:
                img = (img * 255).astype(np.uint8)
        masks = item['masks'].numpy() if hasattr(item['masks'], 'numpy') else item['masks']
        overlay = img.copy()
        for k in range(masks.shape[0]):
            color = color_map(k+1)
            m = masks[k].astype(bool)
            overlay[m] = (0.5*overlay[m] + 0.5*np.array(color)).astype(np.uint8)
        # boundaries
        if masks.shape[0] > 0:
            fg = (masks.sum(0) > 0).astype(np.uint8)*255
            bd = cv2.morphologyEx(fg, cv2.MORPH_GRADIENT, np.ones((3,3),np.uint8))
            overlay = np.where(np.dstack([bd>0]*3), np.array([255,255,255], dtype=np.uint8), overlay)
        ax.imshow(overlay)
        ax.set_title(f"ID {item['image_id']} | {masks.shape[0]} inst", fontsize=9)
        ax.axis('off')
    plt.tight_layout()
    out = project_root / 'outputs/instance_vis_3x3.png'
    plt.savefig(out, dpi=120)
    print(f"Saved {out}")

if __name__ == '__main__':
    main()


