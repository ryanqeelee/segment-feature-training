import os, json, random, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

project_root = Path("/data3/projects/aipos_training")
dataset_root = project_root / "dataset/mvtec-d2s"
images_train = dataset_root / "images/train"
ann_train = dataset_root / "annotations/instances_train.json"

# Stats from disk
train_files = sorted([f for f in os.listdir(images_train) if not f.startswith(".")])
aug_files = [f for f in train_files if f.startswith("aug__")]
orig_files = [f for f in train_files if not f.startswith("aug__")]

# Stats from JSON
with open(ann_train, "r", encoding="utf-8") as f:
    ann = json.load(f)
json_total = len(ann.get("images", []))
json_aug = sum(1 for img in ann.get("images", []) if str(img.get("file_name","" )).startswith("aug__"))
json_orig = json_total - json_aug

print("DISK COUNTS:")
print(f"  total_train: {len(train_files)}  orig: {len(orig_files)}  aug: {len(aug_files)}")
print("JSON COUNTS:")
print(f"  total_images: {json_total}  orig: {json_orig}  aug: {json_aug}")

# Visualization using existing dataset loader
sys.path.insert(0, str(project_root / "src"))
from data.mvtec_dataset import MVTecD2SDataset

dataset = MVTecD2SDataset(data_root=str(dataset_root), split="train", image_size=(640,640), transforms=None)

# Map image_id -> filename
id_to_fname = {img_id: info["file_name"] for img_id, info in dataset.coco.imgs.items()}

aug_indices = [i for i, img_id in enumerate(dataset.image_ids) if id_to_fname.get(img_id, "").startswith("aug__")]
orig_indices = [i for i, img_id in enumerate(dataset.image_ids) if not id_to_fname.get(img_id, "").startswith("aug__")]

random.seed(42)
selected = []
if len(aug_indices) >= 5:
    selected += random.sample(aug_indices, 5)
else:
    selected += aug_indices
need = 9 - len(selected)
if need > 0:
    pool = orig_indices if len(orig_indices) >= need else (orig_indices + aug_indices)
    if len(pool) > 0:
        selected += random.sample(pool, min(need, len(pool)))
selected = selected[:9]

out_dir = project_root / "outputs/augmented_verification"
os.makedirs(out_dir, exist_ok=True)

# High-contrast palette via HSV spacing
def class_color(c):
    if c <= 0:
        return (0, 0, 0)  # background unused in overlay
    h = (c * 0.61803398875) % 1.0  # golden ratio for better separation
    s = 0.9
    v = 1.0
    import colorsys
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (int(r*255), int(g*255), int(b*255))

fig, axes = plt.subplots(3, 3, figsize=(12, 12))
axes = axes.flatten()

for ax, idx in zip(axes, selected):
    item = dataset[idx]
    img = item["image"]
    msk = item["mask"]
    try:
        import torch
        if isinstance(img, torch.Tensor):
            img_np = img.permute(1,2,0).cpu().numpy()
        else:
            img_np = img
        if isinstance(msk, torch.Tensor):
            msk_np = msk.cpu().numpy()
        else:
            msk_np = msk
    except Exception:
        img_np = img if not hasattr(img, "permute") else img.permute(1,2,0).numpy()
        msk_np = msk if not hasattr(msk, "numpy") else msk.numpy()

    if img_np.max() <= 1.0:
        img_np = (img_np * 255).astype(np.uint8)

    # Build high-contrast color overlay (ignore background 0)
    color_overlay = np.zeros_like(img_np, dtype=np.uint8)
    classes_present = np.unique(msk_np)
    for c in classes_present:
        if c == 0:
            continue
        color = class_color(int(c))
        color_overlay[msk_np == c] = color

    # Add crisp white boundaries of all foreground regions
    fg = (msk_np > 0).astype(np.uint8) * 255
    kernel = np.ones((3,3), np.uint8)
    boundaries = cv2.morphologyEx(fg, cv2.MORPH_GRADIENT, kernel)
    boundary_rgb = np.dstack([boundaries]*3)

    overlay = cv2.addWeighted(img_np, 0.5, color_overlay, 0.5, 0)
    overlay = np.where(boundary_rgb>0, np.array([255,255,255], dtype=np.uint8), overlay)

    fname = id_to_fname.get(dataset.image_ids[idx], "")
    prefix = "aug" if fname.startswith("aug__") else "orig"
    ax.imshow(overlay)
    ax.set_title(f"{prefix}: {os.path.basename(fname)}", fontsize=9)
    ax.axis("off")

for ax in axes[len(selected):]:
    ax.axis("off")

plt.tight_layout()
fig_path = out_dir / "train_random_3x3_high_contrast.png"
plt.savefig(fig_path, dpi=120)
print(f"Saved visualization: {fig_path}")
