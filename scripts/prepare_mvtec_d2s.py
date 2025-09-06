#!/usr/bin/env python3
"""
Convert Supervisely-formatted MVTec-D2S project under dataset/raw/mvtec-d2s
into COCO-style dataset at dataset/mvtec-d2s expected by our training code.

Input (raw Supervisely):
  dataset/raw/mvtec-d2s/
    meta.json                  # classes with titles and ids
    training/
      img/*.jpg
      ann/*.jpg.json           # per-image polygons
    validation/
      img/*.jpg
      ann/*.jpg.json
    test/ (optional)

Output (COCO-style):
  dataset/mvtec-d2s/
    images/train/*.jpg
    images/val/*.jpg
    annotations/instances_train.json
    annotations/instances_val.json

Notes:
  - Categories come from meta.json (title -> id). IDs need not be contiguous;
    our loader remaps them to contiguous indices internally.
  - Background is implicit as 0 in the loader; categories file encodes the 60 classes.
  - We attempt hardlinking images to save space; fallback to symlink, then copy.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Any, Union


def read_meta(meta_path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Read Supervisely meta.json and build categories and title->id map."""
    with meta_path.open('r', encoding='utf-8') as f:
        meta = json.load(f)
    classes = meta.get('classes', [])
    categories = []
    title_to_id: Dict[str, int] = {}
    for c in classes:
        title = c['title']
        cid = int(c['id'])
        categories.append({
            'id': cid,
            'name': title,
            'supercategory': 'product'
        })
        title_to_id[title] = cid
    return categories, title_to_id


def polygon_area(points: List[Tuple[float, float]]) -> float:
    """Compute polygon area using the shoelace formula (absolute value)."""
    if len(points) < 3:
        return 0.0
    area = 0.0
    for i in range(len(points)):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % len(points)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def to_bbox(points: List[Tuple[float, float]]) -> List[float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    return [float(min_x), float(min_y), float(max_x - min_x), float(max_y - min_y)]


def hardlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        return
    except Exception:
        pass
    try:
        os.symlink(src, dst)
        return
    except Exception:
        pass
    shutil.copy2(src, dst)


def convert_split(raw_split_dir: Path,
                  out_images_dir: Path,
                  out_ann_path: Path,
                  categories: List[Dict[str, Any]],
                  title_to_id: Dict[str, int]) -> None:
    images: List[Dict[str, Any]] = []
    annotations: List[Dict[str, Any]] = []

    img_dir = raw_split_dir / 'img'
    ann_dir = raw_split_dir / 'ann'
    assert img_dir.exists() and ann_dir.exists(), f"Missing img/ann in {raw_split_dir}"

    ann_files = sorted([p for p in ann_dir.glob('*.json')])
    image_id = 1
    ann_id = 1

    for ann_file in ann_files:
        with ann_file.open('r', encoding='utf-8') as f:
            data = json.load(f)

        # Infer image filename by stripping trailing ".json"
        image_filename = ann_file.name[:-5]  # remove .json
        src_img = img_dir / image_filename
        if not src_img.exists():
            # Some toolchains may use .png; try fallback
            png_alt = src_img.with_suffix('.png')
            if png_alt.exists():
                src_img = png_alt
            else:
                # Skip if image missing
                continue

        height = int(data['size']['height'])
        width = int(data['size']['width'])

        # Write/link image to output
        dst_img = out_images_dir / image_filename
        if not dst_img.exists():
            hardlink_or_copy(src_img, dst_img)

        # Register image entry
        images.append({
            'id': image_id,
            'file_name': image_filename,
            'width': width,
            'height': height
        })

        # Instances
        for obj in data.get('objects', []):
            if obj.get('geometryType') != 'polygon':
                continue
            title = obj.get('classTitle')
            if title not in title_to_id:
                continue
            pts = obj.get('points', {}).get('exterior', [])
            if not pts or len(pts) < 3:
                continue
            polygon: List[Tuple[float, float]] = [(float(x), float(y)) for x, y in pts]
            seg = [coord for p in polygon for coord in p]
            if len(seg) < 6:
                continue
            area = polygon_area(polygon)
            if area <= 0.0:
                continue
            bbox = to_bbox(polygon)

            annotations.append({
                'id': ann_id,
                'image_id': image_id,
                'category_id': int(title_to_id[title]),
                'segmentation': [seg],
                'area': float(area),
                'bbox': bbox,
                'iscrowd': 0
            })
            ann_id += 1

        image_id += 1

    out_ann_path.parent.mkdir(parents=True, exist_ok=True)
    with out_ann_path.open('w', encoding='utf-8') as f:
        json.dump({
            'images': images,
            'annotations': annotations,
            'categories': categories
        }, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description='Prepare MVTec-D2S COCO dataset from Supervisely raw project')
    parser.add_argument('--raw-dir', type=str, default='dataset/raw/mvtec-d2s', help='Path to raw Supervisely project')
    parser.add_argument('--out-dir', type=str, default='dataset/mvtec-d2s', help='Output COCO dataset root')
    parser.add_argument('--splits', nargs='+', default=['training', 'validation'], choices=['training', 'validation', 'test'], help='Splits to convert')
    args = parser.parse_args()

    raw_root = Path(args.raw_dir)
    out_root = Path(args.out_dir)

    meta_path = raw_root / 'meta.json'
    if not meta_path.exists():
        raise FileNotFoundError(f"meta.json not found at {meta_path}")

    categories, title_to_id = read_meta(meta_path)

    split_map = {
        'training': 'train',
        'validation': 'val',
        'test': 'test'
    }

    for raw_split in args.splits:
        coco_split = split_map[raw_split]
        raw_split_dir = raw_root / raw_split
        if not raw_split_dir.exists():
            print(f"Skipping split '{raw_split}' (not found)")
            continue

        out_images_dir = out_root / 'images' / coco_split
        out_ann_path = out_root / 'annotations' / f'instances_{coco_split}.json'

        print(f"Converting split '{raw_split}' -> '{coco_split}'...")
        convert_split(
            raw_split_dir=raw_split_dir,
            out_images_dir=out_images_dir,
            out_ann_path=out_ann_path,
            categories=categories,
            title_to_id=title_to_id
        )
        print(f"Done: {out_ann_path}")

    print("All requested splits converted successfully.")


if __name__ == '__main__':
    main()


