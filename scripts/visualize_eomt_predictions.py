#!/usr/bin/env python3
"""Visualize DINOv3+EoMT predictions against ground-truth masks."""

import argparse
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from collections import defaultdict

import sys

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))

from data.mvtec_instance_dataset import (  # noqa: E402
    MVTecInstanceDataset,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from models.instance.model import InstanceSegModel  # noqa: E402
from utils.security import load_config_securely  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize EoMT predictions vs. ground truth")
    parser.add_argument("--config", type=str, default=str(project_root / "configs/instance_eomt.yml"))
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (e.g. checkpoint_epoch_0045.pth)")
    parser.add_argument("--dataset-path", type=str, default=str(project_root / "dataset/mvtec-d2s"))
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"], help="Dataset split")
    parser.add_argument("--num-samples", type=int, default=4, help="Number of samples to visualize")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=str, default=str(project_root / "outputs/eomt_predictions.png"))
    parser.add_argument("--top-k", type=int, default=None, help="Override top_k_queries from config (optional)")
    parser.add_argument("--objectness-threshold", type=float, default=None, help="Override objectness threshold")
    parser.add_argument("--mask-threshold", type=float, default=None, help="Override mask binary threshold")
    parser.add_argument("--min-area-ratio", type=float, default=None, help="Override minimum mask area ratio")
    parser.add_argument("--alt-config", type=str, default=None, help="Optional secondary config (e.g. mask2former)")
    parser.add_argument("--alt-checkpoint", type=str, default=None, help="Optional secondary checkpoint path")
    parser.add_argument("--compute-iou", action="store_true", help="Compute IoU statistics for predicted masks")
    parser.add_argument("--iou-thresholds", type=float, nargs='*', default=[0.1, 0.3, 0.5], help="IoU thresholds for statistics")
    parser.add_argument("--save-masks", action="store_true", help="Save predicted and GT masks as separate files")
    parser.add_argument("--output-dir", type=str, default=str(project_root / "outputs/eomt_vis"), help="Directory to save visualizations")
    parser.add_argument("--show", action="store_true", help="Display plots instead of saving")
    return parser.parse_args()


def build_model(config: Optional[Dict[str, any]], config_path: str, checkpoint_path: str, device: torch.device) -> torch.nn.Module:
    model_cfg = config.get("model", {}) if config else {}
    head_cfg = model_cfg.get("head", {}) if isinstance(model_cfg.get("head", {}), dict) else {}
    model_type = model_cfg.get("type", "instance_eomt")

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state_dict = ckpt.get("model_state_dict", ckpt)

    if model_type == "instance_mask2former":
        head_type = "mask2former"
    elif model_type == "instance_yolo11":
        head_type = "mask2former"
    else:
        head_type = "eomt"

    # Derive dimensions from checkpoint if available
    query_embed_weight = state_dict.get("head.query_embed.weight")
    query_proj_weight = state_dict.get("head.query_proj.weight")
    class_weight = state_dict.get("head.class_head.weight")
    mask_embed_weight = state_dict.get("head.mask_embed.weight")
    patch_proj_weight = state_dict.get("head.patch_proj.weight")

    num_queries = head_cfg.get("num_queries", model_cfg.get("num_queries", 100))
    head_d_model = head_cfg.get("d_model", 256 if head_type == "eomt" else 384)
    num_classes = model_cfg.get("num_classes", 60)
    head_num_layers = head_cfg.get("num_injection_layers", head_cfg.get("num_layers", 2))

    if query_embed_weight is not None:
        num_queries = query_embed_weight.shape[0]
        if head_type == "mask2former":
            head_d_model = query_embed_weight.shape[1]
    if head_type == "eomt" and query_proj_weight is not None:
        head_d_model = query_proj_weight.shape[0]
    if class_weight is not None:
        if class_weight.shape[0] == num_classes + 1:
            num_classes = class_weight.shape[0] - 1
        else:
            num_classes = class_weight.shape[0]

    include_background = True
    if head_type == "mask2former" and class_weight is not None:
        include_background = class_weight.shape[0] == num_classes + 1

    if config_path and Path(config_path).exists():
        try:
            model = InstanceSegModel.from_config(config_path)
        except Exception:
            model = InstanceSegModel(
                head_type=head_type,
                num_classes=num_classes,
                num_queries=num_queries,
                head_d_model=head_d_model,
                head_num_layers=head_num_layers,
            )
    else:
        model = InstanceSegModel(
            head_type=head_type,
            num_classes=num_classes,
            num_queries=num_queries,
            head_d_model=head_d_model,
            head_num_layers=head_num_layers,
        )

    if head_type == "mask2former":
        if hasattr(model.head, "class_embed"):
            model.head.include_background = include_background
            out_dim = num_classes + 1 if include_background else num_classes
            if model.head.class_embed.out_features != out_dim:
                model.head.class_embed = torch.nn.Linear(head_d_model, out_dim)

    if head_type == "eomt":
        from models.instance.eomt_head import EoMTHead

        mask_feature_dim = None
        if mask_embed_weight is not None:
            mask_feature_dim = mask_embed_weight.shape[0]
        elif patch_proj_weight is not None:
            mask_feature_dim = patch_proj_weight.shape[0]
        elif head_cfg.get("mask_feature_dim") is not None:
            mask_feature_dim = head_cfg["mask_feature_dim"]
        else:
            mask_feature_dim = max(64, head_d_model // 2)

        model.head = EoMTHead(
            backbone=model.backbone,
            num_classes=num_classes,
            num_queries=num_queries,
            d_model=head_d_model,
            mask_feature_dim=mask_feature_dim,
            num_injection_layers=head_num_layers,
            patch_size=head_cfg.get("patch_size", 16),
            use_masked_attention=head_cfg.get("use_masked_attention", True),
            injection_start_block=head_cfg.get("injection_start_block", 8),
            feature_norm=head_cfg.get("feature_norm", False),
            attn_mask_threshold=head_cfg.get("attn_mask_threshold", 0.25),
        )
        model.use_multilayer_direct = True

    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model


def unnormalize(image: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = image * std + mean
    img = torch.clamp(img, 0.0, 1.0)
    img = (img.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
    return img


def color_map(idx: int) -> Tuple[int, int, int]:
    import colorsys

    hue = (idx * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.9, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def load_inference_cfg(config: Dict[str, any]) -> Dict[str, float]:
    training_cfg = config.get("training", {})
    inference_cfg = training_cfg.get("inference", {})
    model_cfg = config.get("model", {})
    return {
        "objectness_threshold": float(inference_cfg.get("objectness_threshold", 0.05)),
        "top_k_queries": int(inference_cfg.get("top_k_queries", 100)),
        "mask_binary_threshold": float(inference_cfg.get("mask_binary_threshold", 0.5)),
        "min_area_ratio": float(inference_cfg.get("min_area_ratio", 0.0005)),
        "num_classes": int(model_cfg.get("num_classes", 60)),
    }


def infer_single(
    model: torch.nn.Module,
    image: torch.Tensor,
    device: torch.device,
    cfg: Dict[str, float],
    catid_map: Dict[int, int],
) -> List[Dict[str, any]]:
    with torch.no_grad():
        outputs = model(image.unsqueeze(0).to(device))

    class_logits_out = outputs["class_logits"]
    mask_logits_out = outputs["mask_logits"]

    if isinstance(class_logits_out, list):
        class_logits = class_logits_out[-1][0]
    else:
        class_logits = class_logits_out[0]

    if isinstance(mask_logits_out, list):
        mask_logits = mask_logits_out[-1][0]
    else:
        mask_logits = mask_logits_out[0]

    probs = class_logits.softmax(-1)
    num_classes_cfg = int(cfg.get("num_classes", class_logits.shape[-1]))
    has_background = getattr(model.head, "include_background", getattr(model, "head_type", "") == "eomt")
    if probs.shape[-1] == num_classes_cfg + 1:
        has_background = True

    if has_background and probs.shape[-1] >= 2:
        fg_probs = probs[..., :-1]
        bg_probs = probs[..., -1]
    else:
        fg_probs = probs
        bg_probs = torch.zeros(fg_probs.shape[:-1], device=fg_probs.device)

    scores, cls_indices = fg_probs.max(dim=-1)
    scores = scores.reshape(-1)
    cls_indices = cls_indices.reshape(-1)
    bg_probs = bg_probs.reshape(-1)

    top_k = cfg.get("top_k_queries")
    top_k = int(top_k) if top_k is not None else scores.numel()
    top_indices = torch.topk(scores, k=min(top_k, scores.numel())).indices

    H, W = image.shape[-2:]
    min_area = cfg["min_area_ratio"] * (H * W)
    mask_thresh = cfg["mask_binary_threshold"]
    obj_thresh = cfg["objectness_threshold"]

    predictions: List[Dict[str, any]] = []
    used_mask_np = np.zeros((H, W), dtype=bool)

    for idx in top_indices:
        score = float(scores[idx].cpu().item())
        if score < obj_thresh:
            continue

        cls_idx = int(cls_indices[idx].cpu().item())
        if isinstance(catid_map, dict):
            cat_id = int(catid_map.get(cls_idx, cls_idx))
        else:
            cat_id = int(cls_idx)

        mask_logit = mask_logits[idx]
        if mask_logit.dim() == 1:
            length = mask_logit.shape[0]
            factors = [(d, length // d) for d in range(1, length + 1) if length % d == 0]
            h, w = min(factors, key=lambda x: abs(x[0] - x[1]))
            mask_logit = mask_logit.reshape(h, w)
        elif mask_logit.dim() == 3:
            mask_logit = mask_logit.squeeze(0)
        if mask_logit.shape[-2:] != (H, W):
            mask_logit = F.interpolate(mask_logit.unsqueeze(0).unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False).squeeze()

        mask_prob = torch.sigmoid(mask_logit)
        mask_bin = mask_prob > mask_thresh
        mask_np = mask_bin.detach().cpu().numpy().astype(bool)
        area = int(mask_np.sum())
        if area <= 0 or area < min_area:
            continue

        # Simple suppression: skip if mask heavily overlaps an accepted mask
        inter = (used_mask_np & mask_np).sum()
        if inter / max(area, 1) > 0.7:
            continue

        used_mask_np |= mask_np

        predictions.append(
            {
                "score": score,
                "category_id": cat_id,
                "mask": mask_np.astype(np.uint8),
                "background_prob": float(bg_probs[idx].cpu().item()),
            }
        )

    return predictions


def overlay_masks(base_img: np.ndarray, masks: List[np.ndarray]) -> np.ndarray:
    overlay = base_img.copy()
    for idx, mask in enumerate(masks):
        color = np.array(color_map(idx + 1), dtype=np.uint8)
        m = mask.astype(bool)
        overlay[m] = (0.5 * overlay[m] + 0.5 * color).astype(np.uint8)
    # draw boundaries
    if masks:
        combined = np.any(np.stack(masks, axis=0), axis=0).astype(np.uint8) * 255
        bd = cv2.morphologyEx(combined, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        overlay[bd > 0] = np.array([255, 255, 255], dtype=np.uint8)
    return overlay


def compute_iou_stats(
    pred_masks: List[np.ndarray],
    gt_masks: np.ndarray,
    thresholds: List[float],
) -> Dict[str, any]:
    if len(pred_masks) == 0 or gt_masks.shape[0] == 0:
        return {
            "pred_mean_iou": 0.0,
            "pred_max_iou": 0.0,
            "gt_mean_iou": 0.0,
            "threshold_hits": {float(t): 0 for t in thresholds},
        }

    pred_stack = np.stack([m.astype(bool) for m in pred_masks], axis=0)
    gt_stack = gt_masks.astype(bool)
    pred_count, gt_count = pred_stack.shape[0], gt_stack.shape[0]

    iou_matrix = np.zeros((pred_count, gt_count), dtype=np.float32)
    for i in range(pred_count):
        p = pred_stack[i]
        for j in range(gt_count):
            g = gt_stack[j]
            inter = np.logical_and(p, g).sum()
            union = np.logical_or(p, g).sum()
            iou_matrix[i, j] = float(inter) / union if union > 0 else 0.0

    best_pred = iou_matrix.max(axis=1)
    best_gt = iou_matrix.max(axis=0)

    threshold_hits = {float(t): int((best_pred >= t).sum()) for t in thresholds}

    return {
        "pred_mean_iou": float(best_pred.mean()) if best_pred.size else 0.0,
        "pred_max_iou": float(best_pred.max()) if best_pred.size else 0.0,
        "gt_mean_iou": float(best_gt.mean()) if best_gt.size else 0.0,
        "threshold_hits": threshold_hits,
    }


def visualize_samples(
    samples: List[Dict[str, any]],
    output_path: Path,
    show: bool = False,
) -> None:
    has_alt = any(sample.get("alt_overlay") is not None for sample in samples)
    cols = 4 if has_alt else 3
    rows = len(samples)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, sample in enumerate(samples):
        img = sample["image"]
        gt_overlay = sample["gt_overlay"]
        pred_overlay = sample["pred_overlay"]

        axes[row, 0].imshow(img)
        axes[row, 0].set_title(f"Image ID {sample['image_id']}")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(gt_overlay)
        axes[row, 1].set_title(f"Ground Truth ({sample['gt_count']} inst)")
        axes[row, 1].axis("off")

        axes[row, 2].imshow(pred_overlay)
        axes[row, 2].set_title(f"Primary Pred ({sample['pred_count']} inst)")
        axes[row, 2].axis("off")

        if has_alt:
            alt_overlay = sample.get("alt_overlay")
            axes[row, 3].imshow(alt_overlay)
            axes[row, 3].set_title(f"Secondary Pred ({sample.get('alt_count', 0)} inst)")
            axes[row, 3].axis("off")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if show:
        plt.show()
    else:
        plt.savefig(output_path, dpi=120)
        print(f"Saved visualization to {output_path}")


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    try:
        config = load_config_securely(args.config)
    except Exception as exc:
        print(f"⚠ Warning: Failed to load config from {args.config}: {exc}")
        config = {}
    device = torch.device(args.device)
    model = build_model(config, args.config, args.checkpoint, device)

    infer_cfg = load_inference_cfg(config)
    if args.top_k is not None:
        infer_cfg["top_k_queries"] = args.top_k
    if args.objectness_threshold is not None:
        infer_cfg["objectness_threshold"] = args.objectness_threshold
    if args.mask_threshold is not None:
        infer_cfg["mask_binary_threshold"] = args.mask_threshold
    if args.min_area_ratio is not None:
        infer_cfg["min_area_ratio"] = args.min_area_ratio

    alt_model = None
    alt_cfg = None
    alt_infer_cfg = None
    if args.alt_config and args.alt_checkpoint:
        try:
            alt_cfg = load_config_securely(args.alt_config)
        except Exception as exc:
            print(f"⚠ Warning: Failed to load alt config from {args.alt_config}: {exc}")
            alt_cfg = {}
        alt_model = build_model(alt_cfg, args.alt_config, args.alt_checkpoint, device)
        alt_infer_cfg = load_inference_cfg(alt_cfg)
        if args.top_k is not None:
            alt_infer_cfg["top_k_queries"] = args.top_k
        if args.objectness_threshold is not None:
            alt_infer_cfg["objectness_threshold"] = args.objectness_threshold
        if args.mask_threshold is not None:
            alt_infer_cfg["mask_binary_threshold"] = args.mask_threshold
        if args.min_area_ratio is not None:
            alt_infer_cfg["min_area_ratio"] = args.min_area_ratio

    dataset = MVTecInstanceDataset(
        data_root=args.dataset_path,
        split=args.split,
        image_size=(640, 640),
        augmentation=None,
    )

    indices = random.sample(range(len(dataset)), k=min(args.num_samples, len(dataset)))

    output_dir = Path(args.output_dir)
    results = []
    aggregate_hits = defaultdict(int)
    aggregate_counts = defaultdict(int)
    pred_mean_ious = []
    gt_mean_ious = []

    for idx in indices:
        sample = dataset[idx]
        image_tensor = sample["image"]  # normalized tensor
        gt_masks = sample["masks"].numpy() if hasattr(sample["masks"], "numpy") else sample["masks"]
        catid_map = sample.get("catid_map", dataset.idx_to_catid if hasattr(dataset, "idx_to_catid") else {})

        base_img = unnormalize(image_tensor)
        gt_overlay = overlay_masks(base_img, [m for m in gt_masks])

        preds = infer_single(model, image_tensor, device, infer_cfg, catid_map)
        pred_masks = [p["mask"] for p in preds]
        pred_overlay = overlay_masks(base_img, pred_masks)

        iou_stats = None
        if args.compute_iou:
            iou_stats = compute_iou_stats(pred_masks, gt_masks, args.iou_thresholds)
            if pred_masks:
                pred_mean_ious.append(iou_stats["pred_mean_iou"])
            if gt_masks.shape[0] > 0:
                gt_mean_ious.append(iou_stats["gt_mean_iou"])
            for thr, hit in iou_stats["threshold_hits"].items():
                aggregate_hits[thr] += hit
                aggregate_counts[thr] += len(pred_masks)

        if args.save_masks:
            sample_dir = output_dir / f"image_{sample['image_id']}"
            sample_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(sample_dir / "image.png"), cv2.cvtColor(base_img, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(sample_dir / "gt_overlay.png"), cv2.cvtColor(gt_overlay, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(sample_dir / "pred_overlay.png"), cv2.cvtColor(pred_overlay, cv2.COLOR_RGB2BGR))
            for j, gm in enumerate(gt_masks):
                cv2.imwrite(str(sample_dir / f"gt_mask_{j}.png"), gm.astype(np.uint8) * 255)
            for j, pm in enumerate(pred_masks):
                cv2.imwrite(str(sample_dir / f"pred_mask_{j}.png"), pm.astype(np.uint8) * 255)

        alt_overlay = None
        alt_count = 0
        if alt_model is not None and alt_infer_cfg is not None:
            alt_preds = infer_single(alt_model, image_tensor, device, alt_infer_cfg, catid_map)
            alt_masks = [p["mask"] for p in alt_preds]
            alt_overlay = overlay_masks(base_img, alt_masks)
            alt_count = len(alt_preds)

        results.append(
            {
                "image": base_img,
                "gt_overlay": gt_overlay,
                "pred_overlay": pred_overlay,
                "image_id": sample["image_id"],
                "gt_count": gt_masks.shape[0],
                "pred_count": len(preds),
                "alt_overlay": alt_overlay,
                "alt_count": alt_count,
                "iou_stats": iou_stats,
            }
        )

    visualize_samples(results, Path(args.output), show=args.show)

    if args.compute_iou and len(aggregate_counts) > 0:
        print("\nIoU statistics:")
        if pred_mean_ious:
            print(f"  Mean IoU per prediction: {np.mean(pred_mean_ious):.4f}")
        if gt_mean_ious:
            print(f"  Mean IoU per GT:        {np.mean(gt_mean_ious):.4f}")
        for thr in args.iou_thresholds:
            hits = aggregate_hits[thr]
            count = aggregate_counts[thr]
            rate = hits / max(count, 1)
            print(f"  IoU ≥ {thr:.2f}: {hits}/{count} ({rate:.2%})")


if __name__ == "__main__":
    import cv2  # Imported late to avoid dependency if not used

    main()
