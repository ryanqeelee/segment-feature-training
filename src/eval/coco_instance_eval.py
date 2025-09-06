from __future__ import annotations

from typing import List, Dict, Any
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def evaluate_coco_instance(coco_gt: COCO, coco_results: List[Dict[str, Any]]) -> Dict[str, float]:
    if len(coco_results) == 0:
        return { 'mAP': 0.0, 'AP50': 0.0, 'AP75': 0.0, 'mAR': 0.0 }
    # Ensure optional fields exist to satisfy pycocotools expectations
    coco_gt.dataset.setdefault('info', {})
    coco_gt.dataset.setdefault('licenses', [])
    coco_dt = coco_gt.loadRes(coco_results)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType='segm')
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    stats = coco_eval.stats  # 12-length array
    return {
        'mAP': float(stats[0]),
        'AP50': float(stats[1]),
        'AP75': float(stats[2]),
        'mAR': float(stats[8])
    }


