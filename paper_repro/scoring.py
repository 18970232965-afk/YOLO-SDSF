"""COCO bbox metrics at an explicit evaluation cap, independent of NMS."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from faster_coco_eval import COCO, COCOeval_faster


def score_predictions(ground_truth, predictions, max_det):
    """Score COCO detections from a file or list; return fractions (None if undefined)."""
    if max_det not in (100, 300):
        raise ValueError('Evaluation cap must be 100 or 300')
    gt = COCO(str(ground_truth))
    if not gt.imgs or not gt.cats:
        raise ValueError('Ground truth must contain images and categories')
    ann_ids = [ann['id'] for ann in gt.dataset['annotations']]
    if len(ann_ids) != len(set(ann_ids)) or any(i <= 0 for i in ann_ids):
        raise ValueError('Ground-truth annotation IDs must be unique and positive')
    rows = predictions if isinstance(predictions, list) else json.loads(Path(predictions).read_text())
    if not isinstance(rows, list):
        raise ValueError('Expected a COCO detection list')
    counts = Counter()
    for row in rows:
        if row['image_id'] not in gt.imgs or row['category_id'] not in gt.cats:
            raise ValueError('Detection image or category ID is absent from ground truth')
        box, score = row['bbox'], row['score']
        if len(box) != 4 or not np.isfinite([*box, score]).all() or min(box[2:]) < 0 or not 0 <= score <= 1:
            raise ValueError('Invalid detection bbox or score')
        counts[row['image_id']] += 1
    if max(counts.values(), default=0) > 300:
        raise ValueError('Expected at most 300 exported detections per image')
    dt = gt.loadRes([row.copy() for row in rows]) if rows else COCO({'images': list(gt.imgs.values()),
                                             'categories': list(gt.cats.values()), 'annotations': []})
    scorer = COCOeval_faster(gt, dt, iouType='bbox', print_function=lambda *a, **k: None)
    scorer.params.maxDets = [1, 10, 100] if max_det == 100 else [1, 100, 300]
    scorer.evaluate()
    scorer.accumulate()
    precision = scorer.eval['precision']
    areas = scorer.params.areaRngLbl

    def mean(area='all', iou=None):
        values = precision[..., areas.index(area), scorer.params.maxDets.index(max_det)]
        if iou is not None:
            values = values[np.isclose(scorer.params.iouThrs, iou)]
        defined = values[values > -1]
        return float(defined.mean()) if defined.size else None

    return {'ap': mean(), 'ap50': mean(iou=0.50), 'ap75': mean(iou=0.75),
            'aps': mean('small'), 'apm': mean('medium'), 'apl': mean('large'),
            'max_det': max_det, 'images': len(gt.imgs), 'detections': len(rows),
            'images_with_detections': len(counts)}
