"""VEDAI standalone test predictor: native B4 list inference and raw COCO AP300."""
import json
import logging
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.utils import LOGGER

from prepare_vedai import make_test_gt, NAMES
from .scoring import score_predictions


class _RejectNmsTimeout(logging.Handler):
    def emit(self, record):
        if 'NMS time limit' in record.getMessage():
            raise RuntimeError('Incomplete predictions: native NMS timed out')


def evaluate(weights, images, output, device):
    gt = make_test_gt(images)
    gt_path = output / 'gt_test.json'
    gt_path.write_text(json.dumps(gt), encoding='utf-8')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = YOLO(str(weights), task='detect')
    if tuple(model.names[i] for i in range(len(model.names))) != NAMES:
        raise ValueError('Checkpoint does not match the VEDAI eight-class order')
    records, processed = [], []
    check = _RejectNmsTimeout()
    LOGGER.addHandler(check)
    try:
        for i in range(0, len(gt['images']), 4):
            chunk = gt['images'][i:i + 4]
            paths = [str(images / x['file_name']) for x in chunk]
            results = model.predict(source=paths, imgsz=640, conf=.001, iou=.7, max_det=300,
                                    batch=4, device=device, verbose=False, save=False, half=False, augment=False)
            if [Path(r.path).name for r in results] != [x['file_name'] for x in chunk]:
                raise RuntimeError('Prediction filenames did not match the ordered VEDAI batch')
            for img, result in zip(chunk, results, strict=True):
                if result.orig_shape != (512, 512) or result.boxes is None or len(result.boxes) > 300:
                    raise RuntimeError('VEDAI prediction geometry or detection cap is invalid')
                boxes = result.boxes
                coords = boxes.xyxy.detach().cpu().numpy()
                conf = boxes.conf.detach().cpu().numpy()
                classes = boxes.cls.detach().cpu().numpy()
                for (x0, y0, x1, y1), score, cls in zip(coords, conf, classes, strict=True):
                    if not (0 <= x0 <= x1 <= 512 and 0 <= y0 <= y1 <= 512 and 0 <= cls < len(NAMES)
                            and cls == int(cls) and 0 <= score <= 1):
                        raise ValueError('Invalid prediction coordinates, class or score')
                    records.append({'image_id': img['id'], 'category_id': int(cls) + 1, 'score': float(score),
                                    'bbox': [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]})
                processed.append({'image_id': img['id'], 'file_name': img['file_name'], 'detections': len(boxes)})
    finally:
        LOGGER.removeHandler(check)
    if [item['image_id'] for item in processed] != [img['id'] for img in gt['images']]:
        raise RuntimeError('Incomplete VEDAI test coverage')
    preds = output / 'predictions_test.json'
    preds.write_text(json.dumps(records), encoding='utf-8')
    (output / 'processed_images.json').write_text(json.dumps(processed, indent=2), encoding='utf-8')
    metrics = score_predictions(gt_path, preds, 300)
    (output / 'coco_metrics.json').write_text(json.dumps(metrics, indent=2) + '\n', encoding='utf-8')
    return metrics
