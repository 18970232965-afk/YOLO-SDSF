"""Use the native detection loop with explicit COCO image binding and AP fitness."""
from copy import copy
import hashlib
import json
import logging
from pathlib import Path

from ultralytics.data import dataset
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.utils import LOGGER, ops

from .scoring import score_predictions


def category_map(gt, names):
    categories = {cat['name']: cat['id'] for cat in gt['categories']}
    ordered = [names[i] for i in range(len(names))]
    if (len(set(ordered)) != len(ordered) or len(categories) != len(gt['categories'])
        or len(set(categories.values())) != len(categories) or categories.keys() != set(ordered)):
        raise ValueError('COCO categories must match the model classes by name with unique IDs')
    return [categories[name] for name in ordered]


def match_evaluation_images(gt, files):
    images = {Path(img['file_name']).name: img['id'] for img in gt['images']}
    if len(images) != len(gt['images']) or len(set(images.values())) != len(images):
        raise ValueError('Duplicate COCO filename basename or image ID')
    if len(files) != len(images) or {Path(file).name for file in files} != images.keys():
        raise ValueError('Evaluation images do not exactly match the COCO split')
    return {str(Path(file).resolve()): images[Path(file).name] for file in files}


class _NmsLimit(logging.Handler):
    triggered = False

    def emit(self, record):
        self.triggered |= 'NMS time limit' in record.getMessage()


class PaperValidator(DetectionValidator):
    """COCO JSON validation, with AP@100 as the default training fitness."""

    def __init__(self, *args, cap=100, **kwargs):
        super().__init__(*args, **kwargs)
        self.cap = cap

    def init_metrics(self, model):
        super().init_metrics(model)
        self.ground_truth = Path(self.data['json_file'])
        gt = json.loads(self.ground_truth.read_text(encoding='utf-8'))
        self.image_ids = match_evaluation_images(gt, self.dataloader.dataset.im_files)
        self.class_map = category_map(gt, self.names)
        self.args.save_json = True
        self.processed = set()

    def postprocess(self, preds):
        guard = _NmsLimit()
        LOGGER.addHandler(guard)
        try:
            results = super().postprocess(preds)
        finally:
            LOGGER.removeHandler(guard)
        if guard.triggered:
            raise RuntimeError('Native NMS timed out: incomplete detections were not scored')
        return results

    def update_metrics(self, preds, batch):
        for filename in batch['im_file']:
            image_id = self.image_ids[str(Path(filename).resolve())]
            if image_id in self.processed:
                raise ValueError(f'Duplicate evaluation image: {filename}')
            self.processed.add(image_id)
        return super().update_metrics(preds, batch)

    def pred_to_json(self, predn, filename):
        image_id = self.image_ids[str(Path(filename).resolve())]
        boxes = ops.xyxy2xywh(predn['bboxes'])
        boxes[:, :2] -= boxes[:, 2:] / 2
        for box, score, cls in zip(boxes.tolist(), predn['conf'].tolist(), predn['cls'].tolist()):
            self.jdict.append({'image_id': image_id, 'category_id': self.class_map[int(cls)],
                               'bbox': [round(x, 3) for x in box], 'score': round(score, 5)})

    def get_stats(self):
        stats = super().get_stats()
        if self.processed != set(self.image_ids.values()):
            raise ValueError('Evaluation did not process the complete split')
        predictions = self.save_dir / 'predictions.json'
        predictions.write_text(json.dumps(self.jdict), encoding='utf-8')
        self.coco_metrics = score_predictions(self.ground_truth, predictions, self.cap)
        if self.coco_metrics['ap'] is None:
            raise ValueError('Evaluation ground truth has no usable bbox annotations')
        (self.save_dir / 'coco_metrics.json').write_text(json.dumps(self.coco_metrics, indent=2) + '\n',
                                                        encoding='utf-8')
        for key, metric in (('AP50', 'ap50'), ('AP', 'ap'), ('APs', 'aps'), ('APm', 'apm'), ('APl', 'apl')):
            value = self.coco_metrics[metric]
            stats[f'metrics/{key}(B)'] = -1.0 if value is None else value
        stats.pop('metrics/mAP50(B)', None)
        stats.pop('metrics/mAP50-95(B)', None)
        stats['fitness'] = self.coco_metrics['ap']
        return stats

    def eval_json(self, stats):
        # The same scorer already ran in get_stats(), including with empty detections.
        return stats


class AP100Trainer(DetectionTrainer):
    cap = 100

    def get_validator(self):
        self.loss_names = ('box_loss', 'cls_loss', 'dfl_loss')
        return PaperValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args),
                              _callbacks=self.callbacks, cap=self.cap)


class AP300Trainer(AP100Trainer):
    cap = 300


def isolate_label_cache(directory):
    """Keep native labels.cache reads/writes under this run's working directory."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    original_load = dataset.load_dataset_cache_file
    original_save = dataset.save_dataset_cache_file

    def target(path):
        key = hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest()[:20]
        return directory / f'{Path(path).stem}-{key}.cache'

    def load(path):
        return original_load(target(path))

    def save(prefix, path, data, version):
        return original_save(prefix, target(path), data, version)

    dataset.load_dataset_cache_file = load
    dataset.save_dataset_cache_file = save
