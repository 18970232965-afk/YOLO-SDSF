#!/usr/bin/env python3
"""Build, train or evaluate the YOLO-SDSF manuscript configurations."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = json.loads((ROOT / 'configs/experiments.json').read_text(encoding='utf-8'))


def experiment(dataset, variant):
    try:
        spec = EXPERIMENTS[dataset][variant]
    except KeyError as error:
        raise ValueError(f'Unknown experiment {dataset}/{variant}') from error
    model = ROOT / spec['model']
    recipe = yaml.safe_load((ROOT / spec['recipe']).read_text(encoding='utf-8'))
    return spec, model, recipe


def stage_dataset(config, output, split, *, require_gt=False):
    """Resolve user paths but never run or keep an embedded download command."""
    config, output = Path(config).resolve(strict=True), Path(output)
    raw = yaml.safe_load(config.read_text(encoding='utf-8'))
    if not isinstance(raw, dict) or not all(raw.get(k) for k in ('names', 'train', 'val', split)):
        raise ValueError(f'Dataset YAML needs names, train, val and the requested {split} split')
    root = (config.parent / (raw.get('path') or '.')).resolve()
    clean = {'path': str(root), 'names': raw['names']}

    def resolve(value, required):
        p = root / value
        if required and not p.exists():
            raise FileNotFoundError(p)
        return os.path.abspath(p)

    for key in ('train', 'val', 'test'):
        if not raw.get(key):
            continue
        value = raw[key]
        required = key in (split, 'val')
        clean[key] = ([resolve(x, required) for x in value] if isinstance(value, list)
                      else resolve(value, required))
    if require_gt:
        if not raw.get('json_file'):
            raise ValueError('Dataset YAML must supply json_file for COCO validation')
        gt = (root / raw['json_file']).resolve(strict=True)
        if not gt.is_file():
            raise ValueError('json_file must refer to a COCO annotation file')
        clean['json_file'] = str(gt)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        yaml.safe_dump(clean, stream, sort_keys=False)
    return output


def configure(work, device):
    settings = work / 'settings'
    settings.mkdir()
    os.environ.update(YOLO_CONFIG_DIR=str(settings), YOLO_AUTOINSTALL='false', YOLO_OFFLINE='true')
    if device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    else:
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    import ultralytics
    from ultralytics.utils import SETTINGS

    if Path(ultralytics.__file__).resolve().parent != ROOT / 'ultralytics':
        raise RuntimeError('The bundled Ultralytics fork was not imported')
    SETTINGS.update({k: False for k in ('sync', 'clearml', 'comet', 'dvc', 'hub', 'mlflow',
                                        'neptune', 'raytune', 'tensorboard', 'wandb') if k in SETTINGS})


def smoke():
    with TemporaryDirectory(prefix='sdsf-smoke-') as tmp:
        configure(Path(tmp), 'cpu')
        import torch
        from ultralytics.nn.tasks import DetectionModel

        torch.set_num_threads(2)
        torch.manual_seed(0)
        for ds, variants in EXPERIMENTS.items():
            for variant in variants:
                spec, model, _ = experiment(ds, variant)
                net = DetectionModel(str(model), nc=spec['nc'], verbose=False).eval()
                params = sum(p.numel() for p in net.parameters())
                strides = [int(s) for s in net.stride]
                assert net.yaml['scale'] == 'l' and net.yaml['nc'] == spec['nc']
                assert params == spec['parameters'] and strides == spec['strides'], (ds, variant, params, strides)
                shapes = [(128, 160), (640, 640)] if variant == 'full' else [(128, 160)]
                with torch.inference_mode():
                    for h, w in shapes:
                        decoded, per_scale = net(torch.zeros(1, 3, h, w))
                        expected = [(h // s, w // s) for s in strides]
                        assert [tuple(t.shape[-2:]) for t in per_scale] == expected
                        assert tuple(decoded.shape) == (1, spec['nc'] + 4, sum(x * y for x, y in expected))
                        assert torch.isfinite(decoded).all()
                print(f'{ds}/{variant}: {params:,} parameters, strides={strides}, input H×W={shapes}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    subs.add_parser('smoke', help='CPU-only synthetic forward of all presets')
    subs.add_parser('list', help='List dataset/variant presets')
    score = subs.add_parser('score', help='Score existing COCO predictions without inference')
    score.add_argument('--gt', required=True, type=Path)
    score.add_argument('--predictions', required=True, type=Path)
    score.add_argument('--eval-max-det', required=True, type=int, choices=(100, 300))
    train = subs.add_parser('train', help='Train from scratch with a recorded recipe')
    train.add_argument('--variant', default='full')
    val = subs.add_parser('eval', help='Evaluate a trusted local .pt on the paper reporting split')
    val.add_argument('--weights', required=True, type=Path)
    for p in (train, val):
        p.add_argument('--dataset', choices=EXPERIMENTS, required=True)
        p.add_argument('--data', required=True, type=Path)
        p.add_argument('--work-dir', required=True, type=Path, help='New output directory')
        p.add_argument('--device', required=True, help='cpu or one GPU index')
        p.add_argument('--workers', type=int, default=None)
    args = parser.parse_args()
    if args.command == 'list':
        for dataset, variants in EXPERIMENTS.items():
            print(f'{dataset}: {", ".join(variants)}')
        return
    if args.command == 'smoke':
        return smoke()
    if args.command == 'score':
        from paper_repro.scoring import score_predictions

        print(json.dumps(score_predictions(args.gt, args.predictions, args.eval_max_det), indent=2))
        return
    if args.device != 'cpu' and not (args.device.isascii() and args.device.isdecimal()):
        parser.error('--device must be cpu or a single nonnegative GPU index')
    if args.workers is not None and args.workers < 0:
        parser.error('--workers must be nonnegative')
    if args.command == 'train':
        try:
            spec, model, recipe = experiment(args.dataset, args.variant)
        except ValueError as error:
            parser.error(str(error))
    else:
        if not args.weights.is_file() or args.weights.suffix.lower() != '.pt':
            parser.error('eval requires a trusted local .pt file')
        weights = args.weights.resolve()
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=False)
    vedai = args.dataset == 'vedai'
    split = 'train' if args.command == 'train' else ('test' if vedai else 'val')
    data = stage_dataset(args.data, work / 'data.yaml', split, require_gt=not vedai)
    config = yaml.safe_load(data.read_text(encoding='utf-8'))
    if len(config['names']) != EXPERIMENTS[args.dataset]['full']['nc']:
        parser.error('Dataset YAML class count does not match the selected dataset')
    configure(work, args.device)
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    from paper_repro.runtime import AP100Trainer, AP300Trainer, PaperValidator, isolate_label_cache

    cap = 100 if args.dataset == 'visdrone' else 300
    if args.command == 'train':
        trainer = DetectionTrainer if vedai else (AP100Trainer if cap == 100 else AP300Trainer)
        if args.workers is not None:
            recipe['workers'] = args.workers
        isolate_label_cache(work / 'label_cache')
        # The native trainer rebuilds the YOLO graph with the dataset's class count.
        YOLO(str(model), task='detect').train(trainer=trainer, **recipe, data=str(data), device=args.device,
                                             project=str(work), name='train')
    elif vedai:
        from paper_repro.vedai_eval import evaluate

        if not isinstance(config['test'], str):
            parser.error('VEDAI test must point to the prepared images/test directory')
        print(json.dumps(evaluate(weights, Path(config['test']), work, args.device), indent=2))
    else:
        isolate_label_cache(work / 'label_cache')
        validator = PaperValidator(cap=cap, save_dir=work / 'eval', args={
            'model': str(weights), 'data': str(data), 'split': 'val', 'device': args.device,
            'batch': 8, 'workers': args.workers if args.workers is not None else 8,
            'imgsz': 640, 'half': False, 'conf': 0.001, 'iou': 0.7, 'max_det': 300,
            'rect': True, 'plots': False,
        })
        validator(model=str(weights))
        print(json.dumps(validator.coco_metrics, indent=2))


if __name__ == '__main__':
    main()
