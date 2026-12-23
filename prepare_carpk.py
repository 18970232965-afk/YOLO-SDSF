#!/usr/bin/env python3
"""Stage the historical CARPK YOLO split with its matching COCO ground truth."""
import argparse
from collections import Counter
import json
from pathlib import Path
from shutil import copyfile

import yaml


EXPECTED = {'train': (989, 42274), 'val': (459, 47500)}
IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg'}


def inspect_split(source, split):
    image_dir, label_dir = (source / kind / split for kind in ('images', 'labels'))
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())
    labels = {p.stem: p for p in label_dir.glob('*.txt') if p.is_file()}
    stems = {p.stem for p in images}
    if len(images) != len(stems) or stems != labels.keys():
        raise ValueError(f'{split}: image and label stems must be unique and match exactly')
    counts = {}
    for image in images:
        count = 0
        for line_no, line in enumerate(labels[image.stem].read_text(encoding='utf-8').splitlines(), 1):
            row = line.split()
            if not row:
                continue
            if len(row) != 5 or row[0] != '0':
                raise ValueError(f'{labels[image.stem]}:{line_no}: expected a class-0 YOLO box')
            xywh = tuple(map(float, row[1:]))
            if not all(0 <= x <= 1 for x in xywh) or min(xywh[2:]) <= 0:
                raise ValueError(f'{labels[image.stem]}:{line_no}: invalid normalized YOLO box')
            count += 1
        counts[image.name] = count
    observed = len(images), sum(counts.values())
    if observed != EXPECTED[split]:
        raise ValueError(f'{split}: expected {EXPECTED[split]} (images, boxes), got {observed}')
    return images, labels, counts


def normalize_coco(data, val_counts):
    """Fix the legacy ID formats without recomputing boxes, remapping classes or reordering rows."""
    if [(c['id'], c['name']) for c in data['categories']] != [(0, 'car')]:
        raise ValueError('Expected one COCO category: id 0, name car')
    images, annotations = data['images'], data['annotations']
    old_ids = [im['id'] for im in images]
    names = [im['file_name'] for im in images]
    if (len(set(old_ids)) != len(images) or len(set(names)) != len(images)
            or set(names) != val_counts.keys()):
        raise ValueError('COCO IDs/filenames must be unique and match images/val')
    if all(isinstance(i, str) and i for i in old_ids):
        image_map = dict(zip(old_ids, range(1, len(old_ids) + 1)))
    elif all(type(i) is int for i in old_ids):
        image_map = {i: i for i in old_ids}
    else:
        raise ValueError('COCO image IDs must be either all strings or all integers')

    ann_ids = {a['id'] for a in annotations}
    if len(ann_ids) != len(annotations) or any(type(i) is not int or i < 0 for i in ann_ids):
        raise ValueError('COCO annotation IDs must be unique nonnegative integers')
    shift = int(0 in ann_ids)
    ann_counts = Counter()
    for ann in annotations:
        if ann['image_id'] not in image_map or ann['category_id'] != 0:
            raise ValueError('COCO annotation has an unknown image ID or non-car category')
        ann_counts[ann['image_id']] += 1
    if any(ann_counts[i] != val_counts[name] for i, name in zip(old_ids, names)):
        raise ValueError('COCO and YOLO validation box counts disagree for at least one image')
    return {**data,
            'info': data.get('info', {'description': 'CARPK senior val, integer image IDs only'}),
            'licenses': data.get('licenses', []),
            'images': [{**im, 'id': image_map[im['id']]} for im in images],
            'annotations': [{**a, 'id': a['id'] + shift, 'image_id': image_map[a['image_id']]}
                            for a in annotations]}


def prepare(source, ground_truth, output):
    source = Path(source).expanduser().resolve(strict=True)
    output = Path(output).expanduser()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Output already exists: {output}')
    output = output.resolve()
    if output.is_relative_to(source):
        raise ValueError('Output must be outside the source directory')
    splits = {split: inspect_split(source, split) for split in EXPECTED}
    if splits['train'][1].keys() & splits['val'][1].keys():
        raise ValueError('Train and validation image stems overlap')
    gt = json.loads(Path(ground_truth).expanduser().read_text(encoding='utf-8-sig'))
    gt = normalize_coco(gt, splits['val'][2])

    output.mkdir(parents=True, exist_ok=False)
    for split, (images, labels, _) in splits.items():
        imdir, labdir = output / 'images' / split, output / 'labels' / split
        imdir.mkdir(parents=True)
        labdir.mkdir(parents=True)
        for image in images:
            (imdir / image.name).symlink_to(image.resolve(strict=True))
            label = labels[image.stem]
            copyfile(label, labdir / label.name)
    json_path = output / 'annotations/instances_val_ids_fixed.json'
    json_path.parent.mkdir()
    json_path.write_text(json.dumps(gt, ensure_ascii=False), encoding='utf-8')
    data = output / 'carpk.yaml'
    config = {'path': '.', 'train': 'images/train', 'val': 'images/val', 'names': ['car'],
              'json_file': json_path.relative_to(output).as_posix()}
    data.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Root with images/{train,val} and labels/{train,val}')
    parser.add_argument('--gt', type=Path, required=True, help='Matching legacy or ID-fixed validation COCO JSON')
    parser.add_argument('--output', type=Path, required=True, help='New directory outside the source tree')
    args = parser.parse_args()
    try:
        print(prepare(args.source, args.gt, args.output))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f'Error: {error}\n')
