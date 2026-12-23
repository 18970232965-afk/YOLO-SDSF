#!/usr/bin/env python3
"""Prepare VisDrone YOLO labels and COCO validation annotations in a new directory."""
import argparse
import json
from pathlib import Path

from PIL import Image
import yaml

NAMES = ['pedestrian', 'people', 'bicycle', 'car', 'van', 'truck',
         'tricycle', 'awning-tricycle', 'bus', 'motor']
SPLITS = ('VisDrone2019-DET-train', 'VisDrone2019-DET-val')


def convert_split(source, target, coco=None):
    images, annotations = source / 'images', source / 'annotations'
    files = sorted(p for p in images.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'} and p.is_file())
    if not files:
        raise ValueError(f'No images: {images}')
    (target / 'labels').mkdir(parents=True)
    (target / 'images').mkdir()
    for image_id, image in enumerate(files, start=1):
        (target / 'images' / image.name).symlink_to(image)
        with Image.open(image) as handle:
            w, h = handle.size
        if coco is not None:
            coco['images'].append({'id': image_id, 'file_name': image.name, 'width': w, 'height': h})
        labels = []
        label_file = annotations / f'{image.stem}.txt'
        for row in label_file.read_text(encoding='utf-8-sig').splitlines():
            if not row.strip():
                continue
            x, y, bw, bh, score, cls = map(int, row.split(',')[:6])
            if score == 0 or not 1 <= cls <= len(NAMES):
                continue
            xywh = [(x + bw / 2) * (1 / w), (y + bh / 2) * (1 / h), bw * (1 / w), bh * (1 / h)]
            coordinates = [f'{value:.6f}' for value in xywh]
            labels.append(f'{cls - 1} {" ".join(coordinates)}\n')
            if coco is None:
                continue
            # Match the historical YOLO-label-to-COCO conversion and clipping.
            xc, yc, wn, hn = map(float, coordinates)
            box_w, box_h = wn * w, hn * h
            x1, y1 = max(0., xc * w - box_w / 2), max(0., yc * h - box_h / 2)
            box_w, box_h = min(box_w, w - x1), min(box_h, h - y1)
            if min(box_w, box_h) > 0:
                coco['annotations'].append({'id': len(coco['annotations']) + 1, 'image_id': image_id,
                                            'category_id': cls, 'bbox': [x1, y1, box_w, box_h],
                                            'area': box_w * box_h, 'iscrowd': 0})
        (target / 'labels' / f'{image.stem}.txt').write_text(''.join(labels), encoding='utf-8')


def prepare(source, output):
    source, output = Path(source).resolve(strict=True), Path(output).resolve()
    for split in SPLITS:
        for sub in ('images', 'annotations'):
            if not (source / split / sub).is_dir():
                raise FileNotFoundError(source / split / sub)
    output.mkdir(parents=True, exist_ok=False)
    coco = {'images': [], 'annotations': [], 'categories': [{'id': i, 'name': name, 'supercategory': 'object'}
                                                            for i, name in enumerate(NAMES, start=1)]}
    train, val = SPLITS
    convert_split(source / train, output / train)
    convert_split(source / val, output / val, coco)
    json_path = output / val / 'annotations' / 'instances_val.json'
    json_path.parent.mkdir()
    json_path.write_text(json.dumps(coco), encoding='utf-8')
    data = output / 'visdrone.yaml'
    data.write_text(yaml.safe_dump({'path': '.', 'train': f'{train}/images', 'val': f'{val}/images',
                                    'names': NAMES, 'json_file': str(json_path.relative_to(output))},
                                   sort_keys=False), encoding='utf-8')
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Parent of the official train and val folders')
    parser.add_argument('--output', type=Path, required=True, help='New directory; source images are linked, not copied')
    args = parser.parse_args()
    print(prepare(args.source, args.output))
