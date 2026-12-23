#!/usr/bin/env python3
"""Prepare the exact custom RGB-512 VEDAI horizontal-box split."""
import argparse
import json
from pathlib import Path

from PIL import Image
import yaml

CATEGORY_IDS = (1, 2, 4, 5, 9, 10, 11, 23)
CLASS_INDEX = {category: i for i, category in enumerate(CATEGORY_IDS)}
NAMES = ('car', 'truck', 'tractor', 'camping_car', 'van', 'other', 'pickup', 'boat')
SPLIT_FILE = Path(__file__).resolve().parent / 'configs/vedai_split_seed42.json'
SUFFIXES = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}


def convert_boxes(text):
    labels = []
    for line in filter(str.strip, text.splitlines()):
        vals = [float(x) for x in line.split()]
        if len(vals) != 14:
            raise ValueError('Each original VEDAI annotation row must have 14 fields')
        category = int(vals[3])
        if category not in CLASS_INDEX:
            continue
        xs, ys = vals[6:10], vals[10:14]
        x0, x1 = max(0., min(xs)), min(512., max(xs))
        y0, y1 = max(0., min(ys)), min(512., max(ys))
        if x0 >= x1 or y0 >= y1:
            raise ValueError('Nonpositive clipped VEDAI box')
        xywh = ((x0 + x1) / 1024, (y0 + y1) / 1024, (x1 - x0) / 512, (y1 - y0) / 512)
        labels.append(f'{CLASS_INDEX[category]} ' + ' '.join(f'{x:.8f}' for x in xywh) + '\n')
    return ''.join(labels)


def make_test_gt(images):
    """Read the prepared YOLO labels with the historical original-pixel arithmetic."""
    images = Path(images)
    files = sorted(p for p in images.iterdir() if p.suffix.lower() in SUFFIXES and p.is_file())
    if not files or len({p.stem for p in files}) != len(files):
        raise ValueError('Expected nonempty test images with distinct stems')
    labels = images.parent.parent / 'labels' / images.name
    gt = {'images': [], 'annotations': [], 'categories': [{'id': c, 'name': n}
                                                            for c, n in enumerate(NAMES, 1)]}
    for image_id, p in enumerate(files, 1):
        with Image.open(p) as im:
            w, h = im.size
        if (w, h) != (512, 512):
            raise ValueError(f'Expected 512×512 input image: {p}')
        gt['images'].append({'id': image_id, 'file_name': p.name, 'width': w, 'height': h})
        for line in filter(str.strip, (labels / f'{p.stem}.txt').read_text(encoding='utf-8').splitlines()):
            cls, cx, cy, bw, bh = line.split()
            cls = int(cls)
            cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
            if not (0 <= cls < len(NAMES) and 0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                raise ValueError(f'Invalid prepared VEDAI label for {p.name}')
            box = [(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h]
            gt['annotations'].append({'id': len(gt['annotations']) + 1, 'image_id': image_id,
                                      'category_id': cls + 1, 'bbox': box, 'area': box[2] * box[3], 'iscrowd': 0})
    return gt


def prepare(raw, output):
    raw, output = Path(raw).resolve(strict=True), Path(output).resolve()
    manifest = json.loads(SPLIT_FILE.read_text(encoding='utf-8'))
    all_ids = [name for members in manifest.values() for name in members]
    if len(set(all_ids)) != 1246 or [len(manifest[s]) for s in ('train', 'val', 'test')] != [996, 124, 126]:
        raise ValueError('Wrong VEDAI paper split')
    annotations = {p.stem: p for p in (raw / 'Annotations512').rglob('*.txt') if p.stem.isdigit()}
    colors = {}
    for p in (raw / 'Vehicules512').rglob('*.png'):
        name = p.stem.lower().replace('.', '_')
        if name.endswith('_co'):
            key = name[:-3]
            if key in colors:
                raise ValueError(f'Ambiguous VEDAI RGB input for {key}')
            colors[key] = p
    missing = set(all_ids) - (annotations.keys() & colors.keys())
    if missing:
        raise FileNotFoundError(f'Missing RGB or annotations for {len(missing)} fixed split IDs: {sorted(missing)[:5]}')
    output.mkdir(parents=True, exist_ok=False)
    for split, ids in manifest.items():
        imdir, labdir = output / 'images' / split, output / 'labels' / split
        imdir.mkdir(parents=True)
        labdir.mkdir(parents=True)
        for key in ids:
            with Image.open(colors[key]) as im:
                if im.mode != 'RGB' or im.size != (512, 512):
                    raise ValueError(f'Expected RGB 512×512: {colors[key]}')
            (imdir / f'{key}.png').symlink_to(colors[key])
            (labdir / f'{key}.txt').write_text(convert_boxes(annotations[key].read_text(encoding='utf-8')),
                                               encoding='utf-8')
    config = output / 'data.yaml'
    config.write_text(yaml.safe_dump({'path': '.', **{s: f'images/{s}' for s in manifest}, 'names': list(NAMES)},
                                     sort_keys=False), encoding='utf-8')
    return config


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--raw', type=Path, required=True, help='Contains Annotations512/ and Vehicules512/')
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    print(prepare(args.raw, args.output))
