import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
import yaml

from reproduce import EXPERIMENTS, experiment, stage_dataset
from prepare_vedai import convert_boxes, make_test_gt
from paper_repro.runtime import category_map, match_evaluation_images
from paper_repro.scoring import score_predictions


class PaperTests(unittest.TestCase):
    def test_all_registered_presets_resolve_to_packaged_models(self):
        for dataset, variants in EXPERIMENTS.items():
            for variant in variants:
                with self.subTest(dataset=dataset, variant=variant):
                    _, model, _ = experiment(dataset, variant)
                    self.assertTrue(model.is_file(), f'Missing model configuration: {model}')

    def test_paper_uses_full_depth_not_reduced_08(self):
        spec, model, recipe = experiment('visdrone', 'full')
        graph = yaml.safe_load(model.read_text())
        self.assertEqual((graph['backbone'][4][1], graph['backbone'][6][1]), (6, 6))
        self.assertEqual(graph['head'][9][3][-2:], [0.35, 0.35])
        self.assertEqual(spec['paper_row_training_epoch'], 88)
        self.assertEqual(recipe['epochs'], 100)
        self.assertEqual(experiment('carpk', 'full')[2]['optimizer'], 'AdamW')
        self.assertEqual(experiment('vedai', 'full')[2]['epochs'], 150)
        with self.assertRaises(ValueError):
            experiment('visdrone', '08')

    def test_category_ids_and_exact_image_coverage(self):
        gt = {'categories': [{'id': 0, 'name': 'car'}],
              'images': [{'id': 7, 'file_name': 'a.png'}]}
        self.assertEqual(category_map(gt, {0: 'car'}), [0])
        self.assertEqual(list(match_evaluation_images(gt, ['some/a.png']).values()), [7])
        with self.assertRaises(ValueError):
            match_evaluation_images(gt, ['some/b.png'])
        with self.assertRaises(ValueError):
            category_map(gt, {0: 'van'})

    def test_prepared_vedai_can_train_without_coco_annotations(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / 'train').mkdir()
            (p / 'val').mkdir()
            f = p / 'data.yaml'
            f.write_text('train: train\nval: val\nnames: [car]\ndownload: unused\n')
            result = yaml.safe_load(stage_dataset(f, p / 'new.yaml', 'train').read_text())
            self.assertEqual(Path(result['val']), p / 'val')
            self.assertNotIn('download', result)
            with self.assertRaises(ValueError):
                stage_dataset(f, p / 'again.yaml', 'train', require_gt=True)

    def test_vedai_raw_class_and_coco_geometry(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            imdir, labdir = p / 'images/test', p / 'labels/test'
            imdir.mkdir(parents=True)
            labdir.mkdir(parents=True)
            Image.new('RGB', (512, 512)).save(imdir / '00000001.png')
            raw = '0 0 0 23 0 0 12 22 22 12 4 4 24 24\n0 0 0 31 0 0 12 22 22 12 4 4 24 24\n'
            (labdir / '00000001.txt').write_text(convert_boxes(raw))
            gt = make_test_gt(imdir)
            self.assertEqual(len(gt['annotations']), 1)
            row = gt['annotations'][0]
            self.assertEqual((row['id'], row['image_id'], row['category_id']), (1, 1, 8))
            for v, x in zip(row['bbox'], (12, 4, 10, 20)):
                self.assertAlmostEqual(v, x, places=3)

    def test_ap300_is_not_ap100(self):
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / 'gt.json'
            gt = {'images': [{'id': 1, 'width': 96, 'height': 96}], 'categories': [{'id': 0, 'name': 'car'}],
                  'annotations': [{'id': 1, 'image_id': 1, 'category_id': 0,
                                   'bbox': [10, 10, 10, 10], 'area': 100, 'iscrowd': 0}]}
            f.write_text(json.dumps(gt))
            rows = [{'image_id': 1, 'category_id': 0, 'bbox': [50, 50, 5, 5],
                     'score': 0.9 - i * 0.001} for i in range(100)]
            rows.append({'image_id': 1, 'category_id': 0, 'bbox': [10, 10, 10, 10], 'score': 0.1})
            self.assertEqual(score_predictions(f, rows, 100)['ap'], 0.)
            self.assertGreater(score_predictions(f, rows, 300)['ap'], 0.)
