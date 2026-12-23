import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


CLI = Path(__file__).resolve().parents[1] / 'prepare_carpk.py'


class CarpkPreparationTests(unittest.TestCase):
    def test_migrates_original_export_and_accepts_fixed_export_without_reindexing(self):
        from prepare_carpk import normalize_coco

        categories = [{'id': 0, 'name': 'car', 'supercategory': 'mark'}]
        images = [{'id': name, 'file_name': name + '.png', 'width': 1280, 'height': 720}
                  for name in ('b', 'a')]
        box = {'category_id': 0, 'bbox': [1.01, 2.03, 20.17, 30.22], 'area': 608.125,
               'iscrowd': 0}
        rows = [{**box, 'id': 0, 'image_id': 'a'}, {**box, 'id': 1, 'image_id': 'b'}]
        data = {'categories': categories, 'images': images, 'annotations': rows}
        before = json.dumps(data)
        expected_images = {'a.png': 1, 'b.png': 1}
        out = normalize_coco(data, expected_images)
        self.assertEqual(json.dumps(data), before)
        self.assertEqual(out['images'], [{**images[0], 'id': 1}, {**images[1], 'id': 2}])
        self.assertEqual(out['annotations'], [{**rows[0], 'id': 1, 'image_id': 2},
                                              {**rows[1], 'id': 2, 'image_id': 1}])
        self.assertEqual(out['categories'], categories)
        self.assertEqual(normalize_coco(out, expected_images), out)

    def test_rejects_val_ground_truth_with_wrong_per_image_box_counts(self):
        from prepare_carpk import normalize_coco

        gt = {'categories': [{'id': 0, 'name': 'car'}],
              'images': [{'id': 7, 'file_name': 'a.png'}, {'id': 9, 'file_name': 'b.png'}],
              'annotations': [{'id': i, 'image_id': 7, 'category_id': 0, 'bbox': [2, 3, 8, 9],
                               'area': 72, 'iscrowd': 0} for i in (1, 2)]}
        with self.assertRaisesRegex(ValueError, 'box counts'):
            normalize_coco(gt, {'a.png': 1, 'b.png': 1})

    def test_cli_refuses_existing_output_before_writing(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source'
            source.mkdir()
            sentinel = root / 'output'
            sentinel.mkdir()
            (sentinel / 'keep.txt').write_text('preserve')
            result = subprocess.run([sys.executable, '-B', str(CLI), '--source', str(source),
                                     '--gt', str(source / 'missing.json'), '--output', str(sentinel)],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Output already exists', result.stderr)
            self.assertEqual(list(sentinel.iterdir()), [sentinel / 'keep.txt'])
            self.assertEqual((sentinel / 'keep.txt').read_text(), 'preserve')
