import unittest

import yaml

from reproduce import experiment
from ultralytics.nn import modules, tasks
from ultralytics.nn.modules import context_blocks, learnable_hr_detail_stem


class ManuscriptModuleNames(unittest.TestCase):
    def test_old_imports_and_yaml_tokens_still_resolve(self):
        for source, old, new in (
            (learnable_hr_detail_stem, 'LearnableHRDetailStem', 'SDES'),
            (context_blocks, 'P2P34OverLoCKLiteV2ContextGate', 'HSDCF'),
        ):
            with self.subTest(module=new):
                cls = getattr(modules, new, None)
                self.assertIsNotNone(cls, f'Missing public class {new}')
                self.assertEqual(cls.__name__, new)
                self.assertIs(getattr(source, old), cls)
                self.assertIs(getattr(tasks, old), cls)
                self.assertIs(getattr(tasks, new), cls)

    def test_paper_yaml_uses_paper_names_without_replacing_p2_layers(self):
        _, path, _ = experiment('visdrone', 'full')
        graph = yaml.safe_load(path.read_text())
        layers = graph['backbone'] + graph['head']
        self.assertEqual(layers[0][2], 'SDES')
        self.assertEqual(layers[19][2], 'HSDCF')
        self.assertEqual(layers[20:22], [[[19, 18, 2], 1, 'Concat', [1]], [-1, 3, 'C2f', [128]]])
        self.assertEqual(layers[-1], [[21, 24, 27, 30], 1, 'Detect', ['nc']])
