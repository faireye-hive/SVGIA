import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from svgia.evaluation.avaliar_imagem import generated_score, inspect_generated
from svgia.vector.estilos import styled_example
from svgia.vector.vetor import COLORS


def example(color):
    return styled_example(Random(9), COLORS, 'anime', attributes={'hair': color, 'shirt': 'verde', 'eyes': 'marrom'})


class EvaluationTests(unittest.TestCase):
    def test_a_valid_svg_with_the_wrong_color_is_not_a_correct_prediction(self):
        truth, other = example('azul'), example('roxo')
        result, *_ = inspect_generated(truth['drawing'], lambda: other['drawing'])
        self.assertTrue(result['svg_valid'])
        self.assertTrue(result['rig_valid'])
        self.assertEqual(result['traits'], {
            'eye_style': True, 'eye_color': True, 'hair_shape': True, 'hair_color': False,
            'shirt_color': True, 'mouth': True, 'arm_pose': True,
        })

    def test_invalid_output_does_not_improve_trait_denominator(self):
        truth = example('azul')
        result, _, svg, _ = inspect_generated(truth['drawing'], lambda: 'PAL 1 1 1 1 <END>')
        self.assertFalse(result['svg_valid'])
        self.assertIsNone(svg)
        self.assertTrue(result['rig_expected'])
        self.assertEqual(len(result['traits']), 7)
        self.assertFalse(any(result['traits'].values()))

    def test_file_report_includes_both_svgs_and_predictor_receives_only_prompt(self):
        truth = example('azul')
        asked = []
        with TemporaryDirectory() as root:
            data = Path(root, 'test.jsonl')
            samples = Path(root, 'results')
            data.write_text((json.dumps(truth) + '\n') * 2, encoding='utf8')
            def predict(prompt):
                asked.append(prompt)
                return truth['drawing']
            report = generated_score(data, predict, 1, samples_dir=samples)
            self.assertEqual(asked, [truth['prompt']])
            self.assertEqual(report['valid_svg'], 1)
            self.assertEqual(report['available_distinct_prompts'], 1)
            self.assertTrue((samples / '000001-reference.svg').is_file())
            self.assertTrue((samples / '000001-generated.svg').is_file())
            self.assertEqual(json.loads((samples / 'report.json').read_text()), report)
            with self.assertRaises(FileExistsError):
                generated_score(data, predict, 1, samples_dir=samples)
            with self.assertRaisesRegex(ValueError, '--generate'):
                generated_score(data, predict, 2)


if __name__ == '__main__':
    unittest.main()
