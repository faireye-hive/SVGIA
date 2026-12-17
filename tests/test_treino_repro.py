"""Regression tests for Image training checkpoints and constrained inference."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree.ElementTree import fromstring

import torch

from svgia.image.gerar import generate
from svgia.image.modelo import Model
from svgia.image.treinar import Data, train
from svgia.vector.vetor import render


class TestImageWorkflow(unittest.TestCase):
    def test_resume_mid_epoch_matches_uninterrupted_training(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / 'train.jsonl'
            rows = [
                dict(prompt='um círculo azul no centro',
                     drawing=f'PAL 1 {30+i} {60+i} {90+i} CIRCLE {124+i} 128 32 0 <END>')
                for i in range(7)
            ]
            data.write_text('\n'.join(json.dumps(row) for row in rows), encoding='utf-8')
            args = dict(data=data, steps=8, batch=2, seed=2026, threads=1, device='cpu',
                        dim=16, heads=4, layers=1, context=48, lr=0.001, save_every=2,
                        out=root / 'full.pt', resume=False)
            train(SimpleNamespace(**args))
            split = root / 'split.pt'
            train(SimpleNamespace(**(args | dict(out=split, steps=3))))
            train(SimpleNamespace(**(args | dict(out=split, resume=True))))
            full = torch.load(args['out'], weights_only=True)
            resumed = torch.load(split, weights_only=True)
            self.assertEqual(full['step'], 8)
            original = args['out'].read_bytes()
            with self.assertRaisesRegex(ValueError, 'checkpoint já existe'):
                train(SimpleNamespace(**args))
            self.assertEqual(args['out'].read_bytes(), original)
            with self.assertRaisesRegex(ValueError, 'caminhos diferentes'):
                train(SimpleNamespace(**(args | dict(out=data))))
            self.assertEqual(full['training'], resumed['training'])
            torch.testing.assert_close(full['model'], resumed['model'], rtol=0, atol=0)
            torch.testing.assert_close(full['optimizer'], resumed['optimizer'], rtol=0, atol=0)
            for key, value, message in [
                ('seed', 4, '--seed'),
                ('batch', 3, '--batch'),
            ]:
                with self.assertRaisesRegex(ValueError, message):
                    train(SimpleNamespace(**(args | dict(out=split, resume=True, steps=9) | {key: value})))
            data.write_text(data.read_text(encoding='utf-8') + '\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '--data'):
                train(SimpleNamespace(**(args | dict(out=split, resume=True, steps=9))))

    def test_data_rejects_invalid_drawings_with_source_line(self):
        with TemporaryDirectory() as folder:
            data = Path(folder) / 'train.jsonl'
            for drawing, msg in [
                ('PAL 1 0 0 0 CIRCLE 123 128 32 0', 'sequência incompleta'),
                ('PAL 1 0 0 0 <END>', 'pelo menos uma forma'),
                ('PAL 1 0 0 0 CIRCLE 123 128 32 1 <END>', 'número inválido'),
            ]:
                data.write_text('\n' + json.dumps(dict(prompt='um círculo', drawing=drawing)), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, rf'train\.jsonl:2: .*{msg}'):
                    Data(data, 48)
            data.write_text('\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'dataset vazio'):
                Data(data, 48)

    def test_generation_checks_length_before_cache_and_uses_minimum_context(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        model = Model(dim=16, heads=4, layers=1, context=14).eval()
        with patch.object(model, 'forward_with_cache', wraps=model.forward_with_cache) as forward:
            with self.assertRaisesRegex(ValueError, 'prompt longo demais'):
                generate(model, 'um círculo')
            forward.assert_not_called()
        # Three prefix tokens and the shortest complete possible drawing (11 tokens).
        drawing = generate(model, 'círculo')
        self.assertEqual(len(drawing.split()), 11)
        self.assertEqual(drawing, generate(model, 'círculo', use_cache=False))
        self.assertEqual(len(fromstring(render(drawing))), 1)

    def test_sampling_seed_is_independent_of_global_torch_rng(self):
        torch.set_num_threads(1)
        model = Model(dim=16, heads=4, layers=1, context=48).eval()
        first = generate(model, 'uma casa azul', 0.8, seed=2026)
        torch.rand(11)
        second = generate(model, 'uma casa azul', 0.8, seed=2026)
        self.assertEqual(first, second)
        fromstring(render(first))


if __name__ == '__main__':
    unittest.main()
