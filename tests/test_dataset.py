import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from unicodedata import normalize
from xml.etree.ElementTree import fromstring

from svgia.vector import vetor


PROJECT = Path(__file__).resolve().parents[1]


def drawing(x):
    return f'PAL 1 1 2 3 CIRCLE {x} 128 16 0 <END>'


def run(tool, *args):
    return subprocess.run([sys.executable, '-m', tool, *map(str, args)],
                          cwd=PROJECT, capture_output=True, text=True, check=False)


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]


class DatasetTest(unittest.TestCase):
    def test_synthetic_cli_creates_nested_paths_and_stable_preview(self):
        with TemporaryDirectory() as temp:
            parent = Path(temp)
            dataset = parent / 'train' / 'data.jsonl'
            preview = parent / 'preview' / 'demo.svg'
            args = ('--count', 64, '--seed', 11, '--out', dataset, '--preview', preview)
            process = run('svgia.vector.vetor', *args)
            self.assertEqual(process.returncode, 0, process.stderr)
            rows = read_rows(dataset)
            self.assertEqual(len(rows), 64)
            svg = fromstring(preview.read_text(encoding='utf8'))
            self.assertEqual(svg.tag, '{http://www.w3.org/2000/svg}svg')
            self.assertEqual(preview.read_text(encoding='utf8'), vetor.render(rows[0]['drawing']))
            contents = dataset.read_bytes()
            self.assertEqual(run('svgia.vector.vetor', *args).returncode, 0)
            self.assertEqual(dataset.read_bytes(), contents)

    def test_synthetic_cli_rejects_path_alias_without_overwriting(self):
        with TemporaryDirectory() as temp:
            original = Path(temp) / 'dataset.jsonl'
            original.write_text('existing dataset', encoding='utf8')
            alias = original.with_suffix('.svg')
            alias.symlink_to(original)
            process = run('svgia.vector.vetor', '--out', original, '--preview', alias, '--count', 1)
            self.assertNotEqual(process.returncode, 0)
            self.assertIn('caminhos diferentes', process.stderr)
            self.assertEqual(original.read_text(encoding='utf8'), 'existing dataset')

    def test_late_failure_keeps_both_original_artifacts(self):
        with TemporaryDirectory() as temp:
            dataset = Path(temp) / 'original.jsonl'
            preview = Path(temp) / 'original.svg'
            dataset.write_text('old dataset', encoding='utf8')
            preview.write_text('old preview', encoding='utf8')
            argv = ['vetor.py', '--count', '2', '--out', str(dataset), '--preview', str(preview)]
            samples = [
                {'prompt': 'árvore', 'drawing': drawing(50)},
                {'prompt': 'flor', 'drawing': ''},
            ]
            with patch.object(sys, 'argv', argv), patch.object(vetor, 'example', side_effect=samples), contextlib.redirect_stderr(io.StringIO()) as errors:
                with self.assertRaises(SystemExit):
                    vetor.main()
            self.assertIn('exemplo gerado 2', errors.getvalue())
            self.assertEqual(dataset.read_text(encoding='utf8'), 'old dataset')
            self.assertEqual(preview.read_text(encoding='utf8'), 'old preview')
            self.assertEqual(len(list(Path(temp).iterdir())), 2)

    def test_portuguese_nfc_and_context_budget(self):
        self.assertEqual(vetor.encode('um coração'), vetor.encode(normalize('NFD', 'um coração')))
        with self.assertRaisesRegex(ValueError, 'contexto insuficiente'):
            vetor.validate_image_row({'prompt': 'um coração', 'drawing': drawing(44)}, 10)

    def test_curated_cli_keeps_related_designs_and_metadata_together(self):
        samples = [
            {'id': 'a', 'prompt': ' Uma Casa! ', 'drawing': drawing(10), 'group': 'source-1', 'license': 'CC0-1.0'},
            {'id': 'b', 'prompt': 'uma casa', 'drawing': drawing(20), 'source': 'Original'},
            {'id': 'c', 'prompt': 'uma árvore', 'drawing': '  ' + drawing(20).replace(' ', '  ')},
            {'id': 'd', 'prompt': 'uma flor', 'drawing': drawing(30), 'group': 'source-1', 'note': {'author': 'Example'}},
            {'id': 'e', 'prompt': 'um gato', 'drawing': drawing(40)},
            {'id': 'f', 'prompt': 'uma nuvem', 'drawing': drawing(50)},
        ]
        with TemporaryDirectory() as temp:
            temp = Path(temp)
            source = temp / 'curated.jsonl'
            source.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in samples), encoding='utf8')
            train = temp / 'train' / 'data.jsonl'
            validation = temp / 'validation' / 'data.jsonl'
            args = ('--input', source, '--train', train, '--validation', validation, '--seed', 33, '--validation-fraction', 0.4)
            process = run('svgia.data.preparar_dataset', *args)
            self.assertEqual(process.returncode, 0, process.stderr)
            report = json.loads(process.stdout)
            self.assertEqual((report['rows'], report['groups']), (6, 3))
            train_samples, validation_samples = read_rows(train), read_rows(validation)
            self.assertTrue(train_samples and validation_samples)
            train_ids = {row['id'] for row in train_samples}
            grouped = {'a', 'b', 'c', 'd'}
            self.assertTrue(grouped.issubset(train_ids) or grouped.isdisjoint(train_ids))
            self.assertEqual(sorted(train_samples + validation_samples, key=lambda row: row['id']), samples)
            contents = (train.read_bytes(), validation.read_bytes())
            self.assertEqual(run('svgia.data.preparar_dataset', *args).returncode, 0)
            self.assertEqual((train.read_bytes(), validation.read_bytes()), contents)

    def test_curated_cli_reports_bad_line_and_preserves_existing_outputs(self):
        with TemporaryDirectory() as temp:
            temp = Path(temp)
            source, train, validation = (temp / name for name in ('source.jsonl','train.jsonl','validation.jsonl'))
            valid = json.dumps({'prompt': 'um gato', 'drawing': drawing(55)})
            source.write_text(valid + '\n{"broken":\n', encoding='utf8')
            train.write_text('old train', encoding='utf8')
            validation.write_text('old validation', encoding='utf8')
            process = run('svgia.data.preparar_dataset', '--input', source, '--train', train, '--validation', validation)
            self.assertNotEqual(process.returncode, 0)
            self.assertIn('source.jsonl:2:', process.stderr)
            self.assertEqual(train.read_text(encoding='utf8'), 'old train')
            self.assertEqual(validation.read_text(encoding='utf8'), 'old validation')

    def test_curated_cli_refuses_an_impossible_split_and_unknown_words(self):
        with TemporaryDirectory() as temp:
            temp = Path(temp)
            source, train, validation = (temp / name for name in ('source.jsonl','train.jsonl','validation.jsonl'))
            args = ('--input', source, '--train', train, '--validation', validation)
            rows = [{'prompt':'uma ave', 'drawing':drawing(55)}, {'prompt':'um gato', 'drawing':drawing(65)}]
            source.write_text('\n'.join(json.dumps(row) for row in rows), encoding='utf8')
            failing = run('svgia.data.preparar_dataset', *args)
            self.assertNotEqual(failing.returncode, 0)
            self.assertIn('fora do vocabulário', failing.stderr)
            allowed = run('svgia.data.preparar_dataset', *args, '--allow-unk')
            self.assertEqual(allowed.returncode, 0, allowed.stderr)
            self.assertEqual(json.loads(allowed.stdout)['unknown_prompt_tokens'], 1)
            rows[1]['drawing'] = rows[0]['drawing']
            source.write_text('\n'.join(json.dumps(row) for row in rows), encoding='utf8')
            self.assertIn('mesmo grupo', run('svgia.data.preparar_dataset', *args, '--allow-unk').stderr)

    def test_split_treats_identical_encoded_unknown_prompts_as_one_group(self):
        with TemporaryDirectory() as temp:
            source, train, validation = [Path(temp, name) for name in ('source.jsonl', 'train.jsonl', 'val.jsonl')]
            source.write_text('\n'.join(json.dumps({'prompt': text, 'drawing': drawing(i + 25)}) for i, text in enumerate((
                'uma ave azul', 'uma coruja azul', 'um gato azul',
            ))), encoding='utf8')
            result = run('svgia.data.preparar_dataset', '--input', source, '--train', train,
                         '--validation', validation, '--allow-unk')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)['groups'], 2)
            left, right = [{tuple(vetor.encode(row['prompt'])) for row in read_rows(path)}
                           for path in (train, validation)]
            self.assertFalse(left & right)


if __name__ == '__main__':
    unittest.main()
