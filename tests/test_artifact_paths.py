"""Regression tests for preserving input checkpoints during conversion."""
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from svgia.image.exportar_onnx import export_model
from svgia.image.modelo import Model
from svgia.image.modelo_io import load_image_model, save_int8_checkpoint
from svgia.vector.vetor import VOCAB


HAS_ONNX = all(find_spec(name) is not None for name in ('numpy', 'onnx', 'onnxruntime'))


class ArtifactPathsTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / 'checkpoint.pt'

    def write_checkpoint(self):
        torch.set_num_threads(1)
        model = Model(dim=24, layers=1, heads=2, context=16)
        torch.save({'config': model.config, 'model': model.state_dict(),
                    'vocab': VOCAB, 'optimizer': {}, 'step': 5}, self.source)
        return self.source.read_bytes()

    def test_quantize_rejects_identical_and_aliased_paths(self):
        self.source.write_bytes(b'original')
        symbolic, hard = self.root / 'symbolic.pt', self.root / 'hard.pt'
        symbolic.symlink_to(self.source)
        hard.hardlink_to(self.source)
        for alias in (self.source, symbolic, hard):
            with self.subTest(alias=alias):
                with self.assertRaisesRegex(ValueError, 'caminhos diferentes'):
                    save_int8_checkpoint(self.source, alias)
                self.assertEqual(alias.read_bytes(), b'original')
        self.assertTrue(symbolic.is_symlink())

    def test_onnx_rejects_any_pair_of_aliases(self):
        self.source.write_bytes(b'original')
        onnx_path = self.root / 'export.onnx'
        manifest = self.root / 'export.manifest.json'
        with self.assertRaisesRegex(ValueError, 'caminhos diferentes'):
            export_model(self.source, self.source)
        onnx_path.symlink_to(self.source)
        try:
            with self.assertRaisesRegex(ValueError, 'caminhos diferentes'):
                export_model(self.source, onnx_path)
        finally:
            onnx_path.unlink()
        manifest.hardlink_to(self.source)
        with self.assertRaisesRegex(ValueError, 'caminhos diferentes'):
            export_model(self.source, onnx_path)
        self.assertFalse(onnx_path.exists())
        self.assertEqual(self.source.read_bytes(), b'original')
        manifest.unlink()
        manifest.write_bytes(b'copied source checkpoint')
        with self.assertRaisesRegex(ValueError, 'caminhos diferentes'):
            export_model(manifest, onnx_path)
        self.assertEqual(manifest.read_bytes(), b'copied source checkpoint')
        manifest.unlink()
        onnx_path.write_bytes(b'previous ONNX')
        manifest.symlink_to(onnx_path)
        with self.assertRaisesRegex(ValueError, 'caminhos diferentes'):
            export_model(self.source, onnx_path)
        self.assertEqual(onnx_path.read_bytes(), b'previous ONNX')

    def test_cli_exit_reports_path_conflicts_without_converting(self):
        seed = b'original'
        self.source.write_bytes(seed)
        for module in ('svgia.image.quantizar', 'svgia.image.exportar_onnx'):
            with self.subTest(module=module):
                cmd = [sys.executable, '-m', module,
                       '--model', str(self.source), '--out', str(self.source)]
                result = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1],
                                        capture_output=True, text=True, check=False)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn('caminhos diferentes', result.stderr)
                self.assertEqual(self.source.read_bytes(), seed)

    def test_quantize_separate_file_keeps_training_checkpoint(self):
        original = self.write_checkpoint()
        destination = self.root / 'image-int8.pt'
        save_int8_checkpoint(self.source, destination)
        _, checkpoint = load_image_model(destination, threads=1)
        self.assertEqual(checkpoint['source_step'], 5)
        self.assertEqual(checkpoint['quantization'], 'dynamic-int8')
        self.assertEqual(self.source.read_bytes(), original)

    @unittest.skipUnless(HAS_ONNX, 'requires optional ONNX dependencies')
    def test_onnx_failed_runtime_check_does_not_replace_existing_files(self):
        original = self.write_checkpoint()
        destination = self.root / 'image.onnx'
        manifest = self.root / 'image.manifest.json'
        destination.write_bytes(b'previous ONNX')
        manifest.write_bytes(b'previous manifest')
        with patch('numpy.testing.assert_allclose', side_effect=AssertionError('logits differ')):
            with self.assertRaisesRegex(AssertionError, 'logits differ'):
                export_model(self.source, destination)
        self.assertEqual(destination.read_bytes(), b'previous ONNX')
        self.assertEqual(manifest.read_bytes(), b'previous manifest')
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(set(self.root.iterdir()), {self.source, destination, manifest})

    @unittest.skipUnless(HAS_ONNX, 'requires optional ONNX dependencies')
    def test_onnx_separate_file_keeps_training_checkpoint(self):
        original = self.write_checkpoint()
        destination = self.root / 'image.onnx'
        result = export_model(self.source, destination)
        self.assertTrue(result['runtime_equivalence_checked'])
        manifest = json.loads(destination.with_suffix('.manifest.json').read_text())
        self.assertEqual(manifest['context'], 16)
        self.assertEqual(self.source.read_bytes(), original)


if __name__ == '__main__':
    unittest.main()
