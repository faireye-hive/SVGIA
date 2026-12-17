"""Contratos dos comandos após mover as implementações para svgia/."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from xml.etree.ElementTree import parse


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = "um personagem anime de cabelo azul longo, caminhando para a direita"


class CliLayoutTest(unittest.TestCase):
    def run_without_site_packages(self, cwd, *params):
        process = subprocess.run(
            [sys.executable, "-E", "-S", *map(str, params)],
            cwd=cwd, capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(process.returncode, 0, process.stderr or process.stdout)
        self.assertEqual(process.stderr, "")
        return process.stdout

    def test_legacy_style_script_from_another_directory_matches_module(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            old = self.run_without_site_packages(
                folder, ROOT / "estilos.py", "--seed", "42", "--out", "legacy"
            )
            new = self.run_without_site_packages(
                ROOT, "-m", "svgia.vector.estilos", "--seed", "42", "--out", folder / "new"
            )
            self.assertEqual(old, new)
            for name in ("anime.svg", "cartoon.svg", "chibi.svg"):
                with self.subTest(name=name):
                    self.assertEqual(
                        (folder / "legacy" / name).read_bytes(),
                        (folder / "new" / name).read_bytes(),
                    )

    def test_procedural_motion_entry_points_do_not_need_ml_dependencies(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            self.run_without_site_packages(
                ROOT, "-m", "svgia.motion.animar", SAMPLE,
                "--demo", "--out", folder / "new.svg"
            )
            self.run_without_site_packages(
                ROOT, "-m", "animar", SAMPLE,
                "--demo", "--out", folder / "legacy.svg"
            )
            self.assertEqual(
                (folder / "legacy.svg").read_bytes(), (folder / "new.svg").read_bytes()
            )
            self.assertEqual(parse(folder / "new.svg").getroot().tag,
                             "{http://www.w3.org/2000/svg}svg")
