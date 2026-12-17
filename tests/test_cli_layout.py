"""Contratos dos comandos do pacote e da estrutura do repositório."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from xml.etree.ElementTree import parse


ROOT = Path(__file__).resolve().parents[1]
SVG_NS = {"svg": "http://www.w3.org/2000/svg"}
SAMPLE = "um personagem anime de cabelo azul longo, caminhando para a direita"


class CliLayoutTest(unittest.TestCase):
    def run_without_site_packages(self, module, *params):
        process = subprocess.run(
            [sys.executable, "-E", "-S", "-m", module, *map(str, params)],
            cwd=ROOT, capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(process.returncode, 0, process.stderr or process.stdout)
        self.assertEqual(process.stderr, "")
        return process.stdout

    def test_repository_root_has_no_python_launchers(self):
        self.assertEqual(sorted(p.name for p in ROOT.glob("*.py")), [])

    def test_procedural_style_command_produces_three_repeatable_svgs(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            first, second = folder / "first", folder / "second"
            module = "svgia.vector.estilos"
            self.assertEqual(
                self.run_without_site_packages(module, "--seed", "42", "--out", first),
                self.run_without_site_packages(module, "--seed", "42", "--out", second),
            )
            for name in ("anime.svg", "cartoon.svg", "chibi.svg"):
                with self.subTest(name=name):
                    self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())
                    self.assertEqual(parse(first / name).getroot().tag, f"{{{SVG_NS['svg']}}}svg")

    def test_procedural_motion_does_not_need_ml_dependencies(self):
        with TemporaryDirectory() as temp:
            target = Path(temp) / "demo.svg"
            self.run_without_site_packages("svgia.motion.animar", SAMPLE, "--demo", "--out", target)
            root = parse(target).getroot()
            self.assertEqual(root.tag, f"{{{SVG_NS['svg']}}}svg")
            self.assertTrue(root.findall(".//svg:animateTransform", SVG_NS))
