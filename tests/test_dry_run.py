"""Simulacion del pipeline sobre una copia minima del repo: sin venvs, third_party, modelos, .env ni ffmpeg."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = json.loads((ROOT / "examples/guion.json").read_text(encoding="utf-8"))


class DryRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.repo = Path(tmp.name) / "repo"
        skip = shutil.ignore_patterns("__pycache__", "_*", "pronunciacion.json")
        for d in ("scripts", "config", "examples", "assets/music"):
            shutil.copytree(ROOT / d, cls.repo / d, ignore=skip)
        # PATH con un unico 'pgrep' falso: no hay ffmpeg/nvidia-smi y no se toca ningun proceso real
        stubs = Path(tmp.name) / "bin"
        stubs.mkdir()
        (stubs / "pgrep").write_text("#!/bin/sh\nexit 1\n")
        (stubs / "pgrep").chmod(0o755)
        cls.env = {k: v for k, v in os.environ.items() if not k.startswith("GEMINI_")}
        cls.env.update(PATH=str(stubs), PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")

    def make_short(self, *extra):
        # puerto 1: nunca consultar un ComfyUI que este corriendo en la maquina
        r = subprocess.run([sys.executable, str(self.repo / "scripts/make_short.py"), "--dry-run",
                            "--comfy", "127.0.0.1:1", *extra],
                           env=self.env, capture_output=True, text=True, encoding="utf-8", timeout=60)
        self.assertFalse((self.repo / "work").exists(), "el dry-run no debe escribir en work/")
        return r

    def manual(self, *extra, path=None):
        return self.make_short("--manual", str(path or self.repo / "examples/guion.json"), *extra)

    def test_full_plan_for_every_identity(self):
        for d in sorted((self.repo / "config/identities").iterdir()):
            with self.subTest(identity=d.name):
                r = self.manual("--identity", d.name, "--variants", "A,B,C")
                self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
                for stage in ("script", "imagenes", "tts", "face", "mix", "subs", "render", "metadata"):
                    self.assertIn(f"== {stage}", r.stdout)
                for cmd in ("flux_gen.py", "tts.py", "face.py", "ffmpeg", "audio_mix.py", "subs.py", "render.py"):
                    self.assertIn(cmd, r.stdout)
                for hook in EXAMPLE["hooks"]:
                    self.assertIn(hook, r.stdout)
                ident = json.loads((d / "identity.json").read_text(encoding="utf-8"))
                self.assertIn(ident["identity_prefix"], r.stdout)
                self.assertIn(str(self.repo / ident["tts"]["ref_audio"]), r.stdout)
                self.assertTrue(r.stdout.rstrip().endswith("fin del plan (dry-run)"))

    def test_only_and_no_face(self):
        r = self.manual("--only", "render")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("render.py", r.stdout)
        self.assertNotIn("flux_gen.py", r.stdout)
        r = self.manual("--no-face")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("face.py", r.stdout)

    def test_topic_stops_before_calling_the_api(self):
        r = self.make_short("--topic", "ahorro")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("no se llama a la API", r.stdout)
        self.assertNotIn("== tts", r.stdout)

    def test_bad_input_fails(self):
        bad = self.repo.parent / "bad.json"
        bad.write_text(json.dumps({**EXAMPLE, "hooks": []}), encoding="utf-8")
        for r, msg in ((self.manual(path=bad), "Guion invalido"),
                       (self.manual("--identity", "nadie"), "inexistente"),
                       (self.manual("--variants", "D"), "--variants")):
            self.assertNotEqual(r.returncode, 0)
            self.assertIn(msg, r.stderr)


if __name__ == "__main__":
    unittest.main()
