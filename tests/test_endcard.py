"""Cartel final (endcard): validacion del guion, escena anadida al spec y PNG de marca."""
import argparse
import contextlib
import copy
import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import make_short  # noqa: E402
import script_gen  # noqa: E402

EXAMPLE = json.loads((ROOT / "examples/guion.json").read_text(encoding="utf-8"))
VENV = ROOT / ".venv/bin/python"


class Validate(unittest.TestCase):
    def setUp(self):
        self.d = copy.deepcopy(EXAMPLE)

    def assertError(self, fragment):
        errs = script_gen.validate(self.d)
        self.assertTrue(any(fragment in e for e in errs), f"{fragment!r} no esta en {errs}")

    def test_absent_means_active_by_default(self):
        self.assertNotIn("endcard", self.d)
        self.assertEqual(script_gen.validate(self.d), [])
        self.assertEqual(script_gen.validate_endcard(self.d.get("endcard"), "endcard"), [])

    def test_false_disables_it(self):
        self.d["endcard"] = False
        self.assertEqual(script_gen.validate(self.d), [])

    def test_custom_values(self):
        self.d["endcard"] = {"web": "tusitio.es", "segundos": 3}
        self.assertEqual(script_gen.validate(self.d), [])
        self.d["endcard"] = {"segundos": 0.5}
        self.assertEqual(script_gen.validate(self.d), [])

    def test_bad_endcard(self):
        for bad, fragment in (("si", "false u objeto"),
                              (True, None),          # true = por defecto, valido
                              ({"web": "  "}, ".web"),
                              ({"web": 5}, ".web"),
                              ({"segundos": 0.4}, ".segundos"),
                              ({"segundos": 16}, ".segundos"),
                              ({"segundos": True}, ".segundos"),
                              ({"segundos": "3"}, ".segundos"),
                              ({"segundso": 3}, "desconocida")):
            with self.subTest(bad=bad):
                self.d["endcard"] = bad
                if fragment is None:
                    self.assertEqual(script_gen.validate(self.d), [])
                else:
                    self.assertError(fragment)


class Config(unittest.TestCase):
    def test_defaults_when_absent(self):
        self.assertEqual(make_short.endcard_cfg({}), script_gen.ENDCARD)
        self.assertEqual(make_short.endcard_cfg({}), {"web": "yumeee.es", "segundos": 2.5})

    def test_false_is_no_endcard(self):
        self.assertIsNone(make_short.endcard_cfg({"endcard": False}))

    def test_dict_overrides_only_the_given_keys(self):
        self.assertEqual(make_short.endcard_cfg({"endcard": {"segundos": 4}}),
                         {"web": "yumeee.es", "segundos": 4})


class Spec(unittest.TestCase):
    """stage_render en dry-run: comprueba la escena final que entra en spec_<v>.json."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name) / "work"
        self.a = argparse.Namespace(
            no_face=True, no_enhance=True, force=False, nvenc=False, face_crop="auto",
            face_seed=42, face_max_s=12.0, comfy="127.0.0.1:1",
            ref_audio=None, ref_text=None, tts_dtype=None, refs_quality=False)
        self.cfg = {"identity_prefix": "x", "style_suffix": "y", "seed": 1,
                    "width": 1080, "height": 1920, "refs": []}
        self.scenes = [{"text": f"frase {i}", "image_prompt": "prompt", "duration_hint": 3.0}
                       for i in range(3)]
        self.dry = make_short.DRY
        make_short.DRY = True
        self.addCleanup(setattr, make_short, "DRY", self.dry)

    def spec(self, script):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            specs = make_short.stage_render(self.a, self.work, {"A": list(self.scenes)},
                                            self.cfg, script)
        return specs["A"], out.getvalue()

    def test_endcard_is_one_more_screen_scene(self):
        spec, log = self.spec({})
        last = spec["scenes"][-1]
        self.assertEqual(last["type"], "screen")
        self.assertEqual(last["fit"], "contain")
        self.assertEqual(last["duration"], 2.5)
        self.assertTrue(last["src"].endswith(".png"))
        self.assertIn("endcard", Path(last["src"]).name)
        self.assertIn("--endcard-png", log)          # el PNG se pinta en .venv (Pillow)
        self.assertEqual(len(spec["scenes"]), len(self.scenes) + 1)

    def test_no_endcard_keeps_the_old_spec(self):
        off, _ = self.spec({"endcard": False})
        absent, _ = self.spec({})
        self.assertEqual(len(off["scenes"]), len(self.scenes))
        self.assertNotEqual(off, absent)
        self.assertNotIn("screen", [s.get("type") for s in off["scenes"]])
        # sin cartel, el resto del spec (audio/subs/out y las escenas de audio) no cambia
        self.assertEqual(off["scenes"], absent["scenes"][:-1])
        for k in ("audio", "subs", "out"):
            self.assertEqual(off[k], absent[k])

    def test_custom_web_and_seconds(self):
        spec, log = self.spec({"endcard": {"web": "otra.es", "segundos": 4}})
        base, _ = self.spec({})
        last, first = spec["scenes"][-1], base["scenes"][-1]
        self.assertEqual(last["duration"], 4)
        self.assertEqual(first["duration"], 2.5)
        self.assertIn("--endcard-web otra.es", log)
        self.assertNotEqual(last["src"], first["src"])   # la web entra en el hash del PNG

    def test_audio_scenes_keep_their_durations(self):
        off, _ = self.spec({"endcard": False})
        on, _ = self.spec({})
        self.assertEqual([s["duration"] for s in on["scenes"][:-1]],
                         [s["duration"] for s in off["scenes"]])


class Png(unittest.TestCase):
    @unittest.skipUnless(VENV.is_file(), "sin .venv (Pillow)")
    def test_png_is_1080x1920(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cartel.png"
            r = subprocess.run([str(VENV), str(ROOT / "scripts/make_short.py"),
                                "--endcard-png", out, "--endcard-web", "yumeee.es"],
                               capture_output=True, text=True, encoding="utf-8", timeout=120)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            data = out.read_bytes()
            self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
            w, h = struct.unpack(">II", data[16:24])
            self.assertEqual((w, h), (1080, 1920))
            self.assertGreater(len(data), 20_000)   # fondo liso, pero no un PNG vacio


if __name__ == "__main__":
    unittest.main()
