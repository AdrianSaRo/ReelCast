import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import make_short  # noqa: E402

IDENTITIES = sorted(p.name for p in (ROOT / "config/identities").iterdir() if p.is_dir())
VIDEO = json.loads((ROOT / "config/video.json").read_text(encoding="utf-8"))


def args(identity, **kw):
    return argparse.Namespace(**{"identity": identity, "ref_audio": None, "ref_text": None, **kw})


class RealIdentities(unittest.TestCase):
    def test_default_identity_exists(self):
        self.assertIn(make_short.DEFAULT_IDENTITY, IDENTITIES)

    def test_each_identity_is_complete(self):
        for name in IDENTITIES:
            with self.subTest(identity=name):
                a, cfg = args(name), dict(VIDEO)
                make_short.load_identity(a, cfg)  # sale si falta identity.json, una ref o la voz
                self.assertTrue(cfg["identity_prefix"].strip())
                self.assertIsInstance(cfg["seed"], int)
                self.assertNotIn("tts", cfg)
                self.assertEqual(cfg["width"], VIDEO["width"])
                for key in ("refs", "refs_quality"):
                    self.assertTrue(cfg[key], key)
                    for ref in cfg[key]:
                        self.assertEqual((ROOT / ref).read_bytes()[:8], b"\x89PNG\r\n\x1a\n", ref)
                self.assertTrue(a.ref_text)
                with wave.open(a.ref_audio) as w:
                    self.assertGreater(w.getnframes() / w.getframerate(), 1.0)


class Merge(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        p = mock.patch.object(make_short, "ROOT", self.root)
        p.start()
        self.addCleanup(p.stop)
        for f in ("ref.png", "hq.png", "voz.wav"):
            (self.root / f).write_bytes(b"x")
        (self.root / "voz.txt").write_text("  hola  \n", encoding="utf-8")
        self.write({"seed": 7, "refs": ["ref.png"], "refs_quality": ["ref.png", "hq.png"],
                    "tts": {"ref_audio": "voz.wav", "ref_text_file": "voz.txt"}})

    def write(self, data):
        d = self.root / "config/identities/eva"
        d.mkdir(parents=True, exist_ok=True)
        (d / "identity.json").write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")

    def fails(self, a, fragment):
        with self.assertRaises(SystemExit) as cm:
            make_short.load_identity(a, {})
        self.assertIn(fragment, str(cm.exception))

    def test_identity_overrides_video_config(self):
        a, cfg = args("eva"), {"seed": 1, "width": 720}
        make_short.load_identity(a, cfg)
        self.assertEqual((cfg["seed"], cfg["width"]), (7, 720))
        self.assertEqual(a.ref_audio, str(self.root / "voz.wav"))
        self.assertEqual(a.ref_text, "hola")
        self.assertEqual(make_short.ref_list(a, cfg), [str(self.root / "ref.png")])
        a.refs_quality = True
        self.assertEqual(len(make_short.ref_list(a, cfg)), 2)

    def test_cli_voice_has_priority(self):
        a = args("eva", ref_audio="otra.wav", ref_text="otro")
        make_short.load_identity(a, {})
        self.assertEqual((a.ref_audio, a.ref_text), ("otra.wav", "otro"))

    def test_unknown_or_path_like_name(self):
        for name in ("nadie", "../identities/eva", "eva/"):
            with self.subTest(name=name):
                self.fails(args(name), "disponibles: eva")

    def test_missing_file(self):
        (self.root / "hq.png").unlink()
        self.fails(args("eva"), "faltan ficheros")

    def test_invalid_definition(self):
        for data in ("{", {"tts": {"ref_audio": "voz.wav"}}, "[1]"):
            with self.subTest(data=data):
                self.write(data)
                self.fails(args("eva"), "no valido")


class Helpers(unittest.TestCase):
    def test_slugify(self):
        self.assertEqual(make_short.slugify("¡3 Trucos: súper AHORRO!"), "3-trucos-super-ahorro")
        self.assertEqual(make_short.slugify("¿?"), "short")
        self.assertEqual(len(make_short.slugify("a" * 80)), 48)

    def test_variant_only_changes_first_scene_and_copies(self):
        script = {"hooks": ["A", "B", "C"], "scenes": [{"text": "A"}, {"text": "resto"}]}
        self.assertEqual([s["text"] for s in make_short.variant_scenes(script, 2)], ["C", "resto"])
        self.assertEqual(script["scenes"][0]["text"], "A")

    def faces(self, flags, cap=12):
        sc = [{"text": f"t{i}", "duration_hint": 5, **({} if f is None else {"face": f})}
              for i, f in enumerate(flags)]
        a = argparse.Namespace(face_max_s=cap, face_crop="auto", face_seed=42)
        # sin audio en disco: se usa duration_hint
        with mock.patch.object(make_short, "tts_path", lambda w, t, a: (Path("/no/existe") / t, t)), \
                contextlib.redirect_stdout(io.StringIO()):
            return sorted(make_short.face_idx(a, Path("/no/existe"), sc))

    def test_face_selection_and_cap(self):
        self.assertEqual(self.faces([None, None, None]), [0, 2])
        self.assertEqual(self.faces([False, True, None]), [1])
        self.assertEqual(self.faces([True, True, True]), [0, 1])
        self.assertEqual(self.faces([True, True], cap=4), [])


if __name__ == "__main__":
    unittest.main()
