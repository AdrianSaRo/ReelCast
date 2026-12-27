"""envload, funciones puras de subs.py y sintaxis de setup.sh."""
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import envload  # noqa: E402

HAS_PYSUBS2 = importlib.util.find_spec("pysubs2") is not None


class EnvLoad(unittest.TestCase):
    def test_parsing_and_precedence(self):
        text = ('# comentario\nA=1\nexport B="dos # no es comentario"\nC=\'tres\'\n'
                'D=cuatro # comentario\nE=\nsin_igual\nF=a=b\nYA=archivo\n')
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"YA": "entorno"}, clear=True):
            p = Path(tmp) / ".env"
            p.write_text(text, encoding="utf-8")
            loaded = envload.load(p)
            self.assertEqual(loaded, {"A": "1", "B": "dos # no es comentario", "C": "tres",
                                      "D": "cuatro", "F": "a=b"})
            self.assertEqual(dict(os.environ), {**loaded, "YA": "entorno"})
            self.assertEqual(envload.load(Path(tmp) / "no-existe"), {})


def words(*w):
    return [{"w": t, "s": float(i), "e": i + 0.8} for i, t in enumerate(w)]


@unittest.skipUnless(HAS_PYSUBS2, "requiere pysubs2 (requirements/pipeline.txt)")
class Subs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import subs
        cls.subs = subs

    def test_align_same_length_keeps_timings_and_script_spelling(self):
        got = self.subs.align_script(words("ola", "mundo"), "Hola, mundo.")
        self.assertEqual([(w["w"], w["s"]) for w in got], [("Hola,", 0.0), ("mundo.", 1.0)])

    def test_align_different_length_covers_same_span(self):
        got = self.subs.align_script(words("x", "y"), "uno dos tres")
        self.assertEqual([w["w"] for w in got], ["uno", "dos", "tres"])
        self.assertAlmostEqual(got[0]["s"], 0.0)
        self.assertAlmostEqual(got[-1]["e"], 1.8)
        for a, b in zip(got, got[1:]):
            self.assertAlmostEqual(a["e"], b["s"])

    def test_saved_timings_are_not_reused_if_voice_changed(self):
        with tempfile.TemporaryDirectory() as tmp:
            w, voice = Path(tmp) / "words.json", Path(tmp) / "voice.wav"
            voice.touch()
            self.assertFalse(self.subs.words_fresh(w, voice))
            w.touch()
            os.utime(voice, (100, 100))
            self.assertTrue(self.subs.words_fresh(w, voice))
            os.utime(w, (50, 50))
            self.assertFalse(self.subs.words_fresh(w, voice))

    def test_chunk_limits(self):
        groups = lambda w, **kw: [[x["w"] for x in g] for g in self.subs.chunk(words(*w), 3, **kw)]
        self.assertEqual(groups(["a", "b", "c", "d"]), [["a", "b", "c"], ["d"]])
        self.assertEqual(groups(["a.", "b", "c"]), [["a."], ["b", "c"]])
        self.assertEqual(groups(["abcde", "fghij", "k"], max_chars=10), [["abcde", "fghij"], ["k"]])

    def test_build_ass(self):
        import pysubs2
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "s.ass")
            self.assertEqual(self.subs.build_ass(words("hola", "a", "todos", "ya"), out), 2)
            ass = pysubs2.load(out)
            self.assertEqual((ass.info["PlayResX"], ass.info["PlayResY"]), ("1080", "1920"))
            first, second = ass.events
            self.assertEqual((first.start, first.end, second.start), (0, 2800, 3000))
            self.assertEqual(first.text, "{\\kf100}HOLA {\\kf100}A {\\kf80}TODOS")


class Setup(unittest.TestCase):
    @unittest.skipUnless(shutil.which("bash"), "sin bash")
    def test_setup_sh_syntax(self):
        r = subprocess.run(["bash", "-n", str(ROOT / "setup.sh")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
