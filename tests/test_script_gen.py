import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import script_gen  # noqa: E402

EXAMPLE = json.loads((ROOT / "examples/guion.json").read_text(encoding="utf-8"))


class Validate(unittest.TestCase):
    def setUp(self):
        self.d = copy.deepcopy(EXAMPLE)

    def assertError(self, fragment):
        errs = script_gen.validate(self.d)
        self.assertTrue(any(fragment in e for e in errs), f"{fragment!r} no esta en {errs}")

    def test_example_is_valid(self):
        self.assertEqual(script_gen.validate(self.d), [])

    def test_root_must_be_object(self):
        self.assertEqual(len(script_gen.validate([self.d])), 1)

    def test_every_required_key(self):
        for k in ("topic", "value", "proof", "cta", "title", "description", "hooks", "hashtags", "scenes"):
            with self.subTest(k=k):
                self.d = copy.deepcopy(EXAMPLE)
                del self.d[k]
                self.assertError(f"'{k}'")

    def test_hooks(self):
        self.d["hooks"] = self.d["hooks"][:2]
        self.assertError("exactamente 3")

    def test_hashtags(self):
        self.d["hashtags"] = ["ahorro"]
        self.assertError("'#'")

    def test_scene_count(self):
        for n in (2, 13):
            with self.subTest(n=n):
                self.d["scenes"] = [EXAMPLE["scenes"][0]] * n
                self.assertError("entre 3 y 12")

    def test_first_scene_matches_first_hook(self):
        self.d["scenes"][0]["text"] = "otro texto"
        self.assertError("igual a hooks[0]")

    def test_non_string_first_scene_text_reports_instead_of_crashing(self):
        for bad in (None, 5, ["x"]):
            with self.subTest(bad=bad):
                self.d["scenes"][0]["text"] = bad
                self.assertError("scenes[0].text")

    def test_duration_hint(self):
        for bad in (None, "3", True, 0.4, 15.1):
            with self.subTest(bad=bad):
                self.d["scenes"][1]["duration_hint"] = bad
                self.assertError("scenes[1].duration_hint")

    def test_spoken_text_rules(self):
        self.d["scenes"][1]["text"] = "Mira \U0001F525"
        self.assertError("emojis")
        self.d["scenes"][1]["text"] = "Voz generada por IA"
        self.assertError("solo en metadata")

    def test_image_source_required(self):
        del self.d["scenes"][1]["image_prompt"]
        self.assertError("'image_prompt' o 'image_file'")

    def test_image_file(self):
        sc = self.d["scenes"][1]
        del sc["image_prompt"]
        sc["image_file"] = "examples/guion.json"  # relativa a la raiz; solo se comprueba que exista
        self.assertEqual(script_gen.validate(self.d), [])
        sc["fit"] = "stretch"
        self.assertError(".fit")
        sc["fit"], sc["face"] = "cover", True
        self.assertError("no pueden coincidir")
        sc["image_file"] = "no/existe.png"
        self.assertError("no existe")


class Loading(unittest.TestCase):
    def test_load_manual_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text("{", encoding="utf-8")
            for path, msg in ((bad, "mal formado"), (Path(tmp) / "no.json", "No existe")):
                with self.assertRaises(SystemExit) as cm:
                    script_gen.load_manual(path)
                self.assertIn(msg, str(cm.exception))

    def test_check(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(script_gen.check(EXAMPLE, "x"), EXAMPLE)
        with self.assertRaises(SystemExit) as cm:
            script_gen.check({}, "x")
        self.assertIn("Guion invalido (x)", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
