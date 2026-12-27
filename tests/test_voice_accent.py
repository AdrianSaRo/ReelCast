import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import voice_accent as va  # noqa: E402
import new_identity  # noqa: E402


class CountZetas(unittest.TestCase):
    def test_z_and_soft_c(self):
        self.assertEqual(va.count_zetas("zanahoria cena cinco"), 3)
        self.assertEqual(va.count_zetas("Gracias"), 1)
        self.assertEqual(va.count_zetas("Ocúpate"), 0)

    def test_hard_c_and_accents(self):
        self.assertEqual(va.count_zetas("casa copa cuco"), 0)
        self.assertEqual(va.count_zetas("cé cí"), 2)
        self.assertEqual(va.count_zetas("CENA"), 1)

    def test_phrases_have_zetas(self):
        self.assertTrue(all(va.count_zetas(p) > 0 for p in va.PHRASES))


class ParsePitch(unittest.TestCase):
    def test_ok(self):
        self.assertEqual(va.parse_pitch("90-150"), (90.0, 150.0))
        self.assertEqual(va.parse_pitch(" 170 - 225 "), (170.0, 225.0))

    def test_bad(self):
        for s in ("150-90", "90", "a-b", "90-90", ""):
            with self.subTest(s=s), self.assertRaises(ValueError):
                va.parse_pitch(s)


class Score(unittest.TestCase):
    def test_perfect_take(self):
        self.assertEqual(va.score(3, 3, 0, 15, 120, 120), 0)

    def test_penalties(self):
        self.assertEqual(va.score(3, 1, 0, 15, 120, 120), 2)         # dos zetas perdidas
        self.assertEqual(va.score(3, 3, 2, 15, 120, 120), 1)         # dos "dj"
        self.assertEqual(va.score(3, 3, 0, 7, 120, 120), 2)          # lenta
        self.assertEqual(va.score(3, 3, 0, 25, 120, 120), 4)         # rapida
        self.assertAlmostEqual(va.score(3, 3, 0, 15, 240, 120), 3)   # una octava = 12 semitonos / 4

    def test_no_pitch_is_discarded(self):
        self.assertEqual(va.score(3, 3, 0, 15, float("nan"), 120), math.inf)

    def test_better_take_has_lower_score(self):
        self.assertLess(va.score(3, 3, 0, 15, 120, 120), va.score(3, 2, 0, 15, 120, 120))


class PickDistinct(unittest.TestCase):
    def test_picks_far_apart(self):
        pos = [0, 1, 10, 11]
        chosen = va.pick_distinct(pos, lambda i, j: -abs(pos[i] - pos[j]), 2)
        self.assertEqual(sorted(pos[i] for i in chosen), [0, 11])

    def test_fewer_than_n(self):
        self.assertEqual(len(va.pick_distinct([1, 2], lambda i, j: 0.0, 5)), 2)


class Text(unittest.TestCase):
    def test_text_is_union_of_phrases(self):
        self.assertEqual(new_identity.TEXT, " ".join(va.PHRASES))
        self.assertEqual(new_identity.TEXT, (
            "¡Hola! Gracias por quedarte, que hoy empezamos con cinco cenas sencillas. El jueves hago lentejas "
            "con zanahoria y un poco de arroz. Y el último truco te hace ahorrar en cada cesta de la compra."))

    def test_heavy_imports_not_loaded(self):
        for mod in ("torch", "librosa", "chatterbox"):
            self.assertNotIn(mod, sys.modules)


if __name__ == "__main__":
    unittest.main()
