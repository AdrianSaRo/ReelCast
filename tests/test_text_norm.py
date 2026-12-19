import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import text_norm  # noqa: E402


class Base(unittest.TestCase):
    """Aisla del config/pronunciacion.json local: cada test usa su propio diccionario (o ninguno)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.lex = Path(tmp.name) / "pronunciacion.json"
        p = mock.patch.object(text_norm, "USER_LEX", self.lex)
        p.start()
        self.addCleanup(p.stop)

    def check(self, cases, **kw):
        for src, want in cases.items():
            with self.subTest(src=src):
                self.assertEqual(text_norm.normalize(src, **kw), want)


class Numbers(Base):
    def test_num_es(self):
        for n, want in {
            0: "cero", 16: "dieciséis", 29: "veintinueve", 30: "treinta", 31: "treinta y uno",
            100: "cien", 101: "ciento uno", 555: "quinientos cincuenta y cinco", 1000: "mil",
            2026: "dos mil veintiséis", 1_000_000: "un millón", 2_000_001: "dos millones uno",
            -5: "menos cinco",
        }.items():
            with self.subTest(n=n):
                self.assertEqual(text_norm.num_es(n), want)

    def test_apocope_before_mil_and_millones(self):
        for n, want in {
            21_000: "veintiún mil", 31_000: "treinta y un mil", 101_000: "ciento un mil",
            21_000_000: "veintiún millones", 1_001_000: "un millón mil",
        }.items():
            with self.subTest(n=n):
                self.assertEqual(text_norm.num_es(n), want)

    def test_decimals_and_thousands(self):
        self.check({
            "3,5": "tres coma cinco",
            "3.5": "tres coma cinco",
            "3,05": "tres coma cero cinco",
            "1.500": "mil quinientos",
            "2.000.000": "dos millones",
            "1.500,50": "mil quinientos coma cincuenta",
            "Tengo 3.": "Tengo tres.",
        })

    def test_symbols(self):
        self.check({
            "30%": "treinta por ciento",
            "3,5 %": "tres coma cinco por ciento",
            "100€": "cien euros",
            "€ 20": "veinte euros",
            "5 $": "cinco dólares",
            "2.000.000 €": "dos millones de euros",
            "1 €": "un euro",
            "21 €": "veintiún euros",
            "1,5 €": "uno coma cinco euros",
            "1 $": "un dólar",
            "4x4": "cuatro por cuatro",
            "pan & vino": "pan y vino",
            "2+2": "dos más dos",
        })


class Words(Base):
    def test_acronyms_only_as_whole_uppercase_words(self):
        self.check({
            "La IA y el PC": "La i a y el pe ce",
            "EEUU": "Estados Unidos",
            "VIA PCR ia": "VIA PCR ia",
        })

    def test_profiles(self):
        self.check({"Un error": "Un error"})
        self.check({"Un error, dos Errores, ERROR": "Un errór, dos Errórés, ERRÓR"}, profile="0.6b")

    def test_user_lexicon_case_boundaries_and_longest_first(self):
        self.lex.write_text(json.dumps({"GitHub": "guitjab", "git": "guit", "error": "érror"}), encoding="utf-8")
        self.check({
            "github Github GITHUB": "guitjab Guitjab GUITJAB",
            "git, github, digital": "guit, guitjab, digital",
        })
        # el diccionario del usuario manda sobre el del perfil
        self.check({"error": "érror"}, profile="0.6b")

    def test_without_user_lexicon(self):
        self.assertFalse(self.lex.exists())
        self.check({"github": "github"})

    def test_versioned_example_lexicon_is_usable(self):
        example = json.loads((ROOT / "config/pronunciacion.example.json").read_text(encoding="utf-8"))
        self.assertTrue(example)
        self.assertTrue(all(isinstance(k, str) and isinstance(v, str) and v for k, v in example.items()))
        self.lex.write_text(json.dumps(example), encoding="utf-8")
        for k, v in example.items():
            self.assertEqual(text_norm.normalize(k), v)


if __name__ == "__main__":
    unittest.main()
