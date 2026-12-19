"""El retrato se comparte entre videos con la misma identidad y no entre identidades distintas."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import make_short  # noqa: E402

CFG = {"identity_prefix": "Foto", "style_suffix": "luz", "seed": 1, "width": 720, "height": 1280, "refs": []}


class PortraitCache(unittest.TestCase):
    def path(self, slug, **extra):
        return make_short.portrait_path(ROOT / "work" / slug, dict(CFG, **extra), SimpleNamespace())[0]

    def test_compartido_entre_videos(self):
        self.assertEqual(self.path("uno"), self.path("dos"))

    def test_distinto_si_cambia_la_identidad(self):
        self.assertNotEqual(self.path("uno"), self.path("uno", identity_prefix="Otra"))


if __name__ == "__main__":
    unittest.main()
