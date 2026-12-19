"""stop_comfy solo debe ver el ComfyUI de esta copia del repo."""
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import make_short


class ComfyPids(unittest.TestCase):
    def test_no_alcanza_otras_instalaciones(self):
        with mock.patch.object(make_short, "ROOT", Path("/tmp/re el+cast")):
            ajeno = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)",
                                      "/otro/third_party/ComfyUI/main.py"])
            propio = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)",
                                       "/tmp/re el+cast/third_party/ComfyUI/main.py"])
            try:
                self.assertEqual(make_short.comfy_pids(), [str(propio.pid)])
            finally:
                for p in (ajeno, propio):
                    p.kill()
                    p.wait()


if __name__ == "__main__":
    unittest.main()
