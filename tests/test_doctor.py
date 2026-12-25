"""Pruebas de scripts/doctor.py: sin GPU ni herramientas reales."""
import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import doctor  # noqa: E402


def facts(**over):
    base = {
        "system": "Linux",
        "gpu": {"name": "RTX 2060", "total": 6144, "free": 5800},
        "tools": {n: True for n in doctor.TOOLS},
        "filters": set(doctor.FFMPEG_FILTERS),
        "encoders": set(doctor.FFMPEG_ENCODERS) | {"h264_nvenc"},
        "libgl": True,
        "font": True,
        "ram": 16 * doctor.GIB,
        "disk_free": 300 * doctor.GIB,
        "present_bytes": 0,
        "repos": {r: True for r in doctor.REPOS},
        "venvs": {d: [] for d in doctor.VENVS},
        "models": {m: True for m in [*doctor.MODEL_FILES, *doctor.HF_MODELS]},
        "env_exists": True,
        "env_defined": {"GEMINI_API_KEY"},
        "env_known": ["GEMINI_API_KEY", "HF_TOKEN"],
    }
    base.update(over)
    return base


def not_installed(**over):
    return facts(repos={}, venvs={}, models={}, env_exists=False, env_defined=set(), **over)


def by_id(checks, cid):
    return next(c for c in checks if c["id"] == cid)


class EvaluateTest(unittest.TestCase):
    def test_all_ready(self):
        checks = doctor.evaluate(facts())
        self.assertEqual(doctor.exit_code(checks), 0)
        self.assertEqual({c["status"] for c in checks}, {"ok", "info"})
        self.assertIn("Todo listo", doctor.render(checks))

    def test_not_installed_is_not_an_error(self):
        checks = doctor.evaluate(not_installed())
        self.assertEqual(doctor.exit_code(checks), 0)
        self.assertEqual(by_id(checks, "repos")["fix"], "./setup.sh repos")
        self.assertEqual(by_id(checks, "venv_venv")["fix"], "./setup.sh envs")
        self.assertTrue(by_id(checks, "modelos")["fix"].startswith("./setup.sh models"))
        self.assertEqual(by_id(checks, "env")["status"], "pendiente")

    def test_system_requirements_fail(self):
        cases = {
            "os": {"system": "Darwin"},
            "gpu": {"gpu": None},
            "tool_uv": {"tools": {n: n != "uv" for n in doctor.TOOLS}},
            "ffmpeg_filtros": {"filters": set(doctor.FFMPEG_FILTERS) - {"ass"}},
            "libgl": {"libgl": False},
        }
        for cid, over in cases.items():
            with self.subTest(cid):
                checks = doctor.evaluate(facts(**over))
                self.assertEqual(by_id(checks, cid)["status"], "falta")
                self.assertTrue(by_id(checks, cid)["fix"])
                self.assertEqual(doctor.exit_code(checks), 1)

    def test_small_gpu_fails_and_busy_gpu_warns(self):
        small = doctor.eval_gpu({"name": "x", "total": 4096, "free": 4000})
        self.assertEqual(small[0]["status"], "falta")
        busy = doctor.evaluate(facts(gpu={"name": "x", "total": 6144, "free": 1000}))
        self.assertEqual(by_id(busy, "vram_libre")["status"], "aviso")
        self.assertEqual(doctor.exit_code(busy), 0)

    def test_warnings_do_not_block(self):
        checks = doctor.evaluate(facts(encoders=set(doctor.FFMPEG_ENCODERS), font=False))
        self.assertEqual(by_id(checks, "ffmpeg_nvenc")["status"], "aviso")
        self.assertEqual(by_id(checks, "fuente")["status"], "aviso")
        self.assertEqual(doctor.exit_code(checks), 0)

    def test_disk(self):
        g = doctor.GIB
        self.assertEqual(doctor.eval_disk(10 * g, 0, True)["status"], "falta")
        self.assertEqual(doctor.eval_disk(10 * g, (doctor.DISK_TOTAL_GIB - 5) * g, True)["status"], "ok")
        self.assertEqual(doctor.eval_disk(1 * g, 0, False)["status"], "ok")
        self.assertEqual(doctor.eval_disk(1 * g, (doctor.DISK_TOTAL_GIB + 5) * g, True)["status"], "aviso")

    def test_incomplete_venv(self):
        venvs = {d: [] for d in doctor.VENVS}
        venvs[".venv"] = ["torch"]
        self.assertEqual(by_id(doctor.evaluate(facts(venvs=venvs)), "venv_venv")["status"], "pendiente")


class ParsingTest(unittest.TestCase):
    def test_ffmpeg_list(self):
        text = "Filters:\n  T.. = Timeline support\n ... ass  V->V  Render ASS\n V....D libx264  H.264\n"
        names = doctor.parse_ffmpeg_list(text)
        self.assertLessEqual({"ass", "libx264"}, names)

    def test_requirements(self):
        text = "# x\n--extra-index-url u\ntorch==2.0+cu1\nHuggingface_Hub==1\npkg @ git+https://x\nw==1; os_name=='nt'\n"
        self.assertEqual(doctor.parse_requirements(text), {"torch", "huggingface-hub", "pkg"})

    def test_env_keys_never_return_values(self):
        text = "# comentario\nGEMINI_API_KEY=secreto\nFAL_KEY=\nexport HF_TOKEN='abc'\n# GEMINI_MODEL=\n"
        self.assertEqual(doctor.env_keys(text), ["GEMINI_API_KEY", "HF_TOKEN"])
        self.assertIn("GEMINI_MODEL", doctor.env_keys(text, include_commented=True))


class ProbeTest(unittest.TestCase):
    def test_probes_on_empty_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text("GEMINI_API_KEY=supersecreto\n", encoding="utf-8")
            (root / ".env.example").write_text("GEMINI_API_KEY=\n", encoding="utf-8")
            with mock.patch.object(doctor, "run", return_value=None), \
                    mock.patch.dict("os.environ", {"HF_HUB_CACHE": str(root / "hf")}):
                checks = doctor.evaluate(doctor.gather(root))
            self.assertEqual(by_id(checks, "repos")["status"], "pendiente")
            self.assertNotIn("supersecreto", json.dumps(checks))

    def test_venv_packages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "requirements").mkdir()
            (root / "requirements/tts.txt").write_text("a-b==1\nc==2\n", encoding="utf-8")
            self.assertIsNone(doctor.probe_venv(root, ".venv", "tts"))
            (root / ".venv/bin").mkdir(parents=True)
            (root / ".venv/bin/python").touch()
            (root / ".venv/lib/python3.12/site-packages/a_b-1.dist-info").mkdir(parents=True)
            self.assertEqual(doctor.probe_venv(root, ".venv", "tts"), ["c"])

    def test_json_output(self):
        out = io.StringIO()
        with mock.patch.object(doctor, "gather", return_value=facts(gpu=None)), contextlib.redirect_stdout(out):
            code = doctor.main(["--json"])
        data = json.loads(out.getvalue())
        self.assertEqual((code, data["exit_code"], data["ok"]), (1, 1, False))


class DriftTest(unittest.TestCase):
    """doctor.py debe seguir a setup.sh y make_short.py."""
    setup = (ROOT / "setup.sh").read_text(encoding="utf-8")

    def test_tools_required_by_setup(self):
        self.assertLessEqual(set(re.findall(r"^need (\S+)", self.setup, re.M)), set(doctor.TOOLS))

    def test_venvs(self):
        names = set(re.findall(r"^  venv (\w+)", self.setup, re.M))
        self.assertEqual(names, set(doctor.VENVS.values()))

    def test_models(self):
        text = self.setup.replace("$C/", "third_party/ComfyUI/models/").replace("$E/", "assets/models/enhance/")
        for dest in re.findall(r"^  get (\S+)", text, re.M):
            self.assertIn(dest, doctor.MODEL_FILES)
        for repo in doctor.HF_MODELS:
            self.assertIn(repo, self.setup)

    def test_free_vram_threshold(self):
        src = (ROOT / "scripts/make_short.py").read_text(encoding="utf-8")
        self.assertEqual(int(re.search(r"^FACE_MIN_FREE = (\d+)", src, re.M).group(1)), doctor.VRAM_FREE_MIN_MIB)


if __name__ == "__main__":
    unittest.main()
