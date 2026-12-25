#!/usr/bin/env python3
"""Crea una identidad (cara + voz sinteticas) en dos pasos.

  python3 scripts/new_identity.py candidates lucia \\
      --face "Spanish woman about 30 years old, curly red hair" \\
      --voice "Mujer adulta, voz suave y natural, acento castellano de Espana"
  # mira work/identidades/lucia/ (caras.png y voz_N.wav) y elige:
  python3 scripts/new_identity.py create lucia --face 2 --voice 3

El primer paso arranca ComfyUI si hace falta. Las candidatas quedan en work/ (no se versionan);
la identidad elegida, en config/identities/<nombre>/.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import make_short  # noqa: E402  (comfy_up / start_comfy)
import voice_accent  # noqa: E402  (solo stdlib al importar)

SERVER = "127.0.0.1:8188"
PORTRAIT = ("head-and-shoulders portrait, plain white t-shirt, softly blurred home background, natural light, "
            "realistic photography, vertical 9:16 composition, sharp focus, no text, no logos")
FRONT = ("front-facing, looking straight into the camera, relaxed friendly expression with mouth closed, "
         "face centered and large in frame")
SAME = "Photo of the same person as in the reference image, same face, hair, skin and accessories,"
VIEWS = (("34left", "three-quarter view, head turned to the left, neutral expression", 11),
         ("34right", "three-quarter view, head turned to the right, neutral expression", 12),
         ("smile", "front view, looking into the camera, warm open smile", 13))
TEXT = " ".join(voice_accent.PHRASES)    # lo que suena en voz_N.wav y dice voz.txt
ACCENT_PY = ROOT / ".venv-accent/bin/python"


def ensure_comfy():
    if not make_short.comfy_up(SERVER):
        (ROOT / "work").mkdir(exist_ok=True)
        make_short.start_comfy(argparse.Namespace(comfy=SERVER))


def flux(prompt, seed, out, refs=()):
    cmd = [sys.executable, str(ROOT / "scripts/flux_gen.py"), "--prompt", prompt, "--seed", str(seed),
           "--out", str(out), "--server", SERVER]
    if refs:
        cmd += ["--refs", *map(str, refs)]
    subprocess.run(cmd, check=True)


def timbres(out, description, n):
    """Inventa n timbres (timbre_K.wav). Se ejecuta con .venv/bin/python (ver candidates)."""
    import torch
    import soundfile as sf
    from qwen_tts import Qwen3TTSModel
    m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", device_map="cuda",
                                      dtype=torch.float16)
    for old in Path(out).glob("timbre_*.wav"):
        old.unlink()
    for i in range(1, n + 1):
        torch.manual_seed(i)
        w, sr = m.generate_voice_design(text=TEXT, instruct=description, language="Spanish", max_new_tokens=900)
        sf.write(Path(out) / f"timbre_{i}.wav", w[0], sr)
        print(f"timbre_{i}.wav ({len(w[0]) / sr:.1f} s)", flush=True)
        torch.cuda.empty_cache()


def candidates(a, work):
    if not ACCENT_PY.exists():
        sys.exit("falta el entorno de voz castellana (.venv-accent): ejecuta ./setup.sh envs y ./setup.sh models")
    try:
        voice_accent.parse_pitch(a.pitch)
    except ValueError as e:
        sys.exit(str(e))
    work.mkdir(parents=True, exist_ok=True)
    ensure_comfy()
    faces = [work / f"cara_{i}.png" for i in range(1, a.n + 1)]
    for i, f in enumerate(faces, 1):
        flux(f"Photo of a {a.face}, {FRONT}, {PORTRAIT}", a.seed + i, f)
    inputs = [x for f in faces for x in ("-i", str(f))]
    graph = "".join(f"[{i}]scale=360:640[v{i}];" for i in range(a.n))
    graph += "".join(f"[v{i}]" for i in range(a.n)) + (f"hstack={a.n}" if a.n > 1 else "null")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *inputs, "-filter_complex", graph, "-frames:v", "1",
                    str(work / "caras.png")], check=True)
    urllib.request.urlopen(urllib.request.Request(     # libera la GPU para el modelo de voz
        f"http://{SERVER}/free", json.dumps({"unload_models": True, "free_memory": True}).encode(),
        {"Content-Type": "application/json"}), timeout=30).read()
    make_short.wait_vram(3500)
    # procesos separados a proposito: asi se libera la VRAM entre un modelo y otro
    subprocess.run([str(ROOT / ".venv/bin/python"), __file__, "_voices", str(work), a.voice, str(4 * a.n)],
                   check=True)
    subprocess.run([str(ACCENT_PY), str(ROOT / "scripts/voice_accent.py"), str(work), "--n", str(a.n),
                    "--pitch", a.pitch], check=True)
    print(f"\nRevisa {work} (caras.png de izquierda a derecha: 1..{a.n}; voz_N.wav) y luego:\n"
          f"  python3 scripts/new_identity.py create {a.name} --face N --voice N")


def create(a, work):
    face, voice = work / f"cara_{a.face}.png", work / f"voz_{a.voice}.wav"
    for f in (face, voice):
        if not f.exists():
            sys.exit(f"no existe {f}; ejecuta antes 'candidates {a.name}'")
    rel = Path("config/identities") / a.name
    dest = ROOT / rel
    if (dest / "identity.json").exists() and not a.force:
        sys.exit(f"{rel} ya existe (usa --force para reemplazarla)")
    (dest / "refs").mkdir(parents=True, exist_ok=True)
    front = dest / "refs/ref_front.png"
    shutil.copyfile(face, front)
    shutil.copyfile(voice, dest / "voz.wav")
    (dest / "voz.txt").write_text(TEXT, encoding="utf-8")
    ensure_comfy()
    for name, view, seed in VIEWS:
        flux(f"{SAME} {view}, {PORTRAIT}", seed, dest / f"refs/ref_{name}.png", [front])
    refs = [f"{rel}/refs/ref_{n}.png" for n in ("front", *(v[0] for v in VIEWS))]
    cfg = {"identity_prefix": SAME, "portrait_prompt": make_short.PORTRAIT_PROMPT, "seed": 1234,
           "refs": refs[:1], "refs_quality": refs,
           "tts": {"ref_audio": f"{rel}/voz.wav", "ref_text_file": f"{rel}/voz.txt"}}
    (dest / "identity.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"\nIdentidad creada en {rel}. Revisa refs/ y prueba:\n"
          f"  python3 scripts/make_short.py --manual examples/guion.json --identity {a.name}")


def main():
    if sys.argv[1:2] == ["_voices"]:
        timbres(sys.argv[2], sys.argv[3], int(sys.argv[4]))
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("candidates", help="genera caras y voces para elegir")
    c.add_argument("name")
    c.add_argument("--face", required=True, help="descripcion en ingles")
    c.add_argument("--voice", required=True, help="descripcion de la voz")
    c.add_argument("--pitch", default="80-240", metavar="MIN-MAX",
                   help="tono de la voz en Hz, orientativo: hombre 90-150, mujer 170-225 (def.: 80-240)")
    c.add_argument("-n", type=int, default=4)
    c.add_argument("--seed", type=int, default=100)
    k = sub.add_parser("create", help="crea la identidad con la cara y voz elegidas")
    k.add_argument("name")
    k.add_argument("--face", type=int, required=True)
    k.add_argument("--voice", type=int, required=True)
    k.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if not re.fullmatch(r"[a-z0-9_-]+", a.name):
        ap.error("nombre: solo minusculas, numeros, - y _")
    (candidates if a.cmd == "candidates" else create)(a, ROOT / "work/identidades" / a.name)


if __name__ == "__main__":
    main()
