#!/usr/bin/env python3
"""Diagnostico de ReelCast, antes y despues de instalar. Solo stdlib; no instala, no modifica nada, sin red.

Uso: python3 scripts/doctor.py [--json]
Salida 1 si falta un requisito del sistema; 0 en otro caso (aunque el proyecto no este instalado).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GIB = 1024 ** 3

DISK_TOTAL_GIB = 65          # README: "unos 65 GB de disco libre"
VRAM_TOTAL_MIN_MIB = 6000    # README: GPU de 6 GB (nvidia-smi da 6144)
VRAM_FREE_MIN_MIB = 5000     # FACE_MIN_FREE de make_short.py

# herramienta -> como instalarla
TOOLS = {
    "git": "sudo apt install git",
    "curl": "sudo apt install curl",
    "ffmpeg": "sudo apt install ffmpeg",
    "ffprobe": "sudo apt install ffmpeg",
    "uv": "https://docs.astral.sh/uv/getting-started/installation/",
    "sed": "sudo apt install sed",
    "readlink": "sudo apt install coreutils",
    "pgrep": "sudo apt install procps",
}

# filtros y codificadores que usan make_short.py, render.py, compose_face.py, audio_mix.py y new_identity.py
FFMPEG_FILTERS = (
    "aloop alphamerge alimiter amix apad aresample asplit ass atrim boxblur color colorchannelmixer concat crop "
    "ebur128 eq format fps hstack loudnorm overlay scale setpts setsar sidechaincompress split tpad trim unsharp "
    "volume xfade zoompan"
).split()
FFMPEG_ENCODERS = ("libx264", "aac")

# carpetas que crea `setup.sh repos`
REPOS = ("third_party/ComfyUI", "third_party/ComfyUI/custom_nodes/ComfyUI-GGUF", "third_party/SoulX-FlashHead")

# entorno -> lista de requirements (`setup.sh envs`)
VENVS = {
    ".venv": "tts",
    ".venv-comfyui": "comfyui",
    ".venv-pipeline": "pipeline",
    ".venv-flashhead": "flashhead",
    ".venv-enhance": "enhance",
    ".venv-identity": "identity",
    ".venv-accent": "accent",
}

_C = "third_party/ComfyUI/models"
_E = "assets/models/enhance"
_FH = "third_party/SoulX-FlashHead/models"
# archivos dentro del repo que descarga `setup.sh models`
MODEL_FILES = (
    f"{_C}/unet/flux-2-klein-4b-Q4_K_M.gguf",
    f"{_C}/text_encoders/Qwen3-4B-Q4_K_M.gguf",
    f"{_C}/vae/flux2-vae.safetensors",
    f"{_E}/GFPGANv1.4.pth",
    f"{_E}/detection_Resnet50_Final.pth",
    f"{_E}/parsing_parsenet.pth",
    f"{_E}/face_landmarker.task",
    f"{_FH}/SoulX-FlashHead-1_3B/Model_Lite/diffusion_pytorch_model.safetensors",
    f"{_FH}/SoulX-FlashHead-1_3B/VAE_LTX/diffusion_pytorch_model.safetensors",
    f"{_FH}/wav2vec2-base-960h/model.safetensors",
)

# modelos que `setup.sh models` deja en la cache de HuggingFace -> archivos de pesos
HF_MODELS = {
    "Qwen/Qwen3-TTS-12Hz-1.7B-Base": ("model.safetensors", "speech_tokenizer/model.safetensors"),
    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign": ("model.safetensors", "speech_tokenizer/model.safetensors"),
    "Systran/faster-whisper-large-v3": ("model.bin",),
    "ResembleAI/chatterbox": ("ve.pt", "conds.pt"),
    "ResembleAI/Chatterbox-Multilingual-es-es": ("t3_es_es.safetensors", "s3gen_v3.pt",
                                                 "grapheme_mtl_merged_expanded_v1.json"),
    "facebook/wav2vec2-lv-60-espeak-cv-ft": ("pytorch_model.bin", "config.json", "vocab.json"),
}

SUB_FONT = "DejaVu Sans"  # scripts/subs.py


# ---------------------------------------------------------------- evaluacion (funciones puras)

def check(cid, status, message, fix=None):
    """status: ok | info | aviso | pendiente (aun sin instalar) | falta (requisito del sistema)."""
    return {"id": cid, "status": status, "message": message, "fix": fix}


def eval_os(system):
    if system == "Linux":
        return check("os", "ok", "Linux")
    return check("os", "falta", f"sistema {system}: ReelCast requiere Linux", "usa Linux (probado en Ubuntu)")


def eval_gpu(gpu):
    """gpu: None si no hay nvidia-smi o falla; si no {name, total, free} en MiB."""
    if not gpu:
        return [check("gpu", "falta", "no se detecta GPU NVIDIA (nvidia-smi ausente o con error)",
                      "hace falta una GPU NVIDIA de 6 GB con su driver; comprueba `nvidia-smi`")]
    name, total, free = gpu["name"], gpu["total"], gpu["free"]
    if total < VRAM_TOTAL_MIN_MIB:
        return [check("gpu", "falta", f"{name}: {total} MiB de VRAM, hacen falta 6 GB",
                      "usa una GPU NVIDIA con 6 GB de VRAM o mas")]
    out = [check("gpu", "ok", f"{name}: {total} MiB de VRAM, {free} MiB libres")]
    if free < VRAM_FREE_MIN_MIB:
        out.append(check("vram_libre", "aviso",
                         f"solo {free} MiB libres (la cara hablante pide {VRAM_FREE_MIN_MIB})",
                         "cierra lo que ocupe la GPU antes de generar (mira `nvidia-smi`)"))
    return out


def eval_disk(free_bytes, present_bytes, pending):
    """present_bytes: lo que ya ocupa la instalacion; pending: queda algo por instalar."""
    free = free_bytes / GIB
    if not pending:
        return check("disco", "ok", f"{free:.0f} GB libres; no queda nada por descargar")
    need = max(0.0, DISK_TOTAL_GIB - present_bytes / GIB)
    if need == 0:
        return check("disco", "aviso", f"{free:.0f} GB libres; queda algo por instalar (tamano no estimable)")
    msg = f"{free:.0f} GB libres; faltan unos {need:.0f} GB (de {DISK_TOTAL_GIB} en total)"
    if free < need:
        return check("disco", "falta", msg, "libera espacio en el disco del repo")
    return check("disco", "ok", msg)


def eval_tools(tools):
    """tools: {nombre: bool}."""
    return [check(f"tool_{n}", "ok", f"{n} disponible") if tools.get(n)
            else check(f"tool_{n}", "falta", f"no se encuentra `{n}`", fix)
            for n, fix in TOOLS.items()]


def parse_ffmpeg_list(text):
    """Nombres de `ffmpeg -filters` / `-encoders`: segunda columna de cada linea."""
    return {p[1] for p in (line.split() for line in text.splitlines()) if len(p) >= 2 and p[1] != "="}


def eval_ffmpeg(filters, encoders):
    """filters/encoders: conjuntos de nombres, o None si ffmpeg no se pudo ejecutar."""
    if filters is None or encoders is None:
        return [check("ffmpeg_filtros", "falta", "no se pudo consultar ffmpeg", "sudo apt install ffmpeg")]
    missing = [f for f in FFMPEG_FILTERS if f not in filters] + [e for e in FFMPEG_ENCODERS if e not in encoders]
    if missing:
        out = [check("ffmpeg_filtros", "falta", "a ffmpeg le faltan: " + ", ".join(missing),
                     "instala un ffmpeg completo, con libass y libx264 (sudo apt install ffmpeg)")]
    else:
        out = [check("ffmpeg_filtros", "ok", "ffmpeg tiene los filtros y codificadores necesarios (incluido ass)")]
    if "h264_nvenc" not in encoders:
        out.append(check("ffmpeg_nvenc", "aviso", "ffmpeg sin h264_nvenc: no uses --nvenc"))
    return out


def eval_libgl(present):
    if present:
        return check("libgl", "ok", "libGL.so.1 disponible")
    return check("libgl", "falta", "no se puede cargar libGL.so.1", "sudo apt install libgl1")


def eval_font(present):
    """present: True/False, o None si no se puede saber."""
    if present is None:
        return check("fuente", "info", f"no se pudo comprobar la fuente {SUB_FONT} (sin fc-list)")
    if present:
        return check("fuente", "ok", f"fuente {SUB_FONT} disponible")
    return check("fuente", "aviso", f"falta la fuente {SUB_FONT}: los subtitulos usaran otra",
                 "sudo apt install fonts-dejavu-core")


def eval_ram(total_bytes):
    if total_bytes is None:
        return check("ram", "info", "RAM no detectada")
    return check("ram", "info", f"RAM total: {total_bytes / GIB:.1f} GB (el proyecto no fija un minimo)")


def eval_repos(present):
    missing = [r for r in REPOS if not present.get(r)]
    if missing:
        return check("repos", "pendiente", "repos externos sin clonar: " + ", ".join(missing), "./setup.sh repos")
    return check("repos", "ok", "repos externos clonados")


def norm_pkg(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_requirements(text):
    """Nombres de paquete de un requirements fijado (ignora opciones, comentarios y lineas con marcador)."""
    names = set()
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        m = re.match(r"([A-Za-z0-9][A-Za-z0-9._-]*)\s*(\[[^\]]*\])?\s*(==|@)", line)
        if m and ";" not in line:
            names.add(norm_pkg(m.group(1)))
    return names


def eval_venvs(venvs):
    """venvs: {carpeta: None si no hay python; si no, lista de paquetes que faltan}."""
    out = []
    for d in VENVS:
        missing = venvs.get(d)
        cid = "venv_" + d.lstrip(".")
        if missing is None:
            out.append(check(cid, "pendiente", f"entorno {d} sin crear", "./setup.sh envs"))
        elif missing:
            sample = ", ".join(missing[:3]) + ("..." if len(missing) > 3 else "")
            out.append(check(cid, "pendiente", f"entorno {d} incompleto: faltan {len(missing)} paquetes ({sample})",
                             "./setup.sh envs"))
        else:
            out.append(check(cid, "ok", f"entorno {d} instalado"))
    return out


def eval_models(present):
    """present: {ruta o repo de HF: bool}."""
    names = list(MODEL_FILES) + list(HF_MODELS)
    missing = [n for n in names if not present.get(n)]
    if not missing:
        return check("modelos", "ok", f"modelos descargados ({len(names)} comprobados)")
    return check("modelos", "pendiente", f"faltan {len(missing)} de {len(names)} modelos: " + ", ".join(missing),
                 "./setup.sh models (requiere antes ./setup.sh envs)")


def env_keys(text, include_commented=False):
    """Claves de un .env. Sin include_commented, solo las que tienen valor. Nunca devuelve valores."""
    keys = []
    for line in text.splitlines():
        line = line.strip()
        if include_commented:
            line = line.lstrip("#").strip()
        if line.startswith("export "):
            line = line[7:].lstrip()
        m = re.match(r"([A-Z][A-Z0-9_]*)=(.*)$", line)
        if m and (include_commented or m.group(2).strip().strip("\"'")):
            keys.append(m.group(1))
    return keys


def eval_env(exists, defined, known):
    """exists: hay .env; defined: claves con valor (en .env o en el entorno); known: las de .env.example."""
    out = []
    if not exists:
        out.append(check("env", "pendiente", ".env sin crear", "./setup.sh (o cp .env.example .env)"))
    else:
        have = [k for k in known if k in defined]
        out.append(check("env", "ok", ".env existe; claves con valor: " + (", ".join(have) or "ninguna")))
    if "GEMINI_API_KEY" not in defined:
        out.append(check("gemini", "info", "sin GEMINI_API_KEY: --topic no funciona; usa --manual guion.json"))
    return out


def evaluate(facts):
    checks = [eval_os(facts["system"])]
    checks += eval_gpu(facts["gpu"])
    checks += eval_tools(facts["tools"])
    checks += eval_ffmpeg(facts["filters"], facts["encoders"])
    checks.append(eval_libgl(facts["libgl"]))
    checks.append(eval_font(facts["font"]))
    checks.append(eval_ram(facts["ram"]))
    installed = [eval_repos(facts["repos"]), *eval_venvs(facts["venvs"]), eval_models(facts["models"])]
    pending = any(c["status"] == "pendiente" for c in installed)
    checks.append(eval_disk(facts["disk_free"], facts["present_bytes"], pending))
    checks += installed
    checks += eval_env(facts["env_exists"], facts["env_defined"], facts["env_known"])
    return checks


def exit_code(checks):
    return 1 if any(c["status"] == "falta" for c in checks) else 0


def render(checks):
    labels = {"ok": "OK", "info": "INFO", "aviso": "AVISO", "pendiente": "PENDIENTE", "falta": "FALTA"}
    lines = []
    for c in checks:
        lines.append(f"{'[' + labels[c['status']] + ']':<12}{c['message']}")
        if c["fix"]:
            lines.append(f"{'':<12}-> {c['fix']}")
    count = {s: sum(c["status"] == s for c in checks) for s in labels}
    lines.append("")
    if count["falta"]:
        lines.append(f"Faltan requisitos del sistema ({count['falta']}): arreglalos antes de instalar o generar.")
    elif count["pendiente"]:
        lines.append("Requisitos del sistema correctos. Aun no esta instalado del todo: ./setup.sh")
    else:
        lines.append("Todo listo.")
    if count["aviso"]:
        lines.append(f"Avisos que no bloquean: {count['aviso']}.")
    return "\n".join(lines)


# ---------------------------------------------------------------- sondas (solo lectura)

def run(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def probe_gpu():
    out = run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"])
    try:
        name, total, free = out.splitlines()[0].rsplit(",", 2)
        return {"name": name.strip(), "total": int(total), "free": int(free)}
    except (AttributeError, IndexError, ValueError):
        return None


def probe_libgl():
    try:
        ctypes.CDLL("libGL.so.1")
        return True
    except OSError:
        return False


def probe_ram():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return None


def hf_cache():
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    home = os.environ.get("HF_HOME")
    if not home:
        home = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "huggingface"
    return Path(home) / "hub"


def hf_dir(repo):
    return hf_cache() / ("models--" + repo.replace("/", "--"))


def nonempty(path):
    try:
        return path.stat().st_size > 0
    except OSError:
        return False


def probe_models(root):
    present = {f: nonempty(root / f) for f in MODEL_FILES}
    for repo, files in HF_MODELS.items():
        present[repo] = any(all(nonempty(s / f) for f in files) for s in (hf_dir(repo) / "snapshots").glob("*"))
    return present


def probe_venv(root, d, req):
    base = root / d
    if not (base / "bin/python").exists():
        return None
    try:
        wanted = parse_requirements((root / "requirements" / f"{req}.txt").read_text(encoding="utf-8"))
    except OSError:
        return []
    have = {norm_pkg(p.name.rsplit(".", 1)[0].split("-")[0])
            for pat in ("*.dist-info", "*.egg-info") for p in base.glob("lib/python*/site-packages/" + pat)}
    return sorted(wanted - have)


def tree_size(paths):
    """Bytes de los archivos bajo paths, contando una vez cada inodo (hardlinks y enlaces de la cache de HF)."""
    seen, total = set(), 0
    for base in paths:
        for dirpath, _, files in os.walk(base):
            for name in files:
                try:
                    st = os.stat(os.path.join(dirpath, name))
                except OSError:
                    continue
                if (st.st_dev, st.st_ino) not in seen:
                    seen.add((st.st_dev, st.st_ino))
                    total += st.st_size
    return total


def read(path):
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def gather(root=ROOT):
    tools = {n: shutil.which(n) is not None for n in TOOLS}
    filters = run(["ffmpeg", "-hide_banner", "-filters"])
    encoders = run(["ffmpeg", "-hide_banner", "-encoders"])
    fonts = run(["fc-list", ":", "family"])
    repos = {r: (root / r / ".git").is_dir() for r in REPOS}
    venvs = {d: probe_venv(root, d, req) for d, req in VENVS.items()}
    models = probe_models(root)
    # medir lo instalado solo hace falta para estimar lo que queda
    complete = all(repos.values()) and all(v == [] for v in venvs.values()) and all(models.values())
    present = 0 if complete else tree_size(
        [root / "third_party", root / _E, *(root / d for d in VENVS), *(hf_dir(r) for r in HF_MODELS)])
    known = env_keys(read(root / ".env.example"), include_commented=True)
    defined = set(env_keys(read(root / ".env"))) | {k for k in known if os.environ.get(k)}
    return {
        "system": platform.system(),
        "gpu": probe_gpu(),
        "tools": tools,
        "filters": None if filters is None else parse_ffmpeg_list(filters),
        "encoders": None if encoders is None else parse_ffmpeg_list(encoders),
        "libgl": probe_libgl(),
        "font": None if fonts is None else SUB_FONT in fonts,
        "ram": probe_ram(),
        "disk_free": shutil.disk_usage(root).free,
        "present_bytes": present,
        "repos": repos,
        "venvs": venvs,
        "models": models,
        "env_exists": (root / ".env").is_file(),
        "env_defined": defined,
        "env_known": known,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="salida en JSON")
    a = ap.parse_args(argv)
    checks = evaluate(gather())
    code = exit_code(checks)
    if a.json:
        print(json.dumps({"ok": code == 0, "exit_code": code, "checks": checks}, ensure_ascii=False, indent=2))
    else:
        print(render(checks))
    return code


if __name__ == "__main__":
    sys.exit(main())
