#!/usr/bin/env python3
"""Orquestador de un short: guion -> TTS -> imagenes -> mezcla -> subs -> render -> metadata.

Uso:
  python3 scripts/make_short.py --manual examples/guion.json [--variants A,B,C] [--nvenc]
  python3 scripts/make_short.py --topic "tema" --variants A,B,C       (requiere GEMINI_API_KEY)
  python3 scripts/make_short.py --manual g.json --dry-run             (solo imprime plan y comandos)
  python3 scripts/make_short.py --manual g.json --only render

Etapas (orden real): script, images, tts, face, mix, subs, render, meta. Todo en work/<slug>/ con cache por hash
(se salta una etapa si sus entradas no cambiaron; --force la rehace).
Variantes A/B/C = hooks[0..2]: solo cambia el texto de la escena 0; el TTS de las demas
escenas, las imagenes y los segmentos de render se reutilizan de la cache.
Secuencia de GPU estricta: images (ComfyUI arriba; se arranca si no lo esta) -> se PARA ComfyUI y se
espera VRAM libre -> tts batch -> face (FlashHead, ~5,7 GB, scripts/face.py en lote) -> subs (whisper,
--subs-device) -> ComfyUI se relanza al final (aunque falle una etapa). Cada etapa es un proceso aparte.
Cara: escenas con "face": true en el guion (def.: la 0 y la ultima si ninguna lo declara), tope
--face-max-s (12 s de audio; ~22 s de GPU por segundo). --no-face usa solo Ken-Burns.
Cartel final: al final se anade un plano "screen" con el PNG de marca (PIL, 1080x1920) durante
script_gen.ENDCARD["segundos"]; lo controla la clave "endcard" del guion (ausente = cartel por
defecto, false = sin cartel, {web, segundos} = personalizado). No tiene audio ni subs: su
duracion es "segundos", no la del audio.
Tiempos por etapa: work/<slug>/timings.json.
Identidad: --identity NOMBRE lee config/identities/<nombre>/identity.json, cuyas claves sobrescriben las de
config/video.json; su "tts": {"ref_audio", "ref_text_file"} (rutas relativas a la raiz) fija la voz
(--ref-audio/--ref-text tienen prioridad). Sin --identity no cambia nada.
Ejecuta tts con .venv/bin/python y el resto de scripts con .venv-pipeline/bin/python.
"""
import argparse
import hashlib
import json
import math
import random
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import script_gen  # noqa: E402

PY_TTS = str(ROOT / ".venv/bin/python")
PY_PIPE = str(ROOT / ".venv-pipeline/bin/python")
STAGES = ["script", "images", "tts", "face", "mix", "subs", "render", "meta"]
FACE_MIN_FREE = 5000  # MiB libres minimos para FlashHead (con ComfyUI parado quedan ~5700; el offload del DiT/VAE cubre el pico)
DEFAULT_IDENTITY = "ana"
SCENE_PAD = 0.12   # silencio entre escenas (s)
TAIL = 0.5         # cola final (audio_mix --tail)
AI_NOTICE = "Voz generada por IA"
DRY = False
COMFY_STATE = {"was_up": False, "stopped": False}
PORTRAIT_PROMPT = ("front-facing head-and-shoulders portrait, looking straight into the camera, relaxed "
                   "neutral expression with mouth closed, face centered and large in frame, softly blurred "
                   "home background")


def sha(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode())
        h.update(b"\0")
    return h.hexdigest()[:16]


def file_sig(p):
    p = Path(p)
    if not p.exists():
        return "missing"
    st = p.stat()
    return f"{p.name}:{st.st_size}:{st.st_mtime_ns}"


def slugify(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:48] or "short"


def say(msg):
    print(msg, flush=True)


def shown(cmd):
    return " ".join(f'"{c}"' if " " in str(c) else str(c) for c in cmd)


def run(cmd, capture=False):
    if DRY:
        say("    $ " + shown(cmd))
        return ""
    r = subprocess.run([str(c) for c in cmd], text=True, capture_output=capture)
    if r.returncode:
        sys.exit(f"fallo ({r.returncode}): {shown(cmd)}\n{(r.stderr or '')[-1500:]}")
    return r.stdout


def cached(out, key):
    """True si out existe y su .key coincide."""
    k = Path(str(out) + ".key")
    return Path(out).exists() and k.exists() and k.read_text() == key


def mark(out, key):
    if not DRY:
        Path(str(out) + ".key").write_text(key)


def step(label, out, key, cmd, force):
    """Ejecuta cmd si out no esta en cache. Devuelve True si ejecuto."""
    if not force and cached(out, key):
        say(f"  [cache] {label}")
        return False
    say(f"  [run]   {label}")
    run(cmd)
    if not DRY:
        if not Path(out).exists():
            sys.exit(f"{label}: no se genero {out}")
        mark(out, key)
    return True


def comfy_up(server="127.0.0.1:8188"):
    try:
        urllib.request.urlopen(f"http://{server}/system_stats", timeout=3).read()
        return True
    except OSError:
        return False


def vram_free_mib():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free",
                                       "--format=csv,noheader,nounits"], text=True)
        return int(out.splitlines()[0])
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def wait_vram(min_mib, timeout=120, strict=False):
    """Espera hasta que haya min_mib MiB libres en la GPU."""
    if DRY:
        say(f"  [gpu]   (dry-run) esperar >= {min_mib} MiB de VRAM libre")
        return
    t0 = time.time()
    while True:
        f = vram_free_mib()
        if f is None or f >= min_mib:
            say(f"  [gpu]   VRAM libre: {f} MiB")
            return
        if time.time() - t0 > timeout:
            msg = f"VRAM libre {f} MiB < {min_mib} MiB tras {timeout}s (otro proceso usa la GPU)"
            if strict:
                sys.exit(msg)
            say("  aviso: " + msg)
            return
        time.sleep(2)


def comfy_pids():
    """Solo el ComfyUI de ESTA copia del repo (ruta completa), no el de otras instalaciones."""
    pattern = re.sub(r"([.^$*+?()\[\]{}|\\])", r"\\\1", str(ROOT / "third_party/ComfyUI/main.py"))
    return subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split()


def stop_comfy(a, min_free=0):
    """Para ComfyUI (SIGTERM, luego SIGKILL) y espera VRAM libre. Idempotente."""
    pids = comfy_pids()
    if pids:
        COMFY_STATE["stopped"] = True
        if not DRY:   # liberar modelos por la API antes de matar (por si el SIGTERM tarda)
            try:
                urllib.request.urlopen(urllib.request.Request(
                    f"http://{a.comfy}/free", json.dumps({"unload_models": True, "free_memory": True}).encode(),
                    {"Content-Type": "application/json"}), timeout=10).read()
            except OSError:
                pass
        if getattr(a, "keep_comfy", False):  # solo liberar VRAM (/free), sin matar el proceso
            COMFY_STATE["stopped"] = False
            say("  [gpu]   ComfyUI se mantiene (--keep-comfy): solo /free")
            if min_free:
                wait_vram(min_free, strict=min_free >= FACE_MIN_FREE)
            return
        say(f"  [gpu]   parando ComfyUI (pid {' '.join(pids)})")
        if not DRY:
            subprocess.run(["kill", "-TERM", *pids])
            for _ in range(30):
                if not comfy_pids():
                    break
                time.sleep(1)
            else:
                subprocess.run(["kill", "-KILL", *pids])
                time.sleep(2)
    if min_free:
        wait_vram(min_free, strict=min_free >= FACE_MIN_FREE)


def start_comfy(a, wait=True):
    port = a.comfy.rsplit(":", 1)[-1]
    cmd = [ROOT / ".venv-comfyui/bin/python", ROOT / "third_party/ComfyUI/main.py", "--lowvram",
           "--reserve-vram", "1.5", "--force-fp16", "--port", port]
    say("  [gpu]   arrancando ComfyUI: " + shown(cmd))
    if DRY:
        return
    log = open(ROOT / "work/comfyui.log", "ab")
    subprocess.Popen([str(c) for c in cmd], cwd=ROOT, stdout=log, stderr=log, start_new_session=True)
    for _ in range(90 if wait else 0):
        if comfy_up(a.comfy):
            return
        time.sleep(2)
    if wait:
        sys.exit("ComfyUI no arranco en 180 s (ver work/comfyui.log)")


def wav_dur(p):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                   "-of", "csv=p=0", str(p)], text=True)
    return float(out.strip())


# ---------------------------------------------------------------- etapas
def variant_scenes(script, v):
    sc = [dict(s) for s in script["scenes"]]
    sc[0]["text"] = script["hooks"][v]
    return sc


def stage_script(a, work):
    sj = work / "script.json"
    if a.manual:
        key = sha(Path(a.manual).read_bytes())
        if not a.force and cached(sj, key):
            say("  [cache] script")
            return json.loads(sj.read_text())
        say(f"  [run]   validar {a.manual} -> {sj}")
        d = script_gen.check(script_gen.load_manual(a.manual), a.manual)
    else:
        key = sha("gemini", a.topic)
        if not a.force and cached(sj, key):
            say("  [cache] script")
            return json.loads(sj.read_text())
        say(f"  [run]   Gemini topic={a.topic!r} -> {sj}")
        if DRY:
            say("    (dry-run: no se llama a la API)")
            return None
        d = script_gen.check(script_gen.gemini(a.topic), "Gemini")
    if not DRY:
        sj.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        mark(sj, key)
    return d


def tts_cfg_sig():
    """Firma de config/tts.json + ref + lexicon + text_norm: cambiar voz/modelo/normalizacion invalida la cache TTS."""
    c = ROOT / "config/tts.json"
    parts = [c.read_text(encoding="utf-8") if c.exists() else ""]
    for f in (ROOT / "scripts/text_norm.py", ROOT / "config/pronunciacion.json"):
        parts.append(file_sig(f) if f.exists() else "")
    return sha(*parts)


def tts_path(work, text, a):
    parts = [text, a.ref_audio or "", a.ref_text or "", a.tts_dtype or "", tts_cfg_sig()]
    if a.ref_audio:
        parts.append(file_sig(ROOT / a.ref_audio))
    k = sha(*parts)
    return work / "tts" / f"{k}.wav", k


def stage_tts(a, work, script, scenes_by_v):
    texts = []
    for sc in scenes_by_v.values():
        for s in sc:
            if s["text"] not in texts:
                texts.append(s["text"])
    pending = [t for t in texts if a.force or not cached(*tts_path(work, t, a))]
    if pending:
        stop_comfy(a, min_free=3500)
    if not pending:
        for t in texts:
            say(f"  [cache] tts {t[:40]!r}")
        return
    items = [{"id": tts_path(work, t, a)[1], "text": t, "out": str(tts_path(work, t, a)[0])} for t in pending]
    bj = work / "tts_batch.json"
    if not DRY:
        work.mkdir(parents=True, exist_ok=True)
        bj.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    cmd = [PY_TTS, ROOT / "scripts/tts.py", "--batch", bj]  # modelo/dtype/ref/seed salen de config/tts.json
    if a.tts_dtype:
        cmd += ["--dtype", a.tts_dtype]
    if a.ref_audio:
        cmd += ["--ref-audio", a.ref_audio]
    if a.ref_text:
        cmd += ["--ref-text", a.ref_text]
    say(f"  tts batch: {len(items)} textos en una sola llamada")
    run(cmd)
    if not DRY:
        for it in items:
            if not Path(it["out"]).exists():
                sys.exit(f"tts batch: no se genero {it['out']}")
            mark(Path(it["out"]), it["id"])


def load_identity(a, cfg):
    """Aplica config/identities/<a.identity>/identity.json sobre cfg y la voz sobre a; falla antes de ejecutar nada."""
    base = ROOT / "config/identities"
    f = base / a.identity / "identity.json"
    if a.identity != Path(a.identity).name or not f.is_file():
        have = sorted(p.parent.name for p in base.glob("*/identity.json"))
        sys.exit(f"identidad '{a.identity}' inexistente: falta {f} (disponibles: {', '.join(have) or 'ninguna'})")
    try:
        ident = json.loads(f.read_text(encoding="utf-8"))
        tts = ident.pop("tts", None)
        files = [*ident.get("refs", []), *ident.get("refs_quality", [])]
        if tts is not None:
            files += [tts["ref_audio"], tts["ref_text_file"]]
        missing = [str(ROOT / r) for r in files if not (ROOT / r).is_file()]
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        sys.exit(f"identidad '{a.identity}': {f} no valido ({type(e).__name__}: {e})")
    if missing:
        sys.exit(f"identidad '{a.identity}': faltan ficheros: {', '.join(missing)}")
    cfg.update(ident)
    if tts is not None:
        a.ref_audio = a.ref_audio or str(ROOT / tts["ref_audio"])
        a.ref_text = a.ref_text or (ROOT / tts["ref_text_file"]).read_text(encoding="utf-8").strip()


def ref_list(a, cfg):
    """Refs de identidad (rutas absolutas): 1 por defecto, --refs-quality usa cfg['refs_quality']."""
    names = cfg.get("refs_quality" if getattr(a, "refs_quality", False) else "refs", [])
    return [str(ROOT / r) for r in names]


def refs_sig(a, cfg):
    return [(Path(r).name, file_sig(r)) for r in ref_list(a, cfg)], cfg.get("ref_mpx", 0.5)


def img_path(work, prompt, cfg, a):
    full = f'{cfg["identity_prefix"]} {prompt}, {cfg["style_suffix"]}'
    k = sha(full, cfg["seed"], cfg["width"], cfg["height"], refs_sig(a, cfg))
    return work / "images" / f"{k}.png", k, full


def own_image(work, s):
    """Escena con captura propia: (ruta_en_work, hash_contenido) o None. Ruta relativa a ROOT o absoluta."""
    f = s.get("image_file")
    if not f:
        return None
    src = Path(f) if Path(f).is_absolute() else ROOT / f
    if not src.exists():
        sys.exit(f"image_file no existe: {src}")
    h = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    return work / "images" / f"own_{h}{src.suffix.lower()}", h, src


def portrait_path(work, cfg, a):
    full = f'{cfg["identity_prefix"]} {cfg.get("portrait_prompt", PORTRAIT_PROMPT)}, {cfg["style_suffix"]}'
    k = sha("portrait", full, cfg["seed"], cfg["width"], cfg["height"], refs_sig(a, cfg))
    # comun a todos los videos (la clave cubre prompt, semilla, tamano y referencias): se genera una vez
    return work.parent / "_portraits" / f"portrait_{k}.png", k, full


def stage_images(a, work, scenes_by_v, cfg):
    jobs, seen, own_jobs = [], set(), []
    for sc in scenes_by_v.values():
        for s in sc:
            own = own_image(work, s)
            if own:
                out, h, src = own
                if h not in seen:
                    seen.add(h)
                    own_jobs.append((out, h, src))
                continue
            out, k, full = img_path(work, s["image_prompt"], cfg, a)
            if k not in seen:
                seen.add(k)
                jobs.append((f"imagen {s['image_prompt'][:40]!r}", out, k, full))
    if not a.no_face and any(face_idx(a, work, sc, cfg) for sc in scenes_by_v.values()):
        out, k, full = portrait_path(work, cfg, a)   # misma semilla fija que el resto: identidad estable
        jobs.append(("retrato (cara hablante)", out, k, full))
    for out, h, src in own_jobs:   # capturas propias: solo copia, sin FLUX ni ComfyUI
        key = sha("own", h)
        if not a.force and cached(out, key):
            say(f"  [cache] captura propia {src.name}")
            continue
        say(f"  [run]   captura propia {src.name} -> {out.name} (sin FLUX)")
        if not DRY:
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, out)
            mark(out, key)
    if any(a.force or not cached(o, k) for _, o, k, _ in jobs) and not DRY:
        if not comfy_up(a.comfy):
            start_comfy(a)
    if not DRY:
        (work / "images").mkdir(parents=True, exist_ok=True)
    for label, out, k, full in jobs:
        cmd = ["python3", ROOT / "scripts/flux_gen.py", "--prompt", full, "--seed", cfg["seed"],
               "--width", cfg["width"], "--height", cfg["height"], "--server", a.comfy, "--out", out]
        refs = ref_list(a, cfg)
        if refs:
            cmd += ["--refs", *refs, "--ref-mpx", cfg.get("ref_mpx", 0.5)]
        step(label, out, k, cmd, a.force)


def face_idx(a, work, sc, cfg=None):
    """{indice_escena: item} de las escenas con cara, respetando el tope de segundos de audio."""
    flags = [s.get("face") for s in sc]
    want = [i for i, f in enumerate(flags) if f] if any(f is not None for f in flags) \
        else sorted({0, len(sc) - 1})
    res, total = {}, 0.0
    for i in want:
        wav = tts_path(work, sc[i]["text"], a)[0]
        d = wav_dur(wav) if wav.exists() else sc[i]["duration_hint"]
        if total + d > a.face_max_s:
            say(f"  aviso: escena {i} sin cara (tope {a.face_max_s:g} s de cara; llevan {total:.1f} s)")
            continue
        total += d
        por = portrait_path(work, cfg, a)[0] if cfg else None
        fid = sha("face", file_sig(wav), file_sig(por) if por else "", a.face_crop, a.face_seed)
        res[i] = {"id": fid, "image": str(por), "audio": str(wav), "out": str(work / "face" / f"{fid}.mp4"),
                  "dur": d}
    return res


def stage_face(a, work, scenes_by_v, cfg):
    if a.no_face:
        say("  --no-face: solo Ken-Burns")
        return
    items = {}
    for sc in scenes_by_v.values():
        for it in face_idx(a, work, sc, cfg).values():
            items[it["id"]] = it
    if not items:
        say("  sin escenas de cara")
        return
    pend = [it for it in items.values() if a.force or not Path(it["out"]).exists()]
    tot = sum(it["dur"] for it in pend)
    for it in items.values():
        if it not in pend:
            say(f"  [cache] cara {it['id']}")
    if not pend:
        return
    say(f"  face: {len(pend)} item(s), {tot:.1f} s de audio, ~{45 * len(pend) + 22 * tot:.0f} s de GPU en una RTX 2060")
    stop_comfy(a, min_free=FACE_MIN_FREE)
    bj = work / "face_batch.json"
    batch = [{k: it[k] for k in ("id", "image", "audio", "out")} for it in pend]
    if not DRY:
        bj.write_text(json.dumps(batch, indent=1), encoding="utf-8")
    cmd = ["python3", ROOT / "scripts/face.py", "--batch", bj, "--face-crop", a.face_crop,
           "--seed", a.face_seed]
    if a.force:
        cmd.append("--force")
    run(cmd)
    if not DRY:
        for it in pend:
            if not Path(it["out"]).exists():
                sys.exit(f"face: no se genero {it['out']}")


def pick_music(a, work):
    lic = work / "music_license.txt"
    if lic.exists():
        m = re.search(r"^archivo:\s*(.+)$", lic.read_text(encoding="utf-8"), re.M)
        if m and Path(m.group(1).strip()).exists():
            return Path(m.group(1).strip())
    files = [Path(a.music)] if a.music else sorted(p for p in (ROOT / "assets/music").glob("*")
                   if p.suffix.lower() in {".mp3", ".wav", ".m4a", ".ogg", ".flac"})
    if not files:
        if DRY:
            say("  aviso: assets/music/ vacio; en ejecucion real fallaria (anade pistas libres de derechos)")
            return ROOT / "assets/music/<pista>.mp3"
        sys.exit("No hay musica: pon pistas en assets/music/ (libres de derechos)")
    m = random.Random(sha(work.name)).choice(files)
    if not DRY:
        src = ROOT / "assets/music/LICENSE.txt"
        if m.parent == ROOT / "assets/music" and src.exists():
            lic.write_text(f"archivo: {m}\nnombre: {m.name}\n"
                           f"licencia: {' '.join(src.read_text(encoding='utf-8').split())}\n", encoding="utf-8")
        else:
            lic.write_text(f"archivo: {m}\nnombre: {m.name}\n"
                       "licencia: RELLENAR (fuente, autor, URL, tipo de licencia, atribucion requerida?)\n",
                       encoding="utf-8")
    return m


def scene_durs(work, scenes, a):
    d = []
    for s in scenes:
        p, _ = tts_path(work, s["text"], a)
        d.append((wav_dur(p) if p.exists() else s["duration_hint"]) + SCENE_PAD)
    d[-1] += TAIL - SCENE_PAD  # la cola la anade audio_mix
    return d


def stage_mix(a, work, scenes_by_v):
    music = pick_music(a, work)
    for v, sc in scenes_by_v.items():
        wavs = [tts_path(work, s["text"], a)[0] for s in sc]
        voice = work / f"voice_{v}.wav"
        inp = [x for w in wavs for x in ("-i", w)]
        fc = "".join(f"[{i}:a]aresample=24000,apad=pad_dur={SCENE_PAD}[a{i}];" for i in range(len(wavs)))
        fc += "".join(f"[a{i}]" for i in range(len(wavs))) + f"concat=n={len(wavs)}:v=0:a=1[o]"
        key = sha(*[file_sig(w) for w in wavs])
        step(f"voz concatenada {v}", voice, key,
             ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *inp, "-filter_complex", fc,
              "-map", "[o]", voice], a.force)
        mix = work / f"mix_{v}.wav"
        step(f"mezcla {v} (musica {music.name})", mix, sha(file_sig(voice), file_sig(music), a.music_gain),
             [PY_PIPE, ROOT / "scripts/audio_mix.py", "--voice", voice, "--music", music,
              "--out", mix, "--music-gain", a.music_gain, "--tail", TAIL], a.force)


def stage_subs(a, work, scenes_by_v):
    freed = False
    for v, sc in scenes_by_v.items():
        txt = work / f"script_{v}.txt"
        text = " ".join(s["text"] for s in sc)
        if not DRY:
            txt.write_text(text, encoding="utf-8")
        voice, ass = work / f"voice_{v}.wav", work / f"subs_{v}.ass"
        key = sha(file_sig(voice), text, a.subs_device)
        if (a.force or not cached(ass, key)) and not freed and a.subs_device == "cuda":
            stop_comfy(a, min_free=2500)
            freed = True
        step(f"subs {v}", ass, key,
             [PY_PIPE, ROOT / "scripts/subs.py", "--audio", voice, "--out", ass, "--text", txt,
              "--device", a.subs_device, "--compute-type", "int8" if a.subs_device == "cpu" else "float16",
              "--words-json", work / f"words_{v}.json"], a.force)


def enhance_face(src):
    """Mejora de dientes/boca (GFPGAN parcial, scripts/face_enhance.py); cache por hash. Si falla, usa el clip original."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import face_enhance
    dst = str(Path(src).with_suffix(".enh.mp4"))
    t0 = time.time()
    r = face_enhance.enhance_clip(src, dst)
    if not r:
        say(f"  aviso: face_enhance fallo en {Path(src).name}; se usa el clip sin mejorar")
        return src
    if Path(src + ".json").exists():
        shutil.copyfile(src + ".json", dst + ".json")
    say(f"  [enhance] {Path(src).name} ({time.time() - t0:.0f} s)")
    return dst


ENDCARD_FONTS = ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",   # la de los subtitulos
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
ENDCARD_PNG_VER = "v1"   # bump si cambia el diseno: invalida la cache del PNG


def endcard_cfg(script):
    """Config del cartel final del guion: None = sin cartel."""
    ec = script.get("endcard")
    if ec is False:
        return None
    cfg = dict(script_gen.ENDCARD)
    if isinstance(ec, dict):   # lo valida script_gen.validate
        cfg.update(ec)
    return cfg


def endcard_font():
    for p in ENDCARD_FONTS:
        if Path(p).is_file():
            return p
    cands = sorted(Path("/usr/share/fonts").rglob("DejaVuSans*.ttf"))
    if cands:
        return cands[0]
    sys.exit("Sin fuente DejaVu para el cartel final (instala fonts-dejavu-core)")


def _glyph_tile(ch, f, fill, pad):
    """Glifo solo (RGBA) con margen pad; devuelve (tile, linea base dentro del tile)."""
    from PIL import Image, ImageDraw
    bb = ImageDraw.Draw(Image.new("RGBA", (1, 1))).textbbox((pad, pad), ch, font=f, anchor="ls")
    tile = Image.new("RGBA", (max(bb[2], pad) + pad, max(bb[3], pad) + pad), (0, 0, 0, 0))
    ImageDraw.Draw(tile).text((pad, pad), ch, font=f, fill=fill, anchor="ls")
    return tile, (pad, pad)


def _rotate_tile(tile, bp, deg_css):
    """Gira el tile (PIL: positivo antihorario; CSS: horario) y devuelve donde acaba su linea base."""
    from PIL import Image
    a = math.radians(-deg_css)
    rot = tile.rotate(-deg_css, resample=Image.BICUBIC, expand=False)
    w, h = rot.size
    vx, vy = bp[0] - w / 2, bp[1] - h / 2
    return rot, (w / 2 + vx * math.cos(a) + vy * math.sin(a),
                 h / 2 - vx * math.sin(a) + vy * math.cos(a))


def write_endcard_png(out, web=None):
    """Cartel final 1080x1920 con PIL: fondo crema, wordmark «yumeee» y la web debajo.

    «yum» en berenjena y las tres «e» en tomate, cada una mas alta y girada (el Wordmark de la
    app, de referencia visual). Sin PIL no se puede: ver main(--endcard-png).
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        sys.exit("Falta Pillow para el cartel final (esta en .venv: requirements/tts.txt)")
    W, H = 1080, 1920
    CREAM, INK, TOMATO = (255, 246, 236), (43, 21, 54), (255, 91, 53)
    RISE = (0.0, 0.06, 0.14)    # subida de cada «e» en em
    TURN = (0.0, 4.0, 9.0)      # giro de cada «e» en grados
    web = (web or script_gen.ENDCARD["web"]).strip()
    font = lambda px: ImageFont.truetype(endcard_font(), px)  # noqa: E731
    im = Image.new("RGB", (W, H), CREAM)
    d = ImageDraw.Draw(im)
    probe = font(100)
    size = max(80, min(420, round(100 * (W * 0.80) / sum(d.textlength(c, font=probe) for c in "yumeee"))))
    f = font(size)
    adv = [d.textlength(c, font=f) for c in "yumeee"]
    url = font(round(size * 0.30))
    if d.textlength(web, font=url) > W * 0.78:   # web larga: se encoge en vez de salirse
        url = font(max(20, round(url.size * W * 0.78 / d.textlength(web, font=url))))
    gap = round(size * 0.34)                     # linea base de la web bajo la del wordmark
    top, bottom = -0.78 * size, gap + 0.26 * url.size
    base = round((H - (bottom - top)) / 2 - top)  # bloque (wordmark + web) centrado en el alto
    d.text(((W - sum(adv)) / 2, base), "yum", font=f, fill=INK, anchor="ls")
    x = (W - sum(adv)) / 2 + sum(adv[:3])
    for i, ch in enumerate("eee"):
        tile, bp = _glyph_tile(ch, f, TOMATO, int(size))
        if TURN[i]:
            tile, bp = _rotate_tile(tile, bp, TURN[i])
        d_pos = (x - bp[0], base - RISE[i] * size - bp[1])
        im.paste(tile, (round(d_pos[0]), round(d_pos[1])), tile)
        x += adv[i + 3]
    d.text((W / 2, base + gap), web, font=url, fill=INK, anchor="ms")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    im.save(out)


def endcard_png(work, cfg, force=False):
    """PNG del cartel (cacheado por web). Lo pinta un subprocess con .venv, que es donde esta Pillow."""
    k = sha("endcard", ENDCARD_PNG_VER, cfg["web"])
    p = work / f"endcard_{k}.png"
    step(f"cartel final ({cfg['web']})", p, k,
         [PY_TTS, ROOT / "scripts/make_short.py", "--endcard-png", p, "--endcard-web", cfg["web"]], force)
    return p


def stage_render(a, work, scenes_by_v, cfg, script):
    ec = endcard_cfg(script)
    specs = {}
    for v, sc in scenes_by_v.items():
        durs = scene_durs(work, sc, a)
        fidx = {} if a.no_face else face_idx(a, work, sc, cfg)
        # metadatos del recorte (rect en el retrato) para componer la cara dentro del retrato; CPU
        miss = [f for f in fidx.values() if Path(f["out"]).exists() and not Path(f["out"] + ".json").exists()]
        if miss and not DRY:
            mb = work / "face_meta_batch.json"
            mb.write_text(json.dumps(miss))
            subprocess.run(["python3", ROOT / "scripts/face.py", "--batch", mb, "--meta-only",
                            "--face-crop", a.face_crop], check=True, stdout=subprocess.DEVNULL)
        scenes = []
        for i, (s, d) in enumerate(zip(sc, durs)):
            own = own_image(work, s)
            e = {"src": str(own[0] if own else img_path(work, s["image_prompt"], cfg, a)[0]),
                 "duration": round(d, 3)}
            if own:
                e.update(type="screen", fit=s.get("fit", "contain"), pan=bool(s.get("pan")))
            if i in fidx and (DRY or Path(fidx[i]["out"]).exists()):
                src = fidx[i]["out"]
                if not a.no_enhance and not DRY:
                    src = enhance_face(src)
                e.update(src=src, type="face", bg=fidx[i]["image"])
            elif i in fidx:
                say(f"  aviso: falta el video de cara de la escena {i}; se usa Ken-Burns")
            scenes.append(e)
        if ec:
            # cartel final: un plano mas, sin audio ni subs; dura 'segundos', no lo que dure el audio
            scenes.append({"src": str(endcard_png(work, ec, a.force)),
                           "duration": round(float(ec["segundos"]), 3),
                           "type": "screen", "fit": "contain"})
        spec = {"scenes": scenes,
                "audio": str(work / f"mix_{v}.wav"), "subs": str(work / f"subs_{v}.ass"),
                "out": str(work / f"short_{v}.mp4")}
        sp = work / f"spec_{v}.json"
        if not DRY:
            sp.write_text(json.dumps(spec, indent=1), encoding="utf-8")
        out = work / f"short_{v}.mp4"
        import face_enhance as _fe
        key = sha(json.dumps(spec, sort_keys=True), file_sig(spec["audio"]),
                  "" if a.no_enhance else f"enh{_fe.VERSION}|{_fe.DEFAULTS}", file_sig(spec["subs"]),
                  *[file_sig(s["src"]) for s in spec["scenes"]], a.nvenc,
                  (ROOT / "scripts/render.py").read_text(), (ROOT / "scripts/compose_face.py").read_text(),
                  *[Path(s["src"] + ".json").read_text() for s in spec["scenes"]
                    if s.get("type") == "face" and Path(s["src"] + ".json").exists()])
        cmd = [PY_PIPE, ROOT / "scripts/render.py", "--spec", sp, "--work", work / "render_cache"]
        if a.nvenc:
            cmd.append("--nvenc")
        step(f"render {v} (segmentos en cache compartida)", out, key, cmd, a.force)
        specs[v] = spec
    return specs


def stage_meta(a, work, script):
    tags = " ".join(script["hashtags"])
    hooks = "\n".join(f"  {'ABC'[i]}: {h}" for i, h in enumerate(script["hooks"]))
    txt = (f"{script['title']}\n\n{script['description']}\n\n{AI_NOTICE}\n\n{tags}\n\n"
           f"Variantes de hook:\n{hooks}\n")
    say(f"  [run]   metadata -> {work/'metadata.txt'}")
    if not DRY:
        (work / "metadata.txt").write_text(txt, encoding="utf-8")


def main():
    global DRY
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic")
    ap.add_argument("--manual", metavar="JSON", help="guion escrito a mano (examples/guion.json)")
    ap.add_argument("--slug")
    ap.add_argument("--variants", default="A", help="p.ej. A,B,C")
    ap.add_argument("--only", choices=STAGES)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="ignora la cache de las etapas ejecutadas")
    ap.add_argument("--nvenc", action="store_true")
    ap.add_argument("--music", help="pista concreta (def.: una de assets/music/ elegida por slug)")
    ap.add_argument("--music-gain", default="-8")
    ap.add_argument("--comfy", default="127.0.0.1:8188")
    ap.add_argument("--identity", default=DEFAULT_IDENTITY,
                    help="identidad de config/identities/<nombre>/ (cara y voz; def.: %(default)s)")
    ap.add_argument("--ref-audio")
    ap.add_argument("--ref-text")
    ap.add_argument("--tts-dtype", default=None, help="sobreescribe dtype de config/tts.json")
    ap.add_argument("--refs-quality", action="store_true", help="usa las 4 refs de character.refs_quality (def.: 1 ref)")
    ap.add_argument("--no-face", action="store_true", help="sin cara hablante (solo Ken-Burns)")
    ap.add_argument("--face-max-s", type=float, default=None,
                    help="tope de segundos de audio con cara por variante (def. 12; ~22 s de GPU/s)")
    ap.add_argument("--no-enhance", action="store_true", help="no mejorar dientes/boca del clip de cara (GFPGAN parcial)")
    ap.add_argument("--face-crop", default="auto", choices=["auto", "off"])
    ap.add_argument("--face-seed", type=int, default=42)
    ap.add_argument("--keep-comfy", action="store_true", help="no matar ComfyUI: solo POST /free antes de TTS/cara")
    ap.add_argument("--no-comfy-relaunch", action="store_true", help="no relanzar ComfyUI al final")
    ap.add_argument("--subs-device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--endcard-png", metavar="PNG", help=argparse.SUPPRESS)  # pinta el cartel (interno)
    ap.add_argument("--endcard-web", default=script_gen.ENDCARD["web"], help=argparse.SUPPRESS)
    a = ap.parse_args()
    DRY = a.dry_run
    if a.endcard_png:
        write_endcard_png(a.endcard_png, a.endcard_web)
        return
    if not (a.topic or a.manual):
        ap.error("indica --topic o --manual")
    try:
        variants = [v.strip().upper() for v in a.variants.split(",") if v.strip()]
        assert variants and all(v in "ABC" and len(v) == 1 for v in variants)
    except AssertionError:
        ap.error("--variants debe ser un subconjunto de A,B,C")

    cfg = json.loads((ROOT / "config/video.json").read_text(encoding="utf-8"))
    load_identity(a, cfg)
    slug = a.slug
    if not slug:
        if a.manual:
            slug = slugify(script_gen.load_manual(a.manual).get("topic", Path(a.manual).stem))
        else:
            slug = slugify(a.topic)
        if a.identity != DEFAULT_IDENTITY:  # sin --slug, cada identidad tiene su carpeta
            slug = f"{slug}-{slugify(a.identity)}"
    work = ROOT / "work" / slug
    if not DRY:
        work.mkdir(parents=True, exist_ok=True)
    run_stage = lambda s: a.only in (None, s)
    say(f"short '{slug}'  variantes={variants}  work={work}{'  [DRY-RUN]' if DRY else ''}")

    script = None
    sj = work / "script.json"
    if run_stage("script"):
        say("== script")
        script = stage_script(a, work)
    elif sj.exists():
        script = json.loads(sj.read_text())
    elif a.manual:
        script = script_gen.check(script_gen.load_manual(a.manual), a.manual)
    if script is None:
        say("(sin guion disponible en dry-run: se detiene el plan tras la etapa script)")
        return
    if a.face_max_s is None:
        a.face_max_s = float(script.get("face_max_s", cfg.get("face_max_s", 12)))
    scenes_by_v = {v: variant_scenes(script, "ABC".index(v)) for v in variants}
    for v, sc in scenes_by_v.items():
        say(f"  variante {v}: hook = {sc[0]['text']!r}")

    timings = {}
    tpath = work / "timings.json"
    if tpath.exists():
        try:
            timings = json.loads(tpath.read_text())
        except ValueError:
            pass
    COMFY_STATE["was_up"] = comfy_up(a.comfy)
    t_all = time.time()

    def timed(name, title, fn, *args):
        say(f"== {title}")
        t0 = time.time()
        fn(*args)
        timings[name] = round(time.time() - t0, 1)

    try:
        if run_stage("images"):
            timed("images", "imagenes (FLUX via ComfyUI; identidad de "
                  f"config/identities/{a.identity}; retrato si hay cara)",
                  stage_images, a, work, scenes_by_v, cfg)
        if run_stage("tts"):
            timed("tts", "tts (batch; antes se para ComfyUI)", stage_tts, a, work, script, scenes_by_v)
        if run_stage("face"):
            timed("face", "face (FlashHead en lote; GPU libre de ComfyUI)", stage_face, a, work, scenes_by_v, cfg)
        if run_stage("mix"):
            timed("mix", "mix (voz concatenada + musica, LUFS -14)", stage_mix, a, work, scenes_by_v)
        if run_stage("subs"):
            timed("subs", "subs", stage_subs, a, work, scenes_by_v)
        if run_stage("render"):
            timed("render", "render", stage_render, a, work, scenes_by_v, cfg, script)
        if run_stage("meta"):
            timed("meta", "metadata", stage_meta, a, work, script)
    finally:
        if COMFY_STATE["stopped"] and not a.no_comfy_relaunch and not comfy_up(a.comfy):
            t0 = time.time()
            say("== relanzar ComfyUI")
            start_comfy(a, wait=False)
            timings["comfy_relaunch"] = round(time.time() - t0, 1)
        timings["total_last_run"] = round(time.time() - t_all, 1)
        if not DRY:
            tpath.write_text(json.dumps(timings, indent=1), encoding="utf-8")
            say("tiempos: " + json.dumps(timings))
    say("listo" if not DRY else "fin del plan (dry-run)")


if __name__ == "__main__":
    main()
