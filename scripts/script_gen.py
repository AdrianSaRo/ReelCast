#!/usr/bin/env python3
"""Genera/valida el JSON de guion de un short de 30 s en es-ES.

Uso:
  python scripts/script_gen.py --topic "3 trucos para ahorrar" --out guion.json
      (usa GEMINI_API_KEY y GEMINI_MODEL por REST; sin clave -> error claro)
  python scripts/script_gen.py --manual examples/guion.json [--out guion.json]
      (lee un JSON escrito a mano / con otro LLM y lo valida)

Esquema: {topic, hooks:[A,B,C], value, proof, cta,
          scenes:[{text, image_prompt | image_file[, fit, pan], duration_hint}], title, description, hashtags,
          endcard?: false | {web, segundos}}
Convencion: scenes[0].text == hooks[0]; las variantes B/C reemplazan el texto de
la escena 0 (lo hace make_short.py). Prompt de sistema: scripts/prompts/script_es.md
Cartel final (endcard): sin la clave hay un cartel por defecto al final del video;
"endcard": false lo desactiva; un objeto lo personaliza (ver ENDCARD en make_short.py).
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import envload  # noqa: E402
envload.load()  # lee <proyecto>/.env (GEMINI_API_KEY, ...) sin pisar el entorno
PROMPT = ROOT / "scripts/prompts/script_es.md"
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
URL = "https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent" % MODEL
EMOJI_RANGES = [(0x1F300, 0x1FAFF), (0x2600, 0x27BF), (0x1F000, 0x1F2FF), (0xFE0F, 0xFE0F)]
ENDCARD = {"web": "yumeee.es", "segundos": 2.5}   # cartel final por defecto (make_short.py)
ENDCARD_SEGUNDOS = (0.5, 15)                     # limite de 'endcard.segundos'


def has_emoji(s):
    return any(lo <= ord(c) <= hi for c in s for lo, hi in EMOJI_RANGES)


def validate(d):
    """Devuelve lista de errores (vacia = valido)."""
    e = []
    if not isinstance(d, dict):
        return ["la raiz debe ser un objeto JSON"]

    def need(k, typ, label):
        v = d.get(k)
        if not isinstance(v, typ) or (typ is str and not v.strip()) or (typ is list and not v):
            e.append(f"'{k}' debe ser {label} no vacio")
            return None
        return v

    for k in ("topic", "value", "proof", "cta", "title", "description"):
        need(k, str, "una cadena")
    hooks = need("hooks", list, "una lista")
    if hooks is not None:
        if len(hooks) != 3 or not all(isinstance(h, str) and h.strip() for h in hooks):
            e.append("'hooks' debe tener exactamente 3 cadenas no vacias (variantes A/B/C)")
    tags = need("hashtags", list, "una lista")
    if tags is not None and not all(isinstance(t, str) and t.startswith("#") for t in tags):
        e.append("cada elemento de 'hashtags' debe ser una cadena que empiece por '#'")
    scenes = need("scenes", list, "una lista")
    if scenes is not None:
        if not 3 <= len(scenes) <= 12:
            e.append(f"'scenes' debe tener entre 3 y 12 escenas (hay {len(scenes)})")
        for i, sc in enumerate(scenes):
            if not isinstance(sc, dict):
                e.append(f"scenes[{i}] debe ser un objeto")
                continue
            if not isinstance(sc.get("text"), str) or not sc["text"].strip():
                e.append(f"scenes[{i}].text falta o esta vacio")
            ip, imf = sc.get("image_prompt"), sc.get("image_file")
            has_ip = isinstance(ip, str) and ip.strip()
            if imf is not None and (not isinstance(imf, str) or not imf.strip()):
                e.append(f"scenes[{i}].image_file debe ser una ruta (cadena no vacia)")
            elif imf:
                pth = Path(imf) if Path(imf).is_absolute() else ROOT / imf
                if not pth.is_file():
                    e.append(f"scenes[{i}].image_file no existe: {pth}")
                if sc.get("face"):
                    e.append(f"scenes[{i}]: 'face' e 'image_file' no pueden coincidir en la misma escena")
                if sc.get("fit", "contain") not in ("contain", "cover"):
                    e.append(f"scenes[{i}].fit debe ser 'contain' o 'cover'")
            if not has_ip and not imf:
                e.append(f"scenes[{i}] necesita 'image_prompt' o 'image_file'")
            dh = sc.get("duration_hint")
            if not isinstance(dh, (int, float)) or isinstance(dh, bool) or not 0.5 <= dh <= 15:
                e.append(f"scenes[{i}].duration_hint debe ser un numero entre 0.5 y 15")
            if has_emoji(str(sc.get("text", ""))):
                e.append(f"scenes[{i}].text contiene emojis (no permitidos en texto hablado)")
        if scenes and isinstance(scenes[0], dict) and hooks and isinstance(hooks, list) and hooks \
                and isinstance(hooks[0], str) and str(scenes[0].get("text") or "").strip() != hooks[0].strip():
            e.append("scenes[0].text debe ser igual a hooks[0]")
    if any("voz generada por ia" in str(sc.get("text", "")).lower()
           for sc in (scenes or []) if isinstance(sc, dict)):
        e.append("el aviso 'Voz generada por IA' va solo en metadata, no en el texto hablado")
    e += validate_endcard(d.get("endcard", None), "endcard")
    return e


def validate_endcard(v, key):
    """Errores de la clave de cartel final. None (ausente) y True = cartel por defecto."""
    if v is None or v is True:
        return []
    if v is False:
        return []
    if not isinstance(v, dict):
        return [f"'{key}' debe ser false u objeto con las claves {', '.join(sorted(ENDCARD))}"]
    e = []
    for k in sorted(set(v) - set(ENDCARD)):
        e.append(f"'{key}.{k}' es una clave desconocida (valen: {', '.join(sorted(ENDCARD))})")
    web = v.get("web", ENDCARD["web"])
    if not isinstance(web, str) or not web.strip():
        e.append(f"'{key}.web' debe ser una cadena no vacia")
    seg = v.get("segundos", ENDCARD["segundos"])
    lo, hi = ENDCARD_SEGUNDOS
    if not isinstance(seg, (int, float)) or isinstance(seg, bool) or not lo <= seg <= hi:
        e.append(f"'{key}.segundos' debe ser un numero entre {lo:g} y {hi:g}")
    return e


def check(d, src):
    errs = validate(d)
    if errs:
        sys.exit(f"Guion invalido ({src}):\n  - " + "\n  - ".join(errs))
    words = sum(len(sc["text"].split()) for sc in d["scenes"])
    print(f"guion valido: {len(d['scenes'])} escenas, {words} palabras (~{words/2.6:.0f} s)", file=sys.stderr)
    return d


def gemini(topic):
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        sys.exit("Falta GEMINI_API_KEY. Define la variable o usa --manual guion.json")
    body = {
        "systemInstruction": {"parts": [{"text": PROMPT.read_text(encoding="utf-8")}]},
        "contents": [{"role": "user", "parts": [{"text": f"TEMA: {topic}"}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.9},
    }
    req = urllib.request.Request(URL, json.dumps(body).encode(), {
        "Content-Type": "application/json", "x-goog-api-key": key})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=120))
        txt = r["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(txt)
    except urllib.error.HTTPError as ex:
        sys.exit(f"Gemini HTTP {ex.code}: {ex.read().decode()[:500]}")
    except (KeyError, IndexError, json.JSONDecodeError) as ex:
        sys.exit(f"Respuesta de Gemini no utilizable ({ex!r})")


def load_manual(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        sys.exit(f"No existe el archivo: {path}")
    except json.JSONDecodeError as ex:
        sys.exit(f"{path}: JSON mal formado ({ex})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic")
    ap.add_argument("--manual", metavar="JSON", help="leer y validar un guion ya escrito")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.manual:
        d = load_manual(a.manual)
    elif a.topic:
        d = gemini(a.topic)
    else:
        ap.error("indica --topic (requiere GEMINI_API_KEY) o --manual archivo.json")
    check(d, a.manual or "Gemini")
    txt = json.dumps(d, ensure_ascii=False, indent=2)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(txt, encoding="utf-8")
        print(f"ok -> {a.out}")
    else:
        print(txt)


if __name__ == "__main__":
    main()
