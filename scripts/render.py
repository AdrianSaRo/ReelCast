#!/usr/bin/env python3
"""Render del short final 1080x1920 30fps desde un JSON de escenas.

Uso: python scripts/render.py --spec spec.json [--work work_dir] [--nvenc] [--crf 19]

Formato JSON:
{
  "scenes": [                       # en orden
    {"src": "ruta.png|ruta.mp4",    # imagen o video (obligatorio)
     "duration": 3.0,               # segundos visibles de la escena (obligatorio)
     "kb": "in",                    # Ken-Burns: "in" | "out" | "none" (def. alterna in/out)
     "zoom": 0.08,                  # cantidad de zoom total (def. 0.08)
     "type": "face",                # video de cara 512x512 (face.py): fondo = "bg" (imagen) o el
                                    # propio video, cover+desenfocado; cara a 1080 de ancho centrada
                                    # con bordes difuminados; su audio se ignora
     "bg": "retrato.png",           # opcional (solo type=face); con <src>.json (face.py) la cara se
                                    # compone dentro del retrato completo (compose_face.py)
     "transition": 0.4}
    # captura de pantalla propia (type="screen", la pone make_short para escenas con image_file):
    #   "fit": "contain" (def.: entera en 1080x1920, lados = mismo fotograma muy desenfocado y oscuro,
    #                     zoom suave <=3 %) | "cover" (recorta, ancho completo)
    #   "pan": true -> cover a ancho completo con desplazamiento vertical lento (recorre la captura)             # xfade (s) hacia la SIGUIENTE escena (def. 0.12; 0 = corte)
    #   La ultima escena puede ser el cartel final (make_short, clave "endcard" del guion): un PNG
    #   1080x1920 type="screen" cuya "duration" es "endcard.segundos" (2,5 por defecto). No tiene
    #   audio ni subs: el .ass no tiene frases para el y el audio acaba antes.
  ],
  "audio": "mix.wav",               # audio ya mezclado (audio_mix.py)
  "subs": "subs.ass",               # opcional, se quema con filtro ass
  "out": "short.mp4"
}
Las rutas relativas se resuelven respecto al directorio del JSON.
Cache: cada escena se renderiza a work/seg_<hash>.mp4 (hash de src+mtime+size,
duracion, kb, zoom, fps, transicion); solo cambiar subs/audio/codec no recalcula
segmentos, solo el paso final (xfade + ass + audio + encode).
Salida: libx264 CRF 19 preset medium (o h264_nvenc con --nvenc), -g 60, yuv420p,
+faststart, AAC 192k, 30 fps CFR.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

import compose_face

W, H, FPS = 1080, 1920, 30
IMG = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def sh(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.exit("ffmpeg fallo:\n" + r.stderr[-2500:])


def seg_hash(sc, idx, tr_out, prev_tr):
    st = os.stat(sc["src"])
    bg = sc.get("bg")
    bgst = [os.path.abspath(bg), os.stat(bg).st_mtime_ns] if bg else None
    key = json.dumps([os.path.abspath(sc["src"]), st.st_mtime_ns, st.st_size, sc["duration"],
                      sc["kb"], sc["zoom"], FPS, W, H, tr_out, sc.get("type"), bgst,
                      [sc.get("fit"), sc.get("pan"), SCREEN_ZOOM, SCREEN_VER] if sc.get("type") == "screen" else 0,
                      FEATHER if sc.get("type") == "face" else 0,
                      [compose_face.VERSION, compose_face.FEATHER, open(sc["src"] + ".json").read()]
                      if sc.get("type") == "face" and os.path.exists(sc["src"] + ".json") else None],
                     sort_keys=True)
    return hashlib.sha256(key.encode()).hexdigest()[:16]


SCREEN_ZOOM = 0.03   # zoom total maximo en capturas (modo contain)
SCREEN_VER = 1
FEATHER = 70  # px de degradado en los bordes de la cara (cubre el upscale 512->1080)


def face_mask(work):
    """Mascara gris 1080x1080: 255 en el centro, degradado lineal de FEATHER px hacia los bordes."""
    p = os.path.join(work, f"facemask_{W}_{FEATHER}.png")
    if not os.path.exists(p):
        e = f"min(min(X,{W-1}-X),min(Y,{W-1}-Y))"
        sh(["ffmpeg", "-hide_banner", "-y", "-f", "lavfi", "-i", f"color=c=black:s={W}x{W}",
            "-vf", f"format=gray,geq=lum='255*clip({e}/{FEATHER},0,1)'", "-frames:v", "1", p])
    return p


def make_face_segment(sc, length, path, mask):
    """512x512 -> 1080x1920: fondo cover desenfocado + cara 1080x1080 (lanczos) con bordes suaves."""
    ext = os.path.splitext(sc.get("bg") or "")[1].lower()
    bgin = ["-loop", "1", "-framerate", str(FPS), "-i", sc["bg"]] if sc.get("bg") and ext in IMG \
        else ["-stream_loop", "-1", "-i", sc.get("bg") or sc["src"]]
    fc = (f"[1:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
          f"scale={W//4}:{H//4},boxblur=8:3,scale={W}:{H}:flags=bicubic,setsar=1,fps={FPS}[bg];"
          f"[0:v]fps={FPS},tpad=stop_mode=clone:stop_duration={length:.3f},"
          f"scale={W}:{W}:flags=lanczos,format=yuva420p[f0];"
          f"[2:v]format=gray[m];[f0][m]alphamerge[f];"
          f"[bg][f]overlay=(W-w)/2:(H-h)/2:shortest=1,format=yuv420p[v]")
    sh(["ffmpeg", "-hide_banner", "-y", "-i", sc["src"], *bgin, "-loop", "1", "-framerate", str(FPS),
        "-i", mask, "-filter_complex", fc, "-map", "[v]", "-t", f"{length:.3f}", "-an", "-r", str(FPS),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-g", "60", path])


def make_screen_segment(sc, length, path):
    """Captura vertical (~9:19.6) -> 1080x1920. contain: entera sobre su propio fondo desenfocado y
    oscurecido; cover: recorta; pan: cover a ancho completo con scroll vertical lento."""
    n = max(int(round(length * FPS)), 1)
    fit = sc.get("fit", "contain")
    if sc.get("pan"):
        p = f"min(t/{length:.3f},1)"
        y = f"(ih-{H})*(3*{p}*{p}-2*{p}*{p}*{p})"       # smoothstep
        vf = (f"scale={W}:-2:flags=lanczos,crop={W}:{H}:0:'{y}',setsar=1,fps={FPS},format=yuv420p")
    elif fit == "cover":
        vf = (f"scale={W*2}:{H*2}:force_original_aspect_ratio=increase:flags=lanczos,crop={W*2}:{H*2},"
              f"setsar=1,fps={FPS},zoompan=z='1+{SCREEN_ZOOM}*on/{n}':x='iw/2-(iw/zoom/2)':"
              f"y='ih/2-(ih/zoom/2)':d=1:s={W}x{H}:fps={FPS},format=yuv420p")
    else:
        vf = (f"split[a][b];"
              f"[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
              f"scale={W//6}:{H//6},boxblur=6:3,scale={W}:{H}:flags=bicubic,"
              f"eq=brightness=-0.28:saturation=0.8[bg];"
              f"[b]scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos[fg];"
              f"[bg][fg]overlay=(W-w)/2:(H-h)/2,scale={W*2}:{H*2}:flags=bicubic,setsar=1,fps={FPS},"
              f"zoompan=z='1+{SCREEN_ZOOM}*on/{n}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
              f"d=1:s={W}x{H}:fps={FPS},format=yuv420p")
    sh(["ffmpeg", "-hide_banner", "-y", "-loop", "1", "-framerate", str(FPS), "-i", sc["src"],
        "-t", f"{length:.3f}", "-vf", vf, "-an", "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "14", "-g", "60", path])


def make_segment(sc, length, path):
    n = max(int(round(length * FPS)), 1)
    z = sc["zoom"]
    if sc["kb"] == "in":
        zexpr = f"1+{z}*on/{n}"
    elif sc["kb"] == "out":
        zexpr = f"1+{z}-{z}*on/{n}"
    else:
        zexpr = "1"
    # sobre-escalado 2x para que zoompan no tiemble; crop 9:16 centrado primero
    vf = (f"scale={W*2}:{H*2}:force_original_aspect_ratio=increase:flags=lanczos,"
          f"crop={W*2}:{H*2},setsar=1,fps={FPS},"
          f"zoompan=z='{zexpr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={W}x{H}:fps={FPS},"
          "format=yuv420p")
    ext = os.path.splitext(sc["src"])[1].lower()
    inp = ["-loop", "1", "-framerate", str(FPS), "-i", sc["src"]] if ext in IMG \
        else ["-stream_loop", "-1", "-i", sc["src"]]
    sh(["ffmpeg", "-hide_banner", "-y", *inp, "-t", f"{length:.3f}", "-vf", vf, "-an",
        "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-g", "60", path])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--work", default=None, help="carpeta de cache (def. <spec>.work)")
    ap.add_argument("--nvenc", action="store_true")
    ap.add_argument("--crf", type=int, default=19)
    ap.add_argument("--preset", default="medium")
    a = ap.parse_args()
    base = os.path.dirname(os.path.abspath(a.spec))
    spec = json.load(open(a.spec))
    res = lambda p: p if os.path.isabs(p) else os.path.join(base, p)
    work = a.work or os.path.splitext(os.path.abspath(a.spec))[0] + ".work"
    os.makedirs(work, exist_ok=True)

    scenes = spec["scenes"]
    for i, sc in enumerate(scenes):
        sc["src"] = res(sc["src"])
        if sc.get("bg"):
            sc["bg"] = res(sc["bg"])
        sc.setdefault("kb", "in" if i % 2 == 0 else "out")
        sc.setdefault("zoom", 0.08)
        sc.setdefault("transition", 0.12)
    n = len(scenes)
    trs = [min(sc["transition"], sc["duration"] / 2) if i < n - 1 else 0.0
           for i, sc in enumerate(scenes)]
    # segmento i dura d_i + trs[i] (solapa con la siguiente)
    segs, hit = [], 0
    for i, sc in enumerate(scenes):
        length = sc["duration"] + trs[i]
        p = os.path.join(work, f"seg_{seg_hash(sc, i, trs[i], 0)}.mp4")
        if os.path.exists(p):
            hit += 1
        else:
            if sc.get("type") == "face" and sc.get("bg") and os.path.exists(sc["src"] + ".json"):
                compose_face.make_segment(sc["src"], sc["bg"], p, length, work, sc["kb"], min(sc["zoom"], 0.06))
            elif sc.get("type") == "screen":
                make_screen_segment(sc, length, p)
            elif sc.get("type") == "face":
                make_face_segment(sc, length, p, face_mask(work))
            else:
                make_segment(sc, length, p)
        segs.append(p)
    print(f"segmentos: {n - hit} nuevos, {hit} en cache")

    inputs = []
    for p in segs:
        inputs += ["-i", p]
    audio, subs = res(spec["audio"]), spec.get("subs")
    inputs += ["-i", audio]
    parts, cur, acc = [], "[0:v]", 0.0
    for i in range(1, n):
        acc += scenes[i - 1]["duration"]
        t = trs[i - 1]
        if t > 0:
            parts.append(f"{cur}[{i}:v]xfade=transition=fade:duration={t:.3f}:offset={acc:.3f}[x{i}]")
        else:  # corte: concat
            parts.append(f"{cur}[{i}:v]concat=n=2:v=1:a=0[x{i}]")
        cur = f"[x{i}]"
    total = sum(sc["duration"] for sc in scenes)
    tail = f"trim=0:{total:.3f},setpts=PTS-STARTPTS,fps={FPS}"
    if subs:
        sp = res(subs).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
        tail += f",ass='{sp}'"
    tail += ",format=yuv420p"
    parts.append(f"{cur}{tail}[v]")
    venc = ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", str(a.crf), "-b:v", "0"] \
        if a.nvenc else ["-c:v", "libx264", "-preset", a.preset, "-crf", str(a.crf)]
    out = res(spec["out"])
    sh(["ffmpeg", "-hide_banner", "-y", *inputs, "-filter_complex", ";".join(parts),
        "-map", "[v]", "-map", f"{n}:a", *venc, "-g", "60", "-pix_fmt", "yuv420p", "-r", str(FPS),
        "-fps_mode", "cfr", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-t", f"{total:.3f}",
        "-movflags", "+faststart", out])
    print("OK ->", out)


if __name__ == "__main__":
    main()
