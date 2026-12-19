#!/usr/bin/env python3
"""Compone el clip de cara de FlashHead (512x512) DENTRO del retrato completo original.

Entrada: clip + <clip>.json (face.py: rect=[x,y,w,h] del recorte en el retrato, gain RGB) + retrato.
El clip se reescala al rect, se pega sobre el retrato estatico con mascara eliptica (borde difuminado
FEATHER px a escala de salida), con ganancia de color por canal y unsharp suave (el clip 512 se amplia mas
que el retrato), y el compuesto ENTERO (retrato 720x1280 -> 1080x1920) lleva un Ken-Burns lento: la cara
pegada nunca se desalinea. Solo CPU/ffmpeg.
Uso: compose_face.py --clip c.mp4 --image retrato.png --out seg.mp4 --duration 4.6 [--kb in|out|none]
"""
import argparse
import json
import os
import subprocess
import sys

W, H, FPS = 1080, 1920, 30
FEATHER = 24          # px de borde difuminado (a escala de salida)
RX, RY, CY = 0.47, 0.48, 0.52   # elipse en fracciones del rect (semiejes y centro vertical)
VERSION = 2


def sh(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.exit("ffmpeg fallo:\n" + r.stderr[-2500:])


def meta_path(clip):
    return clip + ".json"


def ellipse_mask(work, w, h):
    p = os.path.join(work, f"ellmask_{w}x{h}_{FEATHER}_{RX}_{RY}_{CY}.png")
    if not os.path.exists(p):
        cx, cy, rx, ry = w / 2, h * CY, w * RX, h * RY
        d = f"sqrt(pow((X-{cx})/{rx},2)+pow((Y-{cy})/{ry},2))"
        sh(["ffmpeg", "-hide_banner", "-y", "-f", "lavfi", "-i", f"color=c=black:s={w}x{h}",
            "-vf", f"format=gray,geq=lum='255*clip((1-{d})*{min(rx, ry)}/{FEATHER},0,1)'",
            "-frames:v", "1", p])
    return p


def make_segment(clip, image, out, length, work, kb="in", zoom=0.05):
    m = json.load(open(meta_path(clip)))
    iw, ih = m["image_size"]
    x, y, w, h = m["rect"]
    s = W / iw
    sh_ = H / ih
    if abs(s - sh_) > 0.01:
        sys.exit(f"retrato {iw}x{ih} no es 9:16")
    X, Y, RW, RH = (round(v * s) for v in (x, y, w, h))
    RW, RH = RW - RW % 2, RH - RH % 2
    gr, gg, gb = m.get("gain", [1, 1, 1])
    mask = ellipse_mask(work, RW, RH)
    n = max(int(round(length * FPS)), 1)
    zexpr = {"in": f"1+{zoom}*on/{n}", "out": f"1+{zoom}-{zoom}*on/{n}"}.get(kb, "1")
    fc = (f"[1:v]scale={W}:{H}:flags=lanczos,setsar=1,fps={FPS},format=yuv420p[bg];"
          f"[0:v]fps={FPS},tpad=stop_mode=clone:stop_duration={length:.3f},"
          f"scale={RW}:{RH}:flags=lanczos,unsharp=5:5:0.7:5:5:0,"
          f"colorchannelmixer=rr={gr:.4f}:gg={gg:.4f}:bb={gb:.4f},format=yuva420p[f0];"
          f"[2:v]format=gray[m];[f0][m]alphamerge[f];"
          f"[bg][f]overlay={X}:{Y}:shortest=1:format=auto,format=yuv420p,"
          f"scale={W*2}:{H*2}:flags=bicubic,"
          f"zoompan=z='{zexpr}':x='iw/2-(iw/zoom/2)':y='ih*0.42-(ih/zoom*0.42)':d=1:s={W}x{H}:fps={FPS},"
          f"format=yuv420p[v]")
    sh(["ffmpeg", "-hide_banner", "-y", "-i", clip, "-loop", "1", "-framerate", str(FPS), "-i", image,
        "-loop", "1", "-framerate", str(FPS), "-i", mask, "-filter_complex", fc, "-map", "[v]",
        "-t", f"{length:.3f}", "-an", "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "14", "-g", "60", out])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--duration", type=float, required=True)
    ap.add_argument("--kb", default="in")
    ap.add_argument("--work", default=None)
    a = ap.parse_args()
    make_segment(a.clip, a.image, a.out, a.duration, a.work or os.path.dirname(os.path.abspath(a.out)), a.kb)
