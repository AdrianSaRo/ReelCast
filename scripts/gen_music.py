#!/usr/bin/env python3
"""Genera 3 pistas ambient/lo-fi de 45 s con ffmpeg en assets/music/ (sin descargas). Loop-able:
fade in/out de 1.5 s se solapan con el inicio/fin, y todo es periodico (LFO con periodos que dividen 45 s)."""
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "assets/music"
DUR = 45
# (nombre, acordes [notas Hz], pulso tremolo Hz)
TRACKS = [
    ("ambient_calm", [[110.00, 164.81, 207.65, 246.94], [87.31, 130.81, 164.81, 220.00]], 0.2),
    ("lofi_warm", [[98.00, 146.83, 185.00, 246.94], [110.00, 164.81, 196.00, 261.63]], 0.4),
    ("ambient_dream", [[73.42, 110.00, 146.83, 220.00], [82.41, 123.47, 164.81, 246.94]], 0.1),
]


def build(name, chords, trem):
    half = DUR / 2
    inputs, labels = [], []
    for ci, chord in enumerate(chords):
        for f in chord:
            for det in (0.0, 0.4):  # ligero desafine = chorus
                inputs += ["-f", "lavfi", "-i", f"sine=f={f+det}:d={DUR}:sample_rate=44100"]
                labels.append((ci, len(labels)))
    parts = []
    for ci, idx in labels:
        # cada acorde suena su mitad con fundido cruzado
        a, b = (0, half + 2) if ci == 0 else (half - 2, DUR)
        st = 0 if ci == 0 else a
        parts.append(f"[{idx}:a]atrim={st}:{b},asetpts=PTS-STARTPTS,afade=t=in:d=2,"
                     f"afade=t=out:st={b-st-2}:d=2,adelay={int(st*1000)}|{int(st*1000)}[v{idx}]")
    n = len(labels)
    mix = "".join(f"[v{i}]" for i in range(n)) + f"amix=inputs={n}:normalize=0,volume=0.9[m]"
    noise = (f"anoisesrc=d={DUR}:c=pink:a=0.02:r=44100,lowpass=f=900,tremolo=f={trem*2}:d=0.5[nz]")
    fc = ";".join(parts) + ";" + mix + ";" + noise + \
        f";[m][nz]amix=inputs=2:normalize=0:weights=1 0.6,tremolo=f={trem}:d=0.25," \
        f"lowpass=f=1400,aecho=0.8:0.6:700|1200:0.3|0.2,loudnorm=I=-24:TP=-3:LRA=7," \
        f"afade=t=in:d=1.5,afade=t=out:st={DUR-1.5}:d=1.5,atrim=0:{DUR}[o]"
    out = OUT / f"{name}.mp3"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *inputs, "-filter_complex", fc,
                    "-map", "[o]", "-ac", "2", "-ar", "44100", "-b:a", "192k", str(out)], check=True)
    print("ok", out)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for t in TRACKS:
        build(*t)
    (OUT / "LICENSE.txt").write_text(
        "Pistas generadas localmente con ffmpeg (scripts/gen_music.py): sintesis de seno y ruido filtrado.\n"
        "Licencia: generada localmente, dominio publico / CC0, sin atribucion.\n", encoding="utf-8")
