#!/usr/bin/env python3
"""Mezcla voz + musica: sidechaincompress (musica baja bajo la voz) y
loudnorm de 2 pasadas a -14 LUFS, TP -2.0, LRA 11. Despues mide el LUFS tras
round-trip AAC 192k (lo que sale en el mp4) y recompensa hasta quedar en -14 +-0.5.

Uso: python scripts/audio_mix.py --voice voz.wav --music musica.wav --out mix.wav
     [--music-gain -8] [--tail 0.5]
La salida dura lo que la voz (+tail). La musica se repite en bucle si es corta.
"""
import argparse
import json
import re
import subprocess
import sys

I, TP, LRA = -14, -2.0, 11
TOL = 0.5


def aac_lufs(wav):
    """LUFS integrado tras codificar a AAC 192k (como en el render final)."""
    import os, tempfile
    with tempfile.TemporaryDirectory() as d:
        m4a = os.path.join(d, 't.m4a')
        run(['ffmpeg', '-hide_banner', '-y', '-i', wav, '-c:a', 'aac', '-b:a', '192k', m4a])
        err = run(['ffmpeg', '-hide_banner', '-i', m4a, '-af', 'ebur128=peak=true', '-f', 'null', '-'])
    return float(re.findall(r'I:\s+(-?[\d.]+) LUFS', err)[-1])


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stderr[-2000:])
    return r.stderr


def mix_graph(gain, tail):
    return (f"[1:a]aloop=loop=-1:size=2e9,volume={gain}dB[m];"
            "[0:a]asplit=2[v][sc];"
            "[m][sc]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=400[d];"
            f"[v][d]amix=inputs=2:duration=first:normalize=0,apad=pad_dur={tail},"
            "aresample=48000[mx]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voice", required=True)
    ap.add_argument("--music", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--music-gain", type=float, default=-8.0, help="dB antes del ducking")
    ap.add_argument("--tail", type=float, default=0.5, help="segundos de cola tras la voz")
    a = ap.parse_args()
    g = mix_graph(a.music_gain, a.tail)
    # duracion: voz + tail (apad + atrim)
    dur = float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", a.voice]).strip())
    total = dur + a.tail
    base = ["ffmpeg", "-hide_banner", "-y", "-i", a.voice, "-i", a.music]
    # pasada 1: medir
    ln1 = f"loudnorm=I={I}:TP={TP}:LRA={LRA}:print_format=json"
    err = run(base + ["-filter_complex", f"{g};[mx]atrim=0:{total},{ln1}[o]", "-map", "[o]", "-f", "null", "-"])
    m = json.loads(re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", err, re.S).group(0))
    # pasada 2: aplicar con measured_*
    import os, tempfile
    ln2 = (f"loudnorm=I={I}:TP={TP}:LRA={LRA}:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
           f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
           f"offset={m['target_offset']}:linear=true")
    lim = 10 ** (TP / 20)
    with tempfile.TemporaryDirectory() as d:
        pre = os.path.join(d, "pre.wav")
        run(base + ["-filter_complex", f"{g};[mx]atrim=0:{total},{ln2},aresample=48000[o]",
                    "-map", "[o]", "-ar", "48000", "-c:a", "pcm_s16le", pre])
        gain = 0.0
        for it in range(5):
            # ganancia de compensacion + limitador true-peak-ish a TP
            run(["ffmpeg", "-hide_banner", "-y", "-i", pre, "-af",
                 f"volume={gain}dB,alimiter=limit={lim:.4f}:level=disabled:attack=2:release=50,aresample=48000",
                 "-c:a", "pcm_s16le", a.out])
            final = aac_lufs(a.out)
            print(f"iter {it}: ganancia {gain:+.2f} dB -> LUFS tras AAC {final:.2f}")
            if abs(final - I) <= TOL / 2:
                break
            gain += (I - final) * 1.0
    print(f"medido I={m['input_i']} TP={m['input_tp']} LRA={m['input_lra']} LUFS_final_AAC={final:.2f} -> {a.out}")
    return
    print(f"medido I={m['input_i']} TP={m['input_tp']} LRA={m['input_lra']} -> {a.out}")


if __name__ == "__main__":
    main()
