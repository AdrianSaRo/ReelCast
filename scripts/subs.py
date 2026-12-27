#!/usr/bin/env python3
"""Transcribe audio con faster-whisper y genera un .ass karaoke vertical 1080x1920.

Uso:
  python scripts/subs.py --audio voz.wav --out subs.ass \
      [--model large-v3] [--compute-type int8] [--device cuda] \
      [--text guion.txt] [--max-words 3] [--words-json words.json]

--text: guion conocido; se conservan sus palabras (ortografia correcta) y se
reparten sobre los tiempos detectados (alineado por indice si coinciden en
numero, si no proporcional a la longitud de cada palabra).
Karaoke: \\k con Secondary=blanco (pendiente) y Primary=amarillo (activa).
"""
import argparse
import json
import os
import re
import sys

import pysubs2


def _preload_cuda_libs():
    """Carga libcublas/libcudnn de los paquetes pip nvidia-* (no estan en el sistema)."""
    import ctypes, glob, site
    for sp in site.getsitepackages():
        for pat in ("cublas/lib/libcublas.so.12", "cublas/lib/libcublasLt.so.12", "cudnn/lib/libcudnn.so.9"):
            for f in glob.glob(f"{sp}/nvidia/{pat}"):
                try:
                    ctypes.CDLL(f, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def words_fresh(words_json, audio):
    """True si los tiempos guardados son de este audio (posteriores a el): si la voz cambia, hay que volver a medir."""
    return os.path.exists(words_json) and os.path.getmtime(words_json) >= os.path.getmtime(audio)


def transcribe(audio, model, device, compute_type, language="es"):
    if device == "cuda":
        _preload_cuda_libs()
    from faster_whisper import WhisperModel
    m = WhisperModel(model, device=device, compute_type=compute_type)
    segs, _ = m.transcribe(audio, language=language, word_timestamps=True,
                           vad_filter=True, beam_size=5)
    words = []
    for s in segs:
        for w in s.words or []:
            t = w.word.strip()
            if t:
                words.append({"w": t, "s": float(w.start), "e": float(w.end)})
    return words


def align_script(words, text):
    script = text.split()
    if not words or not script:
        return words
    if len(script) == len(words):
        return [{"w": t, "s": w["s"], "e": w["e"]} for t, w in zip(script, words)]
    t0, t1 = words[0]["s"], words[-1]["e"]
    weights = [max(len(re.sub(r"\W", "", t)), 1) for t in script]
    tot, acc, out = sum(weights), 0, []
    for t, wt in zip(script, weights):
        out.append({"w": t, "s": t0 + (t1 - t0) * acc / tot,
                    "e": t0 + (t1 - t0) * (acc + wt) / tot})
        acc += wt
    return out


def chunk(words, max_words, max_chars=22):
    """Agrupa en eventos de <=max_words palabras y <=max_chars; corta en puntuacion."""
    groups, cur = [], []
    for w in words:
        cur.append(w)
        n = len(" ".join(x["w"] for x in cur))
        if len(cur) >= max_words or n >= max_chars or re.search(r"[.!?;,:]$", w["w"]):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


def build_ass(words, out, max_words=3, font="DejaVu Sans", size=96):
    subs = pysubs2.SSAFile()
    subs.info["PlayResX"], subs.info["PlayResY"] = "1080", "1920"
    subs.info["WrapStyle"] = "0"
    st = pysubs2.SSAStyle(
        fontname=font, fontsize=size, bold=True,
        primarycolor=pysubs2.Color(255, 214, 0),      # palabra activa
        secondarycolor=pysubs2.Color(255, 255, 255),  # pendiente
        outlinecolor=pysubs2.Color(0, 0, 0), backcolor=pysubs2.Color(0, 0, 0, 120),
        outline=7, shadow=4, alignment=2,  # abajo-centro
        marginl=70, marginr=70, marginv=430,  # ~tercio inferior
    )
    subs.styles["Default"] = st
    groups = chunk(words, max_words)
    for gi, g in enumerate(groups):
        start = g[0]["s"]
        end = g[-1]["e"]
        if gi + 1 < len(groups):
            end = min(max(end, g[-1]["e"]), groups[gi + 1][0]["s"]) if groups[gi + 1][0]["s"] > end else end
        parts = []
        for i, w in enumerate(g):
            nxt = g[i + 1]["s"] if i + 1 < len(g) else end
            cs = max(int(round((nxt - w["s"]) * 100)), 1)
            parts.append("{\\kf%d}%s" % (cs, w["w"].upper()))
        subs.append(pysubs2.SSAEvent(start=int(start * 1000), end=int(end * 1000),
                                     text=" ".join(parts)))
    subs.save(out)
    return len(groups)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--language", default="es")
    ap.add_argument("--text", help="archivo con el guion (alinea sus palabras)")
    ap.add_argument("--max-words", type=int, default=3)
    ap.add_argument("--font", default="DejaVu Sans")
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--words-json", help="guarda/usa words (si es posterior al audio se salta whisper)")
    a = ap.parse_args()
    if a.words_json and words_fresh(a.words_json, a.audio):
        words = json.load(open(a.words_json))
    else:
        words = transcribe(a.audio, a.model, a.device, a.compute_type, a.language)
        if a.words_json:
            json.dump(words, open(a.words_json, "w"), ensure_ascii=False)
    if a.text:
        words = align_script(words, open(a.text, encoding="utf-8").read())
    n = build_ass(words, a.out, a.max_words, a.font, a.size)
    print(f"{len(words)} palabras, {n} eventos -> {a.out}")


if __name__ == "__main__":
    sys.exit(main())
