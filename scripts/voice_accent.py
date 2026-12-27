#!/usr/bin/env python3
"""Fija el acento castellano de las voces candidatas. Se ejecuta con .venv-accent/bin/python.

  .venv-accent/bin/python scripts/voice_accent.py work/identidades/lucia --n 4 --pitch 170-225

Lee CARPETA/timbre_*.wav (timbres inventados por Qwen3-TTS VoiceDesign) y escribe voz_1.wav..voz_N.wav y voces.json.
Metodo: 1) mide el tono de cada timbre y descarta los de fuera de rango; 2) se queda con los N mas distintos entre
si; 3) Chatterbox es-ES lee las frases con el timbre (12 tomas por frase, gana la mejor); 4) repite con esa voz
como referencia (8 tomas). Una toma es mejor si pone las zetas en su sitio, sin "dj", a buen ritmo y con el tono
del timbre. El motor de los videos (Qwen3-TTS Base) conserva el acento de la referencia.

Lo llama new_identity.py candidates; no hace falta lanzarlo a mano.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

# Las tres frases que suenan en voz_N.wav; new_identity.TEXT es su union con espacios (y lo que dice voz.txt).
PHRASES = ("¡Hola! Gracias por quedarte, que hoy empezamos con cinco cenas sencillas.",
           "El jueves hago lentejas con zanahoria y un poco de arroz.",
           "Y el último truco te hace ahorrar en cada cesta de la compra.")

TAKES_1, TAKES_2 = 12, 8        # tomas por frase: primera vuelta (timbre) y segunda (voz fijada)
CPS_MIN, CPS_MAX = 9, 21        # caracteres por segundo aceptables
SEED = 100
EXAGGERATION = 0.6
PAUSE = 0.2                     # s entre frases
SR_ANALYSIS = 16000
ES, BASE = "ResembleAI/Chatterbox-Multilingual-es-es", "ResembleAI/chatterbox"
PHONEMES = "facebook/wav2vec2-lv-60-espeak-cv-ft"


class NoUsableTake(Exception):
    """Ninguna toma de una frase sirve; se descarta esa voz y se sigue con las demas."""


def count_zetas(text):
    """Sonidos [θ] que debe llevar el texto en castellano: z, y c ante e/i/é/í."""
    return len(re.findall(r"z|c(?=[eiéí])", text.lower()))


def parse_pitch(s):
    """'90-150' -> (90.0, 150.0)."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*", s)
    if not m or float(m.group(1)) >= float(m.group(2)):
        raise ValueError(f"tono '{s}': usa MIN-MAX en Hz, por ejemplo 90-150")
    return float(m.group(1)), float(m.group(2))


def score(zetas, heard_zetas, heard_dzh, cps, f0, target_f0):
    """Cuanto peor es una toma (menor es mejor). Una toma sin tono medible no vale (inf)."""
    if not (math.isfinite(f0) and f0 > 0):
        return math.inf
    return (abs(heard_zetas - zetas) + 0.5 * heard_dzh + max(0, CPS_MIN - cps) + max(0, cps - CPS_MAX)
            + abs(12 * math.log2(f0 / target_f0)) / 4)


def pick_distinct(items, sims, n):
    """Elige hasta n indices de items lo mas distintos entre si. sims(i, j): parecido entre dos items."""
    left, chosen = list(range(len(items))), []
    while left and len(chosen) < n:
        best = min(left, key=lambda i: max((sims(i, j) for j in chosen), default=0.0))
        chosen.append(best)
        left.remove(best)
    return chosen


# ---------------------------------------------------------------- modelos (imports pesados dentro)

def load_chatterbox(dev):
    import torch
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS, MTLTokenizer, S3Gen, T3, T3Config, VoiceEncoder
    from huggingface_hub import hf_hub_download as get
    from safetensors.torch import load_file
    ve = VoiceEncoder()
    ve.load_state_dict(torch.load(get(BASE, "ve.pt"), map_location="cpu", weights_only=True))
    t3 = T3(T3Config.multilingual())
    t3.load_state_dict(load_file(get(ES, "t3_es_es.safetensors")))
    s3 = S3Gen()
    s3.load_state_dict(torch.load(get(ES, "s3gen_v3.pt"), map_location="cpu", weights_only=True), strict=False)
    tok = MTLTokenizer(get(ES, "grapheme_mtl_merged_expanded_v1.json"))
    return ChatterboxMultilingualTTS(t3.to(dev).eval(), s3.to(dev).eval(), ve.to(dev).eval(), tok, dev)


class Engine:
    """Chatterbox es-ES + reconocedor de fonemas + medidas de tono y timbre."""

    def __init__(self, dev):
        import torch
        from chatterbox.mtl_tts import Conditionals
        from huggingface_hub import hf_hub_download as get
        from transformers import Wav2Vec2ForCTC
        self.torch, self.dev = torch, dev
        self.m = load_chatterbox(dev)
        self.phon = Wav2Vec2ForCTC.from_pretrained(PHONEMES).eval()
        with open(get(PHONEMES, "vocab.json"), encoding="utf-8") as f:
            self.vocab = {v: k for k, v in json.load(f).items()}
        self.base = Conditionals.load(get(BASE, "conds.pt")).to(dev)    # condicionantes T3 de fabrica

    def set_reference(self, path, factory_accent):
        """Voz a imitar. factory_accent: solo se copia el timbre (S3Gen) y el acento (T3) es el de fabrica,
        porque el timbre inventado puede sesear. En la segunda vuelta la referencia ya es castellana y se usa entera."""
        from chatterbox.mtl_tts import Conditionals
        from chatterbox.models.t3.modules.cond_enc import T3Cond
        torch = self.torch
        self.m.prepare_conditionals(str(path), exaggeration=EXAGGERATION)
        if not factory_accent:
            return
        t3 = T3Cond(speaker_emb=self.base.t3.speaker_emb,
                    cond_prompt_speech_tokens=self.base.t3.cond_prompt_speech_tokens,
                    emotion_adv=EXAGGERATION * torch.ones(1, 1, 1)).to(device=self.dev)
        self.m.conds = Conditionals(t3, self.m.conds.gen)

    @staticmethod
    def load(path):
        import librosa
        return librosa.load(str(path), sr=SR_ANALYSIS)[0]

    @staticmethod
    def f0(y, sr=SR_ANALYSIS):
        import librosa
        import numpy as np
        if sr != SR_ANALYSIS:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR_ANALYSIS)
        return float(np.nanmedian(librosa.pyin(y, fmin=65, fmax=450, sr=SR_ANALYSIS)[0]))

    def embed(self, path):
        import numpy as np
        e = self.m.ve.embeds_from_wavs([self.load(path)], sample_rate=SR_ANALYSIS).mean(0)
        return e / np.linalg.norm(e)

    def phonemes(self, y, sr):
        import librosa
        torch = self.torch
        y = librosa.resample(y, orig_sr=sr, target_sr=SR_ANALYSIS)
        x = (y - y.mean()) / (y.std() + 1e-7)
        with torch.no_grad():
            ids = self.phon(torch.tensor(x)[None].float()).logits[0].argmax(-1).tolist()
        return "".join(self.vocab[i] for k, i in enumerate(ids)
                       if (k == 0 or i != ids[k - 1]) and not self.vocab[i].startswith("<"))

    def round(self, takes, target_f0):
        """Lee las frases con la referencia puesta. Devuelve (audio, info por frase)."""
        import librosa
        import numpy as np
        torch, sr = self.torch, self.m.sr
        pieces, info = [], []
        for text in PHRASES:
            zetas, best = count_zetas(text), None
            for k in range(takes):
                torch.manual_seed(SEED + k)
                y = self.m.generate(text, "es", exaggeration=EXAGGERATION, cfg_weight=0.5).squeeze().cpu().numpy()
                y, _ = librosa.effects.trim(y, top_db=38)
                ph, cps, h = self.phonemes(y, sr), len(text) / (len(y) / sr), self.f0(y, sr)
                s = score(zetas, ph.count("θ"), ph.count("dʒ"), cps, h, target_f0)
                if math.isfinite(s) and (best is None or s < best[0]):
                    best = (s, y, ph)
            if best is None:
                raise NoUsableTake(f"ninguna toma de «{text}» tiene tono medible")
            pieces += [best[1], np.zeros(int(PAUSE * sr), dtype=np.float32)]
            info.append({"texto": text, "zetas_esperadas": zetas, "zetas_oidas": best[2].count("θ"),
                         "puntuacion": round(best[0], 2)})
        return np.concatenate(pieces[:-1]), info


def run(folder, n, pitch):
    import soundfile as sf
    import torch
    folder = Path(folder)
    timbres = sorted(folder.glob("timbre_*.wav"))
    if not timbres:
        sys.exit(f"no hay {folder}/timbre_*.wav; genera antes los timbres (new_identity.py candidates)")
    for old in folder.glob("voz_*.wav"):
        old.unlink()
    lo, hi = pitch
    eng = Engine("cuda" if torch.cuda.is_available() else "cpu")
    measured = [(p, eng.f0(eng.load(p)), eng.embed(p)) for p in timbres]
    for p, h, _ in measured:
        print(f"{p.stem}: {h:.0f} Hz", flush=True)
    ok = [x for x in measured if math.isfinite(x[1]) and lo <= x[1] <= hi]
    if not ok:
        tones = ", ".join(f"{p.stem} {h:.0f} Hz" for p, h, _ in measured)
        sys.exit(f"ningun timbre cae en {lo:.0f}-{hi:.0f} Hz (medidos: {tones}). "
                 "Cambia la descripcion de --voice o ajusta --pitch.")
    chosen = [ok[i] for i in pick_distinct(ok, lambda i, j: float(ok[i][2] @ ok[j][2]), n)]
    if len(chosen) < n:
        print(f"AVISO: solo {len(chosen)} timbres pasan el filtro de tono {lo:.0f}-{hi:.0f} Hz (pedidos {n}).",
              file=sys.stderr, flush=True)
    voices = []
    for p, h, _ in chosen:
        k = len(voices) + 1
        try:
            eng.set_reference(p, factory_accent=True)
            y, _ = eng.round(TAKES_1, h)
            tmp = folder / f"_ronda1_{k}.wav"
            sf.write(tmp, y, eng.m.sr, subtype="PCM_16")
            try:
                eng.set_reference(tmp, factory_accent=False)
                y, info = eng.round(TAKES_2, h)
            finally:
                tmp.unlink(missing_ok=True)
        except NoUsableTake as e:
            print(f"AVISO: {p.stem} descartado: {e}", file=sys.stderr, flush=True)
            continue
        sf.write(folder / f"voz_{k}.wav", y, eng.m.sr, subtype="PCM_16")
        voices.append({"voz": f"voz_{k}.wav", "timbre": p.name, "tono_hz": round(h), "frases": info})
        z = sum(f["zetas_oidas"] for f in info)
        print(f"voz_{k}.wav <- {p.stem} ({h:.0f} Hz): zetas {z}/{sum(f['zetas_esperadas'] for f in info)}", flush=True)
        torch.cuda.empty_cache()
    if not voices:
        sys.exit("ninguna voz salio bien; repite con otra --voice")
    (folder / "voces.json").write_text(json.dumps(voices, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", metavar="CARPETA")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--pitch", default="80-240", help="tono mediano admitido, MIN-MAX en Hz")
    a = ap.parse_args()
    try:
        pitch = parse_pitch(a.pitch)
    except ValueError as e:
        ap.error(str(e))
    run(a.folder, a.n, pitch)


if __name__ == "__main__":
    main()
