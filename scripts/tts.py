#!/usr/bin/env python3
"""TTS en español con Qwen3-TTS Base (clonado de voz). Ejecutar con .venv/bin/python.

El modelo Base necesita un audio de referencia; modelo, voz y muestreo salen de config/tts.json
(por defecto, la voz de la identidad "ana"). Con --ref-text usa modo ICL (mas fiel).
"""
import argparse, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_norm import normalize  # noqa: E402  (respeletreo fonetico SOLO para el TTS, no para subtitulos)

MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
GAP_S = 0.15
CFG_FILE = ROOT / "config/tts.json"
# claves de muestreo admitidas por generate_voice_clone (qwen_tts/inference/qwen3_tts_model.py)
GEN_KEYS = ("do_sample", "top_k", "top_p", "temperature", "repetition_penalty", "subtalker_dosample",
            "subtalker_top_k", "subtalker_top_p", "subtalker_temperature", "max_new_tokens")


def load_cfg(path=CFG_FILE):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}


def split_chunks(text, max_sent=3):
    sents = [s.strip() for s in re.split(r"(?<=[.!?…])\s+", text.strip()) if s.strip()]
    return [" ".join(sents[i:i + max_sent]) for i in range(0, len(sents), max_sent)]


def synth_text(model, prompt, text, language, max_sent, torch, np, seed=None, gen=None, norm=True, lex="none"):
    """Sintetiza un texto por chunks; libera cache CUDA entre chunks."""
    chunks = split_chunks(text, max_sent)
    if not chunks:
        raise ValueError("texto vacio")
    parts, info, sr = [], [], None
    for i, ch in enumerate(chunks):
        spoken = normalize(ch, lex) if norm else ch
        for attempt in range(3):  # reintento si sale NaN/inf (fp16) o duracion absurda (no paro el EOS)
            if seed is not None:  # la API no tiene seed; el muestreo usa el RNG global de torch
                torch.manual_seed(seed + i + 1000 * attempt)
            wavs, sr = model.generate_voice_clone(text=spoken, language=language, voice_clone_prompt=prompt,
                                                  **(gen or {}))
            w0 = np.asarray(wavs[0], dtype=np.float32)
            if np.isfinite(w0).all() and len(w0) / sr < 0.25 * max(len(spoken), 20):
                break
            print(f"chunk {i}: intento {attempt} descartado (NaN o duracion {len(w0)/sr:.1f}s)", flush=True)
        w = np.asarray(wavs[0], dtype=np.float32)
        if parts:
            parts.append(np.zeros(int(GAP_S * sr), dtype=np.float32))
        parts.append(w)
        info.append({"index": i, "text": ch, "spoken": spoken, "duration_s": round(len(w) / sr, 3)})
        print(f"chunk {i}: {len(w)/sr:.2f}s", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return np.concatenate(parts), sr, info


def write_out(sf, out, audio, sr, info):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), audio, sr)
    out.with_suffix(".json").write_text(json.dumps(
        {"sample_rate": sr, "gap_s": GAP_S, "total_s": round(len(audio) / sr, 3),
         "chunks": info}, ensure_ascii=False, indent=2), encoding="utf-8")


def resolve_cfg(a):
    """Prioridad: CLI > config/tts.json > valores por defecto historicos."""
    c = load_cfg(a.config) if a.config else load_cfg()
    d = {"model": MODEL, "dtype": "float32", "mode": "xvector", "ref_audio": str(ROOT / "config/identities/ana/voz.wav"),
         "ref_text": None, "sentences_per_chunk": 3, "seed": None, "language": "Spanish", "normalize": True, "lexicon": "none", "gen": {}}
    d.update({k: v for k, v in c.items() if not k.startswith("_")})
    for k in ("model", "dtype", "ref_audio", "language"):
        if getattr(a, k) is not None:
            d[k] = getattr(a, k)
    if a.ref_text is not None:
        d["ref_text"], d["mode"] = a.ref_text, "icl"
    if a.mode:
        d["mode"] = a.mode
    if a.sentences_per_chunk is not None:
        d["sentences_per_chunk"] = a.sentences_per_chunk
    if a.seed is not None:
        d["seed"] = a.seed
    if a.no_norm:
        d["normalize"] = False
    if a.gen:
        d["gen"] = {**d["gen"], **json.loads(a.gen)}
    # rutas relativas -> ROOT; ref_text puede ser fichero (ref_text_file) o literal
    for k in ("ref_audio", "ref_text_file"):
        if d.get(k) and not Path(d[k]).is_absolute():
            d[k] = str(ROOT / d[k])
    if d["mode"] == "icl" and not d.get("ref_text"):
        d["ref_text"] = Path(d["ref_text_file"]).read_text(encoding="utf-8").strip()
    bad = set(d["gen"]) - set(GEN_KEYS)
    if bad:
        sys.exit(f"claves gen no validas: {bad}")
    return d


def load_model(cfg, torch):
    from qwen_tts import Qwen3TTSModel
    model = Qwen3TTSModel.from_pretrained(cfg["model"], device_map=cfg.get("device", "cuda"),
                                          dtype=getattr(torch, cfg["dtype"]))
    prompt = model.create_voice_clone_prompt(
        ref_audio=cfg["ref_audio"], ref_text=cfg["ref_text"] if cfg["mode"] == "icl" else None,
        x_vector_only_mode=cfg["mode"] != "icl")
    return model, prompt


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--text")
    g.add_argument("--file")
    g.add_argument("--batch", help="JSON con lista de {id,text,out}: un solo modelo y prompt para todos")
    ap.add_argument("--out")
    ap.add_argument("--config", default=None, help="JSON de configuracion (def. config/tts.json)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--dtype", default=None, choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--mode", default=None, choices=["xvector", "icl"])
    ap.add_argument("--ref-audio", default=None)
    ap.add_argument("--ref-text", default=None, help="transcripcion del ref-audio (activa modo ICL)")
    ap.add_argument("--language", default=None)
    ap.add_argument("--sentences-per-chunk", type=int, default=None)
    ap.add_argument("--gen", default=None, help='JSON de muestreo, p.ej. \'{"temperature":0.8,"top_p":0.9}\'')
    ap.add_argument("--no-norm", action="store_true", help="no aplicar text_norm.normalize al texto del TTS")
    ap.add_argument("--seed", type=int, default=None,
                    help="torch.manual_seed(seed+chunk) antes de cada chunk (reproducibilidad del muestreo)")
    a = ap.parse_args()
    if not a.batch and not a.out:
        ap.error("--out es obligatorio salvo con --batch")
    cfg = resolve_cfg(a)
    if a.device:
        cfg["device"] = a.device

    if a.batch:
        items = json.loads(Path(a.batch).read_text(encoding="utf-8"))
        if not items:
            sys.exit("batch vacio")
        for it in items:
            if not all(k in it for k in ("id", "text", "out")):
                sys.exit(f"item batch invalido (necesita id,text,out): {it}")
    else:
        text = a.text if a.text else Path(a.file).read_text(encoding="utf-8")
        if not split_chunks(text, cfg["sentences_per_chunk"]):
            sys.exit("texto vacio")
        items = [{"id": "single", "text": text, "out": a.out}]

    import numpy as np, soundfile as sf, torch
    model, prompt = load_model(cfg, torch)
    print("cfg:", json.dumps({k: v for k, v in cfg.items() if k != "ref_text"}, ensure_ascii=False), flush=True)

    results = []
    for it in items:
        audio, sr, info = synth_text(model, prompt, it["text"], cfg["language"], cfg["sentences_per_chunk"],
                                     torch, np, cfg["seed"], cfg["gen"], cfg["normalize"], cfg["lexicon"])
        write_out(sf, it["out"], audio, sr, info)
        results.append({"id": it["id"], "out": str(it["out"]), "duration_s": round(len(audio) / sr, 3)})
        print(f"ok {it['out']} ({len(audio)/sr:.2f}s)", flush=True)
    if a.batch:
        print(json.dumps({"items": results}, ensure_ascii=False))


if __name__ == "__main__":
    main()
