#!/usr/bin/env python3
"""Cara hablante con SoulX-FlashHead (Lite). Wrapper CLI + worker.

Uso (python3 del sistema; lanza el venv .venv-flashhead por su cuenta):
  python3 scripts/face.py --image retrato.png --audio voz.wav --out cara.mp4
  python3 scripts/face.py --batch items.json            # [{"id","image","audio","out"}, ...]
  python3 scripts/face.py ... --dry-run                 # solo imprime el comando

Lote: cada item se genera en un proceso worker propio (carga ~40 s, modo 'stream' como
generate_video.py); asi la VRAM queda limpia entre items (en proceso daba OOM en el 2o).
Cache: <out>.key = hash(bytes imagen + bytes audio + crop + seed); si coincide y out existe se salta
(--force lo ignora). Salida: mp4 512x512 25 fps con la pista de audio incrustada (render.py la ignora).
Recorte: la inferencia reescala+recorta al centro a 512x512 (resize_and_centercrop). Con
--face-crop auto (def.) se pasa use_face_crop=True del repo: mediapipe detecta la cara y recorta
alrededor de ella antes. Con --face-crop off se usa el retrato tal cual (centro). Para un retrato
9:16 de flux conviene 'auto'.
Metadatos: junto a cada clip se guarda <out>.json con rect=[x,y,w,h] del recorte en el retrato
(para compose_face.py); --meta-only lo genera para clips ya existentes (CPU).
Entorno: FH_OFFLOAD=1 (parches de VRAM), PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,
LD_PRELOAD=libGL.so.1 (mediapipe), cwd=third_party/SoulX-FlashHead. Pico ~5,7 GB VRAM: la GPU
debe estar libre de ComfyUI. Coste en una RTX 2060: ~22 s por segundo de audio + ~45 s de carga por item.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FH = ROOT / "third_party/SoulX-FlashHead"
PY_FH = ROOT / ".venv-flashhead/bin/python"


def digest(item, crop, seed):
    h = hashlib.sha256()
    for p in (item["image"], item["audio"]):
        h.update(Path(p).read_bytes())
        h.update(b"\0")
    h.update(f"{crop}|{seed}|lite".encode())
    return h.hexdigest()[:16]


def cached(item, key):
    out, k = Path(item["out"]), Path(item["out"] + ".key")
    return out.exists() and k.exists() and k.read_text() == key


# ------------------------------------------------------------------ worker (venv flashhead)
def worker(items, crop, seed):
    sys.path.insert(0, str(FH))
    os.chdir(FH)
    import numpy as np
    import librosa
    import torch
    from collections import deque
    import flash_head.src.pipeline.flash_head_pipeline as fh_pipeline
    from flash_head.inference import (get_pipeline, get_base_data, get_infer_params,
                                      get_audio_embedding, run_pipeline)
    from generate_video import save_video

    # Sin torch.compile: cada proceso genera pocos segundos y la compilacion (~60 s en una RTX 2060) no se
    # amortiza (el bloque tarda lo mismo compilado, ~21 s); la imagen es la misma (PSNR 43 dB).
    fh_pipeline.COMPILE_MODEL = fh_pipeline.COMPILE_VAE = False

    pipe = get_pipeline(world_size=1, ckpt_dir="models/SoulX-FlashHead-1_3B",
                        wav2vec_dir="models/wav2vec2-base-960h", model_type="lite")
    res = []
    for it in items:
        get_base_data(pipe, it["image"], seed, crop == "auto")
        ip = get_infer_params()
        sr, fps = ip["sample_rate"], ip["tgt_fps"]
        slice_len = ip["frame_num"] - ip["motion_frames_num"]
        sl = slice_len * sr // fps
        wav, _ = librosa.load(it["audio"], sr=sr, mono=True)
        if len(wav) % sl:
            wav = np.concatenate([wav, np.zeros(sl - len(wav) % sl, dtype=wav.dtype)])
        n_cache = sr * ip["cached_audio_duration"]
        end_idx = ip["cached_audio_duration"] * fps
        start_idx = end_idx - ip["frame_num"]
        dq = deque([0.0] * n_cache, maxlen=n_cache)
        frames = []
        for ch in wav.reshape(-1, sl):
            dq.extend(ch.tolist())
            emb = get_audio_embedding(pipe, np.array(dq), start_idx, end_idx)
            v = run_pipeline(pipe, emb)[ip["motion_frames_num"]:]
            torch.cuda.synchronize()
            frames.append(v.cpu())
        Path(it["out"]).parent.mkdir(parents=True, exist_ok=True)
        save_video(frames, str(it["out"]), it["audio"], fps=fps)
        print(f"FACE_DONE {it['id']} {it['out']}", flush=True)
        res.append(it["id"])
        torch.cuda.empty_cache()
    return res


# ------------------------------------------------------------------ metadatos del recorte (CPU)
def crop_meta(item, crop):
    """Escribe <out>.json con el rectangulo (x,y,w,h) del retrato que FlashHead recorta (misma logica que
    flash_head/utils/facecrop.get_scaled_bbox, ratio 2.0) y ganancias RGB para casar tonos. Solo CPU."""
    sys.path.insert(0, str(FH))
    import subprocess as sp
    import tempfile
    import numpy as np
    from PIL import Image
    img = Image.open(item["image"]).convert("RGB")
    iw, ih = img.size
    x, y, w, h = 0, 0, iw, ih
    if crop == "auto":
        from flash_head.utils.cpu_face_handler import CPUFaceHandler
        boxes, _ = CPUFaceHandler()(np.array(img))
        if len(boxes):
            b = [boxes[0][0] * iw, boxes[0][1] * ih, boxes[0][2] * iw, boxes[0][3] * ih]
            cx, nw = (b[0] + b[2]) / 2, (b[2] - b[0]) * 2.0
            cy = (b[1] + b[3]) / 2
            x1, y1 = int(max(0, cx - nw * 0.5)), int(max(0, cy - nw * 0.55))
            x2, y2 = int(min(iw, cx + nw * 0.5)), int(min(ih, cy + nw * 0.45))
            x, y, w, h = x1, y1, x2 - x1, y2 - y1
    else:  # resize_and_centercrop a 512x512 (cover)
        s = min(iw, ih)
        x, y, w, h = (iw - s) // 2, (ih - s) // 2, s, s
    gain = [1.0, 1.0, 1.0]
    with tempfile.TemporaryDirectory() as td:
        f0 = Path(td) / "f0.png"
        sp.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", item["out"], "-frames:v", "1", str(f0)])
        if f0.exists():
            ref = np.asarray(img.crop((x, y, x + w, y + h)).resize((256, 256), Image.LANCZOS), np.float32)
            cur = np.asarray(Image.open(f0).convert("RGB").resize((256, 256), Image.LANCZOS), np.float32)
            yy, xx = np.mgrid[0:256, 0:256]
            m = (((xx - 128) / 90) ** 2 + ((yy - 140) / 100) ** 2) < 1
            gain = [float(np.clip(ref[..., c][m].mean() / max(cur[..., c][m].mean(), 1), 0.92, 1.08)) for c in range(3)]
    meta = {"image": item["image"], "rect": [x, y, w, h], "image_size": [iw, ih], "gain": gain}
    Path(item["out"] + ".json").write_text(json.dumps(meta))
    print(f"CROP_META {item['out']}.json rect={meta['rect']} gain={[round(g, 3) for g in gain]}", flush=True)


# ------------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image")
    ap.add_argument("--audio")
    ap.add_argument("--out")
    ap.add_argument("--batch", help="JSON con lista de {id,image,audio,out}")
    ap.add_argument("--face-crop", default="auto", choices=["auto", "off"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--meta-only", action="store_true", help="solo (re)generar <out>.json del recorte, sin GPU")
    ap.add_argument("--meta-worker", help=argparse.SUPPRESS)
    ap.add_argument("--worker", help=argparse.SUPPRESS)  # interno: json de items ya filtrados
    a = ap.parse_args()

    if a.meta_worker:
        for it in json.loads(Path(a.meta_worker).read_text()):
            crop_meta(it, a.face_crop)
        return
    if a.worker:
        worker(json.loads(Path(a.worker).read_text()), a.face_crop, a.seed)
        return
    if a.batch:
        items = json.loads(Path(a.batch).read_text())
    elif a.image and a.audio and a.out:
        items = [{"id": Path(a.out).stem, "image": a.image, "audio": a.audio, "out": a.out}]
    else:
        ap.error("indica --image --audio --out o --batch")
    for it in items:
        for k in ("image", "audio", "out"):
            it[k] = str(Path(it[k]).resolve())
        it.setdefault("id", Path(it["out"]).stem)
    if a.meta_only:  # CPU: usa el python del venv flashhead (mediapipe/PIL) sin cargar el modelo
        mj = Path(items[0]["out"] + ".meta_todo.json")
        mj.write_text(json.dumps([it for it in items if Path(it["out"]).exists()]))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", LD_PRELOAD="libGL.so.1")
        r = subprocess.run([str(PY_FH), str(Path(__file__).resolve()), "--meta-worker", str(mj),
                            "--face-crop", a.face_crop], env=env, cwd=FH)
        mj.unlink(missing_ok=True)
        sys.exit(r.returncode)
    keys = {}
    todo = []
    for it in items:
        if not a.dry_run or (Path(it["image"]).exists() and Path(it["audio"]).exists()):
            keys[it["id"]] = digest(it, a.face_crop, a.seed)
        if not a.force and it["id"] in keys and cached(it, keys[it["id"]]):
            print(f"[cache] {it['id']}")
        else:
            todo.append(it)
    if not todo:
        print(json.dumps({"items": [{"id": i["id"], "out": i["out"]} for i in items]}))
        return
    env = dict(os.environ, FH_OFFLOAD="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               LD_PRELOAD="libGL.so.1")
    # Un proceso por item: el 2o item en el mismo proceso daba OOM en el VAE (memoria residual del
    # 1er item); recargar pesos cuesta ~40 s por item pero libera la GPU por completo.
    for n, it in enumerate(todo, 1):
        wj = Path(it["out"] + ".todo.json")
        cmd = [str(PY_FH), str(Path(__file__).resolve()), "--worker", str(wj),
               "--face-crop", a.face_crop, "--seed", str(a.seed)]
        if a.dry_run:
            print(f"(cwd={FH}) FH_OFFLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                  f"LD_PRELOAD=libGL.so.1 {' '.join(cmd)}   # item {n}/{len(todo)}")
            continue
        Path(wj).parent.mkdir(parents=True, exist_ok=True)
        wj.write_text(json.dumps([it]))
        r = subprocess.run(cmd, env=env, cwd=FH)
        wj.unlink(missing_ok=True)
        if r.returncode:
            sys.exit(f"FlashHead fallo en {it['id']} (codigo {r.returncode})")
        if not Path(it["out"]).exists():
            sys.exit(f"FlashHead no genero {it['out']}")
        Path(it["out"] + ".key").write_text(keys[it["id"]])
        mw = Path(str(wj) + ".m")
        mw.write_text(json.dumps([it]))
        subprocess.run([str(PY_FH), str(Path(__file__).resolve()), "--meta-worker", str(mw),
                        "--face-crop", a.face_crop], env=dict(env, CUDA_VISIBLE_DEVICES=""), cwd=FH)
        mw.unlink(missing_ok=True)
    if a.dry_run:
        return
    print(json.dumps({"items": [{"id": i["id"], "out": i["out"]} for i in items]}))


if __name__ == "__main__":
    main()
