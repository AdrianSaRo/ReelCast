#!/usr/bin/env python3
"""Mejora de dientes/boca del clip de cara de FlashHead (512x512) con GFPGAN v1.4 + mezcla parcial.

Entrada: clip face .mp4 (512x512, 25 fps, con audio) -> salida .mp4 mejorado, audio INTACTO (copia de la pista).
Como la cara es estatica en el recorte, la alineacion (affine a plantilla FFHQ 512) se calcula UNA vez (fotograma 0,
RetinaFace de facexlib) y se reutiliza: mas rapido y sin jitter. En cada fotograma: warp -> GFPGAN -> mezcla
alpha (def. 0,65) SOLO dentro de una mascara eliptica suave alrededor de la boca (union de cajas de boca por
fotograma, mediapipe) -> warp inverso -> pegado. El resto de la cara queda identico (identidad intacta).
Estabilidad temporal: EMA de la diferencia (restaurado - original) en el espacio alineado.
Cache por hash (entrada + params + version) en <out>.key. Uso:
  face_enhance.py --clip in.mp4 --out out.mp4 [--alpha 0.8] [--ema 0.5] [--device cuda|cpu] [--out-size 512]
Python: .venv-enhance. Modelos: assets/models/enhance/ (GFPGANv1.4.pth, detection_Resnet50_Final.pth, ...)
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "assets/models/enhance"
PY_ENH = ROOT / ".venv-enhance/bin/python"
VERSION = 1
DEFAULTS = dict(alpha=0.8, ema=0.5, mouth_scale=0.85)


def params_key(clip, alpha, ema, extra=""):
    h = hashlib.sha256()
    h.update(Path(clip).read_bytes())
    h.update(f"v{VERSION}|gfpganv1.4|a{alpha}|e{ema}|ms{DEFAULTS['mouth_scale']}|{extra}".encode())
    return h.hexdigest()[:16]


def enhance_clip(clip, out, alpha=DEFAULTS["alpha"], ema=DEFAULTS["ema"], device=None, force=False, extra=""):
    """Llama desde cualquier python: delega en .venv-enhance. Devuelve la ruta de salida (o la entrada si falla)."""
    key = params_key(clip, alpha, ema, extra)
    k = Path(str(out) + ".key")
    if not force and Path(out).exists() and k.exists() and k.read_text() == key:
        return out
    cmd = [str(PY_ENH), str(Path(__file__).resolve()), "--clip", str(clip), "--out", str(out),
           "--alpha", str(alpha), "--ema", str(ema)]
    if device:
        cmd += ["--device", device]
    env = dict(os.environ, LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libGL.so.1")
    r = subprocess.run(cmd, env=env)
    if r.returncode and not device:      # p. ej. OOM de GPU compartida -> reintento en CPU
        r = subprocess.run(cmd + ["--device", "cpu"], env=env)
    if r.returncode or not Path(out).exists():
        return None
    k.write_text(key)
    return out


# ---------------------------------------------------------------- worker (venv enhance)
def run(a):
    import cv2
    import numpy as np
    import torch
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    from facexlib.utils.face_restoration_helper import FaceRestoreHelper
    from gfpgan.archs.gfpganv1_clean_arch import GFPGANv1Clean

    dev = a.device
    if not dev:
        # GPU solo si hay >2,5 GiB libres (otro proceso, p. ej. TTS, puede tenerla); si no, CPU
        dev = "cuda" if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 2.5 * 2 ** 30 else "cpu"
    dev = torch.device(dev)
    print(f"face_enhance: dispositivo {dev}", file=sys.stderr)
    cap = cv2.VideoCapture(a.clip)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        sys.exit("clip vacio")
    n = len(frames)

    # --- alineacion unica (fotograma central)
    os.environ.setdefault("FACEXLIB_CACHE", str(MODELS))
    helper = FaceRestoreHelper(1, face_size=512, crop_ratio=(1, 1), det_model="retinaface_resnet50",
                               save_ext="png", use_parse=False, device=dev, model_rootpath=str(MODELS))
    helper.read_image(frames[n // 2])
    if helper.get_face_landmarks_5(only_center_face=True, eye_dist_threshold=5) < 1:
        sys.exit("sin cara detectada")
    helper.align_warp_face()
    M = helper.affine_matrices[0]            # imagen -> alineado 512
    Minv = cv2.invertAffineTransform(M)

    # --- caja de boca (mediapipe) por fotograma -> elipse fija en espacio alineado
    task = os.environ.get("FACE_LANDMARKER") or str(MODELS / "face_landmarker.task")
    det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=task), num_faces=1))
    pts = []
    for f in frames[:: max(1, n // 24)]:
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
        if not r.face_landmarks:
            continue
        L = r.face_landmarks[0]
        h, w = f.shape[:2]
        for i in (61, 291, 0, 17, 13, 14, 78, 308):
            pts.append([L[i].x * w, L[i].y * h])
    if not pts:
        sys.exit("sin landmarks de boca")
    pts = cv2.transform(np.array(pts, np.float32)[None], M)[0]
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    rx = (x1 - x0) / 2 * 1.45 * a.mouth_scale
    ry = (y1 - y0) / 2 * 1.9 * a.mouth_scale
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    mask_al = np.clip((1.0 - d) / 0.35, 0, 1)          # 1 dentro, borde suave del 35 %
    mask_al = cv2.GaussianBlur(mask_al, (0, 0), 4)[..., None] * a.alpha
    mask_img = cv2.warpAffine(mask_al, Minv, (512, 512), flags=cv2.INTER_LINEAR)[..., None] \
        if mask_al.ndim == 3 else cv2.warpAffine(mask_al, Minv, (512, 512))[..., None]
    if mask_img.ndim == 2:
        mask_img = mask_img[..., None]

    # --- red
    net = GFPGANv1Clean(out_size=512, num_style_feat=512, channel_multiplier=2, decoder_load_path=None,
                        fix_decoder=False, num_mlp=8, input_is_latent=True, different_w=True,
                        narrow=1, sft_half=True)
    sd = torch.load(str(MODELS / "GFPGANv1.4.pth"), map_location="cpu")
    net.load_state_dict(sd["params_ema"] if "params_ema" in sd else sd, strict=True)
    net.eval().to(dev)
    del helper.face_det, helper.face_parse
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    def restore(batch):
        x = np.stack([cv2.warpAffine(f, M, (512, 512), flags=cv2.INTER_LINEAR) for f in batch])
        t = torch.from_numpy(x[..., ::-1].copy()).permute(0, 3, 1, 2).float().div(255).to(dev)
        t = (t - 0.5) / 0.5
        with torch.no_grad():
            o = net(t, return_rgb=False)[0]
        o = ((o.clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1).cpu().numpy()[..., ::-1] * 255
        return x.astype(np.float32), o.astype(np.float32)

    outs = []
    prev = None
    bs = a.batch
    for i in range(0, n, bs):
        orig_al, res_al = restore(frames[i:i + bs])
        for j in range(len(orig_al)):
            delta = res_al[j] - orig_al[j]
            if prev is not None and a.ema > 0:
                delta = a.ema * prev + (1 - a.ema) * delta   # EMA temporal de la correccion
            prev = delta
            # correccion (en alineado) -> espacio imagen, mezcla enmascarada
            d_img = cv2.warpAffine(delta, Minv, (512, 512), flags=cv2.INTER_LINEAR)
            fr = frames[i + j].astype(np.float32) + d_img * mask_img
            outs.append(np.clip(fr, 0, 255).astype(np.uint8))

    # --- escribir sin audio y mux con la pista original (copia)
    tmp = tempfile.mkdtemp(prefix="fenh_")
    try:
        silent = os.path.join(tmp, "v.mp4")
        p = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                              "-s", "512x512", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "slow",
                              "-crf", "12", "-pix_fmt", "yuv420p", silent], stdin=subprocess.PIPE)
        for f in outs:
            p.stdin.write(f.tobytes())
        p.stdin.close()
        p.wait()
        r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", silent, "-i", a.clip,
                            "-map", "0:v", "-map", "1:a?", "-c", "copy", a.out])
        if r.returncode:
            sys.exit("mux fallo")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=DEFAULTS["alpha"])
    ap.add_argument("--ema", type=float, default=DEFAULTS["ema"])
    ap.add_argument("--mouth-scale", type=float, default=DEFAULTS["mouth_scale"], dest="mouth_scale")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if sys.executable != str(PY_ENH) and "gfpgan" not in sys.modules and not PY_ENH.samefile(sys.executable):
        # lanzado con otro python: delegar
        r = enhance_clip(a.clip, a.out, a.alpha, a.ema, a.device, a.force)
        sys.exit(0 if r else 1)
    key = params_key(a.clip, a.alpha, a.ema)
    run(a)
    Path(a.out + ".key").write_text(key)
