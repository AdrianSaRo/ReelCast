#!/usr/bin/env python3
"""Similitud facial con OpenCV: YuNet (deteccion, MIT) + SFace (reconocimiento, Apache 2.0), en CPU.
Uso: .venv-identity/bin/python scripts/identity_check.py --refs config/identities/ana/refs/ref_front.png [...] --shots a.png b.png [--json]
Coseno medio de cada toma contra las refs. Solo orientativo: en retratos generados, la misma persona dio 0.67-0.96 y personas distintas 0.48-0.80
(se solapan); el umbral oficial de SFace (0.36) no sirve aqui. Confirmar siempre a ojo.
Los modelos (~40 MB) se descargan la primera vez en assets/models/face_id/."""
import argparse, json, sys, urllib.request
from pathlib import Path
import numpy as np, cv2

MODELS = Path(__file__).resolve().parent.parent / "assets/models/face_id"
HF = "https://huggingface.co/opencv/{}/resolve/main/{}"
DET = ("face_detection_yunet", "face_detection_yunet_2023mar.onnx")
REC = ("face_recognition_sface", "face_recognition_sface_2021dec.onnx")

def model(repo, name):
    f = MODELS / name
    if not f.exists():
        MODELS.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".part")
        urllib.request.urlretrieve(HF.format(repo, name), tmp)
        tmp.rename(f)
    return str(f)

def embed(det, rec, path):
    img = cv2.imread(path)
    if img is None:
        return None
    k = min(1.0, 640 / max(img.shape[:2]))
    img = cv2.resize(img, None, fx=k, fy=k)
    det.setInputSize((img.shape[1], img.shape[0]))
    faces = det.detect(img)[1]
    if faces is None:
        return None
    f = max(faces, key=lambda f: f[2] * f[3])
    e = rec.feature(rec.alignCrop(img, f))[0]
    return e / np.linalg.norm(e)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", nargs="+", required=True)
    ap.add_argument("--shots", nargs="+", required=True)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    det = cv2.FaceDetectorYN.create(model(*DET), "", (320, 320))
    rec = cv2.FaceRecognizerSF.create(model(*REC), "")
    R = [e for e in (embed(det, rec, p) for p in a.refs) if e is not None]
    if not R:
        sys.exit("sin cara en las referencias")
    res = {}
    for p in a.shots:
        e = embed(det, rec, p)
        res[p] = None if e is None else float(np.mean([e @ r for r in R]))
    vals = [v for v in res.values() if v is not None]
    summ = {"n": len(res), "sin_cara": len(res) - len(vals),
            "mean": float(np.mean(vals)) if vals else None, "min": float(min(vals)) if vals else None}
    if a.json:
        print(json.dumps({"shots": res, "summary": summ}, indent=1))
    else:
        for p, v in res.items():
            print(f"{'sin cara' if v is None else f'{v:.3f}'}  {p}")
        print(f"media={summ['mean']} min={summ['min']} sin_cara={summ['sin_cara']}/{summ['n']}")

if __name__ == "__main__":
    main()
