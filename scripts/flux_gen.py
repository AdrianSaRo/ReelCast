#!/usr/bin/env python3
"""Cliente stdlib de ComfyUI para FLUX.2 klein 4B Q4 GGUF (workflow del spike)."""
import argparse, json, sys, time, urllib.parse, urllib.request, uuid

def workflow(prompt, seed, w, h, steps, refs=(), ref_mpx=0.5):
    """refs: nombres de fichero ya subidos a ComfyUI (input/). Cada uno -> LoadImage ->
    ImageScaleToTotalPixels(ref_mpx) -> VAEEncode -> ReferenceLatent encadenado sobre el positivo."""
    wf = _base(prompt, seed, w, h, steps)
    pos = ["4", 0]
    for i, name in enumerate(refs):
        n = 100 + i * 10
        wf[str(n)] = {"class_type": "LoadImage", "inputs": {"image": name}}
        wf[str(n+1)] = {"class_type": "ImageScaleToTotalPixels", "inputs": {
            "image": [str(n), 0], "upscale_method": "lanczos", "megapixels": ref_mpx, "resolution_steps": 16}}
        wf[str(n+2)] = {"class_type": "VAEEncode", "inputs": {"pixels": [str(n+1), 0], "vae": ["3", 0]}}
        wf[str(n+3)] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": pos, "latent": [str(n+2), 0]}}
        pos = [str(n+3), 0]
    wf["7"]["inputs"]["positive"] = pos
    return wf

def upload(base, path):
    """Sube una imagen a ComfyUI (/upload/image, multipart stdlib); devuelve el nombre."""
    import os, hashlib
    data = open(path, "rb").read()
    name = f"ref_{hashlib.sha1(data).hexdigest()[:12]}{os.path.splitext(path)[1] or '.png'}"
    b = uuid.uuid4().hex
    body = (f'--{b}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
            f'Content-Type: application/octet-stream\r\n\r\n').encode() + data + (
            f'\r\n--{b}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n--{b}--\r\n').encode()
    req = urllib.request.Request(base + "/upload/image", body, {"Content-Type": f"multipart/form-data; boundary={b}"})
    return json.load(urllib.request.urlopen(req, timeout=60))["name"]

def _base(prompt, seed, w, h, steps):
    return {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "flux-2-klein-4b-Q4_K_M.gguf"}},
        "2": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": "Qwen3-4B-Q4_K_M.gguf", "type": "flux2"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
        "6": {"class_type": "EmptySD3LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "7": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "seed": seed, "steps": steps, "cfg": 1.0,
            "sampler_name": "euler", "scheduler": "simple",
            "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0], "denoise": 1.0}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "flux_gen"}},
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--height", type=int, default=1280)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--refs", nargs="+", default=[], help="imagenes de referencia de identidad (1-4)")
    ap.add_argument("--ref-mpx", type=float, default=0.5, help="megapixeles por referencia (def. 0.5)")
    ap.add_argument("--server", default="127.0.0.1:8188")
    ap.add_argument("--timeout", type=int, default=600)
    a = ap.parse_args()
    base = f"http://{a.server}"

    def get(path):
        with urllib.request.urlopen(base + path, timeout=60) as r:
            return r.read()

    body = json.dumps({"prompt": workflow(a.prompt, a.seed, a.width, a.height, a.steps, [upload(base, r) for r in a.refs], a.ref_mpx),
                       "client_id": str(uuid.uuid4())}).encode()
    req = urllib.request.Request(base + "/prompt", body, {"Content-Type": "application/json"})
    try:
        pid = json.load(urllib.request.urlopen(req, timeout=60))["prompt_id"]
    except urllib.error.HTTPError as e:
        sys.exit(f"ComfyUI rechazo el workflow: {e.read().decode()[:800]}")
    t0 = time.time()
    while True:
        h = json.loads(get(f"/history/{pid}"))
        if pid in h and h[pid].get("outputs"):
            break
        if pid in h and h[pid].get("status", {}).get("status_str") == "error":
            sys.exit("ComfyUI fallo (OOM u otro error), ver work/comfyui.log")
        if time.time() - t0 > a.timeout:
            sys.exit("timeout esperando a ComfyUI")
        time.sleep(1)
    img = next(i for o in h[pid]["outputs"].values() for i in o.get("images", []))
    q = urllib.parse.urlencode({"filename": img["filename"], "subfolder": img["subfolder"], "type": img["type"]})
    data = get("/view?" + q)
    import os; os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "wb") as f:
        f.write(data)
    print(f"ok {a.out} ({time.time()-t0:.1f}s)")

if __name__ == "__main__":
    main()
