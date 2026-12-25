#!/usr/bin/env bash
# Instala entornos, repos externos y modelos. Se puede relanzar: salta lo que ya esta hecho.
# Uso: ./setup.sh [repos|envs|models|all]   (def.: all)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

need() { command -v "$1" >/dev/null || { echo "Falta '$1'. $2" >&2; exit 1; }; }
need git "sudo apt install git"
need curl "sudo apt install curl"
need ffmpeg "sudo apt install ffmpeg"
need uv "https://docs.astral.sh/uv/getting-started/installation/"

clone() { # carpeta url commit [parche]
  if [ ! -d "$1/.git" ]; then
    git clone "$2" "$1"
    git -C "$1" checkout -q "$3"
  fi
  if [ -n "${4:-}" ] && ! git -C "$1" apply -R --check "$PWD/$4" 2>/dev/null; then
    git -C "$1" apply "$PWD/$4"
  fi
}

repos() {
  mkdir -p third_party
  clone third_party/ComfyUI https://github.com/Comfy-Org/ComfyUI.git f87f53146
  clone third_party/ComfyUI/custom_nodes/ComfyUI-GGUF https://github.com/city96/ComfyUI-GGUF.git 6ea2651
  clone third_party/SoulX-FlashHead https://github.com/Soul-AILab/SoulX-FlashHead 8ca0f75 patches/SoulX-FlashHead.patch
}

venv() { # nombre python [indice_torch]
  local d=".venv-$1"; [ "$1" = tts ] && d=.venv
  echo "== entorno $d"
  [ -x "$d/bin/python" ] || uv venv -q --python "$2" "$d"
  # requirements/*.txt son listas completas y fijadas, por eso --no-deps
  uv pip install -q --python "$d/bin/python" --no-deps --index-strategy unsafe-best-match \
    ${3:+--extra-index-url "https://download.pytorch.org/whl/$3"} -r "requirements/$1.txt"
}

envs() {
  venv tts 3.12 cu128
  venv comfyui 3.12 cu130
  venv pipeline 3.12
  venv flashhead 3.10 cu128
  venv enhance 3.10 cu128
  venv identity 3.12
  venv accent 3.12 cu124
  # parches para basicsr/gfpgan con torchvision y torch actuales
  local sp=.venv-enhance/lib/python3.10/site-packages
  sed -i 's/torchvision\.transforms\.functional_tensor/torchvision.transforms.functional/' "$sp/basicsr/data/degradations.py"
  sed -i 's/self\.final_linear(feat\.view(/self.final_linear(feat.reshape(/' "$sp/gfpgan/archs/gfpganv1_clean_arch.py"
}

get() { # destino url
  [ -s "$1" ] && return 0
  echo "== descargando $(basename "$1")"
  mkdir -p "$(dirname "$1")"
  curl -fL --retry 3 -C - -o "$1.part" "$2"
  mv "$1.part" "$1"
}

models() {
  local C=third_party/ComfyUI/models E=assets/models/enhance HF=https://huggingface.co
  get $C/unet/flux-2-klein-4b-Q4_K_M.gguf $HF/unsloth/FLUX.2-klein-4B-GGUF/resolve/main/flux-2-klein-4b-Q4_K_M.gguf
  get $C/text_encoders/Qwen3-4B-Q4_K_M.gguf $HF/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf
  get $C/vae/flux2-vae.safetensors $HF/Comfy-Org/vae-text-encorder-for-flux-klein-4b/resolve/main/split_files/vae/flux2-vae.safetensors
  get $E/GFPGANv1.4.pth https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth
  get $E/detection_Resnet50_Final.pth https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth
  get $E/parsing_parsenet.pth https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth
  get $E/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
  echo "== modelos de HuggingFace (voz, cara hablante, subtitulos)"
  .venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download as get
fh = "third_party/SoulX-FlashHead/models/"
get("Soul-AILab/SoulX-FlashHead-1_3B", local_dir=fh + "SoulX-FlashHead-1_3B",
    allow_patterns=["*.json", "*.md", "LICENSE*", "Model_Lite/*", "VAE_LTX/*"])
get("facebook/wav2vec2-base-960h", local_dir=fh + "wav2vec2-base-960h",
    allow_patterns=["*.json", "*.md", "model.safetensors"])
for repo in ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
             "Systran/faster-whisper-large-v3"):
    get(repo)
# voz castellana (new_identity.py): solo los archivos que usa voice_accent.py
get("ResembleAI/chatterbox", allow_patterns=["ve.pt", "conds.pt"])
get("ResembleAI/Chatterbox-Multilingual-es-es",
    allow_patterns=["t3_es_es.safetensors", "s3gen_v3.pt", "grapheme_mtl_merged_expanded_v1.json"])
get("facebook/wav2vec2-lv-60-espeak-cv-ft", allow_patterns=["vocab.json", "config.json", "pytorch_model.bin"])
PY
}

case "${1:-all}" in
  repos) repos ;;
  envs) envs ;;
  models) models ;;
  all) repos; envs; models; [ -f .env ] || cp .env.example .env; echo "Listo. Prueba: python3 scripts/make_short.py --manual examples/guion.json" ;;
  *) echo "uso: $0 [repos|envs|models|all]" >&2; exit 2 ;;
esac
