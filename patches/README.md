# Repos externos (no se versionan; clonar en third_party/)

| Carpeta | Repo | Commit | Parche |
|---|---|---|---|
| ComfyUI | https://github.com/Comfy-Org/ComfyUI.git | f87f53146 | - |
| ComfyUI/custom_nodes/ComfyUI-GGUF | https://github.com/city96/ComfyUI-GGUF.git | 6ea2651 | - |
| SoulX-FlashHead | https://github.com/Soul-AILab/SoulX-FlashHead | 8ca0f75 | SoulX-FlashHead.patch (necesario en 6 GB) |
| MuseTalk (solo spikes) | https://github.com/TMElyralab/MuseTalk.git | 6996383 | MuseTalk.patch |

Tras `git checkout <commit>`: `git -C third_party/<carpeta> apply ../../patches/<parche>`.
Los pesos de los modelos se descargan aparte (ver setup.sh).
