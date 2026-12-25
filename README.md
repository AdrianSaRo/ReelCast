<p align="center">
  <img src="docs/media/banner.png" alt="ReelCast: tu reparto de presentadores virtuales para shorts" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/idioma-espa%C3%B1ol-FFD11E?style=flat-square&labelColor=101014" alt="Idioma: español">
  <img src="https://img.shields.io/badge/GPU-NVIDIA%206%20GB-FFD11E?style=flat-square&labelColor=101014" alt="GPU NVIDIA de 6 GB">
  <img src="https://img.shields.io/badge/c%C3%B3digo-MIT-FFD11E?style=flat-square&labelColor=101014" alt="Código MIT">
</p>

<p align="center">
  Cuéntale a tu agente de qué va el vídeo y elige quién lo presenta. ReelCast genera el short vertical<br>
  con su cara, su voz, música y subtítulos. <b>El vídeo se genera en tu propio equipo.</b>
</p>

<p align="center">
  <a href="#pídeselo-a-tu-agente">Con tu agente</a> ·
  <a href="#instalación-a-mano">A mano</a> ·
  <a href="#crear-una-identidad">Crea tu presentador</a> ·
  <a href="#licencias">Licencias</a>
</p>

## Un guion, dos presentadores

<p align="center">
  <img src="docs/media/demo.gif" alt="El mismo guion presentado por Ana y por Hugo" width="600">
</p>

<p align="center">
  Con sonido: <a href="docs/media/demo_ana.mp4">▶ Ana</a> · <a href="docs/media/demo_hugo.mp4">▶ Hugo</a>
</p>

## Pídeselo a tu agente

ReelCast está pensado para usarse con Claude Code u otro agente de código: tú decides, el agente ejecuta.

```bash
git clone https://github.com/AdrianSaRo/ReelCast.git
cd ReelCast
claude   # o tu agente
```

Y le pides las cosas tal cual:

| Le dices | El agente |
|---|---|
| *"Instala ReelCast"* | comprueba tu equipo, te pide permiso para las descargas e instala |
| *"Hazme un short sobre el café de especialidad, con Hugo"* | escribe el guion, lo valida, genera el vídeo y revisa fotogramas |
| *"Crea una presentadora de unos 30 años, pelirroja"* | genera caras y voces candidatas y espera a que elijas |
| *"La voz pronuncia mal el nombre de la marca"* | lo corrige en tu diccionario de pronunciación |

No tienes que aprenderte los comandos: el repo incluye una
[skill](.claude/skills/reelcast/SKILL.md) con los pasos, las reglas y los fallos conocidos ([AGENTS.md](AGENTS.md)
para otros agentes). Lo que se juzga de oído sigue siendo cosa tuya: escucha las voces y el vídeo final.

## El reparto

| | Ana | Hugo | ¿Tú? |
|:---:|:---:|:---:|:---:|
| | <img src="config/identities/ana/refs/ref_smile.png" width="180" alt="Ana"> | <img src="config/identities/hugo/refs/ref_smile.png" width="180" alt="Hugo"> | <a href="#crear-una-identidad"><img src="docs/media/logo.png" width="90" alt="Crea la tuya"></a> |
| Uso | por defecto | `--identity hugo` | [crea la tuya](#crear-una-identidad) |

Cada presentador es una carpeta con sus caras de referencia y su voz. Son sintéticos: no son personas reales.

## Cómo funciona

```mermaid
flowchart LR
    G[📝 Guion] --> I[🖼️ Imágenes<br>FLUX.2 klein]
    G --> V[🎙️ Voz<br>Qwen3-TTS]
    ID([🎭 Identidad]) -.-> I
    ID -.-> V
    I --> C[🗣️ Cara hablante<br>FlashHead]
    V --> C
    V --> S[💬 Subtítulos<br>Whisper]
    I --> R[🎬 Montaje]
    C --> R
    V --> R
    S --> R
    R --> O([📱 Short 9:16])
    style ID fill:#FFD11E,stroke:#101014,color:#101014
    style O fill:#FFD11E,stroke:#101014,color:#101014
```

## Requisitos

- Linux (probado en Ubuntu) y GPU NVIDIA con 6 GB de VRAM (probado en una RTX 2060).
- Unos 65 GB de disco libre.
- `git`, `curl`, `ffmpeg`, `libgl1` y [`uv`](https://docs.astral.sh/uv/).

## Instalación a mano

Si prefieres hacerlo sin agente:

```bash
./setup.sh
```

Clona los repos externos, crea los entornos de Python y descarga los modelos. Si se corta, vuelve a lanzarlo.
Antes (y después), `python3 scripts/doctor.py` comprueba tu equipo y lo que falta, sin instalar nada.

## Uso a mano

```bash
python3 scripts/make_short.py --manual examples/guion.json                      # identidad por defecto
python3 scripts/make_short.py --manual examples/guion.json --identity hugo      # otra identidad
```

El resultado queda en `work/<nombre>/short_A.mp4`. Un vídeo de unos 25 s tarda alrededor de 10 minutos en una RTX 2060.

Para escribir el guion, copia `examples/guion.json`, o pon `GEMINI_API_KEY` en `.env` y usa `--topic "tema"`.
En las descripciones de imagen (`image_prompt`) evita "his" o "her": así el guion sirve para cualquier identidad.

## Pronunciación

Si la voz pronuncia mal una marca o un nombre, copia `config/pronunciacion.example.json` a
`config/pronunciacion.json` y añade cómo debe sonar. Solo afecta al audio; los subtítulos muestran el texto original.
El archivo es tuyo y git lo ignora.

## Crear una identidad

```bash
python3 scripts/new_identity.py candidates lucia \
    --face "Spanish woman about 30 years old, curly red hair" \
    --voice "Mujer adulta, voz suave y natural, acento castellano de España" \
    --pitch 170-225
```

`--pitch` es el tono de la voz en Hz, orientativo: hombre 90-150, mujer 170-225. Primero se inventan varios
timbres y se descartan los que quedan fuera de ese rango; luego cada voz se vuelve a leer con acento castellano
(con `./setup.sh envs` y `./setup.sh models` ya hechos).

Mira `work/identidades/lucia/`, elige cara y voz, y créala:

```bash
python3 scripts/new_identity.py create lucia --face 2 --voice 3
```

Consejos: genera varias tandas (`--seed 200`) y escucha antes de elegir. Si salen pocas voces, cambia la
descripción de `--voice` o ensancha `--pitch`.

Para compartir una identidad, envía un pull request con su carpeta `config/identities/<nombre>/`.

## Uso responsable

- Usa solo caras y voces sintéticas, o de personas que te hayan dado permiso expreso.
- No suplantes a nadie ni presentes el contenido como real.
- Indica que el vídeo está generado con IA. `metadata.txt` añade "Voz generada por IA"; respeta también las
  normas de cada plataforma.

## Licencias

El código de este repo es [MIT](LICENSE). Los modelos y programas que descarga `setup.sh` tienen las suyas, y
debes cumplirlas. Resumen informativo, no asesoramiento legal:

| Componente | Para qué | Licencia |
|---|---|---|
| FLUX.2 klein 4B | imágenes | Apache 2.0, con política de uso de Black Forest Labs |
| Qwen3-4B | codificador de texto | Apache 2.0 |
| Qwen3-TTS | voz | Apache 2.0 |
| SoulX-FlashHead | cara hablante | Apache 2.0; su VAE (LTX) es Open RAIL-M, con restricciones de uso |
| wav2vec2-base-960h | cara hablante | Apache 2.0 |
| Chatterbox Multilingual | voz castellana al crear identidades | MIT |
| wav2vec2-lv-60-espeak-cv-ft | comprobar la pronunciación al crear identidades | Apache 2.0 |
| ComfyUI | ejecuta FLUX (programa aparte) | GPL-3.0 |
| GFPGAN v1.4 | retoque de dientes | Apache 2.0, pero su LICENSE incluye componentes de uso **no comercial** (StyleGAN2 de NVIDIA, DFDNet). Se desactiva con `--no-enhance` |
| YuNet / SFace | comprobar parecido (opcional) | MIT / Apache 2.0 |

La música de `assets/music/` se genera con `scripts/gen_music.py` y es CC0.

