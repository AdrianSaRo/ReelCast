---
name: reelcast
description: Instalar ReelCast, generar shorts verticales con presentadores virtuales, crear identidades (cara y voz) y resolver fallos. Usar cuando pidan un vídeo, un presentador nuevo, instalar el proyecto o algo falle al generarlo.
---

# ReelCast para agentes

Todos los comandos se ejecutan desde la raíz del repo.

## Reglas

- **Pregunta antes de instalar**: descarga decenas de GB (unos 65 GB en disco).
- **Elige la persona**: no puedes oír audio. Enseña caras y voces candidatas y deja que decida; no juzgues tú el
  acento ni la naturalidad.
- **Sin suplantaciones**: no clones la voz ni la cara de una persona real sin su permiso expreso, y no presentes los
  vídeos como reales.
- **Procesos largos** (instalar, generar): ejecútalos en segundo plano y guarda la salida en `work/`.
- **GPU de 6 GB**: un solo trabajo de GPU a la vez. Comprueba `nvidia-smi` antes; no mates procesos ajenos.
- El material del usuario (`work/`, `.env`, `config/pronunciacion.json`) no se sube a git.

## Instalar

1. Comprueba: `python3 scripts/doctor.py` (`--json` para leerlo por programa). Con salida 1 arregla lo marcado
   `[FALTA]` antes de seguir; `[PENDIENTE]` es lo que aún no está instalado.
2. `./setup.sh` (se puede relanzar; acepta `repos`, `envs` o `models` para una sola parte).
3. Verifica sin gastar GPU: `python3 scripts/make_short.py --manual examples/guion.json --dry-run`.

## Hacer un vídeo

1. Guion: copia `examples/guion.json` a `work/mi_guion.json` y adáptalo. Reglas que valida el programa:
   `scenes[0].text` igual a `hooks[0]`, sin emojis en el texto hablado. Escribe con tildes (salen tal cual en los
   subtítulos) y en `image_prompt` (en inglés) no pongas "his" ni "her".
2. Valida: `python3 scripts/script_gen.py --manual work/mi_guion.json`
3. Genera: `python3 scripts/make_short.py --manual work/mi_guion.json --identity ana --slug mi-video`
4. Resultado: `work/mi-video/short_A.mp4`, con `metadata.txt` al lado.

Unos 10 minutos para 25 s en una RTX 2060. La cara hablante es lo más lento (~22 s por segundo, máximo 12 s por vídeo).

Opciones útiles: `--variants A,B,C` (tres ganchos), `--no-face` (borrador rápido), `--only render` (una etapa),
`--force` (ignora la caché). Relanzar el mismo comando solo rehace lo que cambió.

Antes de entregar, saca fotogramas con `ffmpeg` y míralos: cara reconocible, manos y textos sin deformar, subtítulos
correctos. El audio debe revisarlo la persona.

## Crear una identidad

```bash
python3 scripts/new_identity.py candidates NOMBRE \
    --face "Spanish woman about 30 years old, curly red hair" \
    --voice "Mujer joven, voz suave y natural, acento castellano de España, ritmo ágil" \
    --pitch 170-225
# enseña work/identidades/NOMBRE/caras.png y voz_N.wav; espera la elección
python3 scripts/new_identity.py create NOMBRE --face 2 --voice 3
```

Lo aprendido creando las de ejemplo:

- Usa siempre `--pitch MIN-MAX` (Hz, orientativo: hombre 90-150, mujer 170-225). Se inventan 4 timbres por voz pedida,
  se descartan los de otro tono y las voces finales se leen con acento castellano. Si salen menos voces de las pedidas,
  o ninguna, cambia la descripción de `--voice` o ensancha `--pitch` (`--seed` solo cambia las caras).
- Necesita `.venv-accent` y sus modelos: `./setup.sh envs` y `./setup.sh models`.
- Pedir la voz en inglés suele colar acento inglés; pídela en español.
- Pocas candidatas y buenas: enseña 2 a 4, no diez.
- Si la voz gusta pero va lenta, acelera la referencia sin cambiar el tono:
  `ffmpeg -i voz.wav -af atempo=1.1 voz_rapida.wav`, y sustituye el `voz.wav` de la identidad.
- La ropa de las referencias se repite en todas las escenas. Por defecto, camiseta blanca.

Cada identidad es `config/identities/<nombre>/` (`identity.json`, `refs/`, `voz.wav`, `voz.txt`). `voz.txt` debe
decir exactamente lo que suena en `voz.wav`.

## Si algo falla

Empieza por `python3 scripts/doctor.py`.

| Síntoma | Qué mirar |
|---|---|
| ComfyUI no arranca | `work/comfyui.log` |
| Sin memoria en la GPU | `nvidia-smi`: otro proceso la ocupa. Cierra lo que sea tuyo o pide al usuario que lo cierre |
| La cara no se genera | necesita ~5 GB libres; `--no-face` para seguir sin ella |
| Una marca se pronuncia mal | `config/pronunciacion.json` (copia de `pronunciacion.example.json`) |
| Error al importar `libGL` | instalar `libgl1` |
