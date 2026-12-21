# Changelog

Formato basado en [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/) y versiones [SemVer](https://semver.org/lang/es/).

## [Sin publicar]

### Añadido

- Cartel final de marca al terminar el vídeo (clave `endcard` del guion). Sale por defecto con `yumeee.es` durante 2,5 s; se personaliza con `{web, segundos}` y se quita con `false`.

## [0.1.0] - 2026-12-19

Primera versión pública.

### Añadido

- Shorts verticales 1080x1920 en español a partir de un guion (escrito a mano o generado con Gemini): imágenes, voz, cara hablante, subtítulos, música y montaje en local.
- Dos presentadores incluidos, Ana y Hugo, generados desde cero, y `new_identity.py` para crear los tuyos.
- Instalación con `setup.sh` y revisión del equipo con `doctor.py`.
- Diccionario de pronunciación propio (`config/pronunciacion.json`).
- Skill y `AGENTS.md` para usarlo con un agente de código.
- Tests sin GPU y CI en GitHub Actions.

### Requisitos

- GPU NVIDIA con 6 GB de VRAM (probado en una RTX 2060) y unos 55 GB de disco.

[Sin publicar]: https://github.com/AdrianSaRo/ReelCast/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/AdrianSaRo/ReelCast/releases/tag/v0.1.0
