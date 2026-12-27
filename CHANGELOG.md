# Changelog

Formato basado en [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/) y versiones [SemVer](https://semver.org/lang/es/).

## [Sin publicar]

### Cambiado

- `new_identity.py candidates` genera voces con acento castellano: inventa timbres, filtra por tono (`--pitch`) y los
  vuelve a leer con Chatterbox es-ES, quedándose con las tomas que pronuncian bien las zetas. Necesita el entorno
  `.venv-accent` (`./setup.sh envs`) y sus modelos (`./setup.sh models`); el disco total pasa a unos 65 GB.
- Voz nueva de Hugo, con acento castellano. La demo del README ya la lleva.

### Corregido

- Al cambiar la voz de un vídeo ya generado, los subtítulos se quedaban con los tiempos de la voz anterior.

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
