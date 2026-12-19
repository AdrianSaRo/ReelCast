# Cómo contribuir

Gracias por querer mejorar ReelCast. Vale cualquier aportación: un fallo, una mejora del pipeline o una identidad nueva.

## Antes de empezar

- Para un cambio grande, abre primero una issue y lo comentamos.
- Si algo falla, incluye en la issue la salida de `python3 scripts/doctor.py`, el comando que lanzaste y el error.

## Flujo

1. Haz un fork y crea una rama desde `main`.
2. Haz commits pequeños, con mensaje `tipo: qué cambia` (`feat`, `fix`, `docs`, `test`, `ci`).
3. Pasa los tests. No necesitan GPU ni modelos, solo `pysubs2`:
   ```bash
   python3 -m unittest discover -s tests
   ```
4. Si el cambio se nota al usar el proyecto, apúntalo en [CHANGELOG.md](CHANGELOG.md), en "Sin publicar".
5. Abre una pull request contra `main`. Se fusiona cuando los tests pasan y la revisa quien mantiene el repo.

Si tocas la generación de imagen, voz o vídeo, prueba a generar uno y cuenta en la PR qué GPU usaste.

## Identidades nuevas

- La cara y la voz tienen que ser generadas. **No se aceptan personas reales**, ni su cara ni una voz clonada.
- Los pasos están en el [README](README.md#crear-una-identidad).

## Qué no subir

Claves (`.env`), modelos, vídeos generados ni nada de `work/`.

Al contribuir aceptas que tu aportación se publique bajo la licencia [MIT](LICENSE).
