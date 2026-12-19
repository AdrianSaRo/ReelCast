"""Carga minima de .env (stdlib). Uso: `import envload; envload.load()`.

Formato: KEY=VALUE por linea; '#' comenta; admite comillas simples/dobles y 'export KEY=...'.
Las variables YA definidas en el entorno tienen prioridad (no se sobrescriben).
Busca <raiz del proyecto>/.env.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(path=None):
    p = Path(path) if path else ROOT / ".env"
    if not p.is_file():
        return {}
    loaded = {}
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        elif " #" in v:                      # comentario al final de linea (sin comillas)
            v = v.split(" #", 1)[0].rstrip()
        if k and v and k not in os.environ:  # vacio = "sin definir"
            os.environ[k] = v
            loaded[k] = v
    return loaded
