#!/usr/bin/env python3
"""Normalizacion de texto SOLO para el TTS (los subtitulos usan el texto original).

normalize(text): numeros -> palabras, simbolos (% € $ & +), siglas deletreadas y
respeletreo fonetico (LEXICON) de palabras que Qwen3-TTS pronuncia mal.
CLI: python3 scripts/text_norm.py "texto"
"""
import json, re, sys
from pathlib import Path

# Diccionario personal (no se versiona): {"palabra": "como debe sonar"}. Ver pronunciacion.example.json.
USER_LEX = Path(__file__).resolve().parent.parent / "config/pronunciacion.json"

# Respeletreo general por perfil de modelo (clave en minusculas; se conserva la capitalizacion).
#  - 0.6B-Base: "error" a veces sale "erro"/"errer"/"eró"; "errór" lo devolvio bien 8/8 (vs 6/8 "error").
#  - 1.7B-Base: "error" correcto 12/12 -> sin respeletreo (perfil "none").
LEXICON = {
    "0.6b": {"error": "errór", "errores": "errórés"},
    "none": {},
}

_U = ["cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once",
      "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete", "dieciocho", "diecinueve", "veinte",
      "veintiuno", "veintidós", "veintitrés", "veinticuatro", "veinticinco", "veintiséis", "veintisiete",
      "veintiocho", "veintinueve"]
_D = {3: "treinta", 4: "cuarenta", 5: "cincuenta", 6: "sesenta", 7: "setenta", 8: "ochenta", 9: "noventa"}
_C = {1: "ciento", 2: "doscientos", 3: "trescientos", 4: "cuatrocientos", 5: "quinientos",
      6: "seiscientos", 7: "setecientos", 8: "ochocientos", 9: "novecientos"}


def num_es(n):
    n = int(n)
    if n < 0:
        return "menos " + num_es(-n)
    if n < 30:
        return _U[n]
    if n < 100:
        d, u = divmod(n, 10)
        return _D[d] + (f" y {_U[u]}" if u else "")
    if n == 100:
        return "cien"
    if n < 1000:
        c, r = divmod(n, 100)
        return _C[c] + (f" {num_es(r)}" if r else "")
    if n < 1_000_000:
        m, r = divmod(n, 1000)
        head = "mil" if m == 1 else f"{num_es(m)} mil"
        return head + (f" {num_es(r)}" if r else "")
    if n < 1_000_000_000:
        m, r = divmod(n, 1_000_000)
        head = "un millón" if m == 1 else f"{num_es(m)} millones"
        return head + (f" {num_es(r)}" if r else "")
    return " ".join(_U[int(c)] for c in str(n))


_SIGLAS = {"IA": "i a", "TTS": "te te ese", "USB": "u ese be", "TV": "te uve", "PC": "pe ce",
           "CPU": "ce pe u", "GPU": "ge pe u", "UE": "u e", "EEUU": "Estados Unidos", "ONG": "o ene ge",
           "DNI": "de ene i", "IVA": "iva", "SMS": "ese eme ese", "OK": "okey", "WiFi": "güifi", "Wifi": "güifi"}


def _num_token(m):
    s = m.group(0)
    if re.fullmatch(r"\d+[.,]\d+", s) and not re.fullmatch(r"\d{1,3}(\.\d{3})+", s):
        a, b = re.split(r"[.,]", s)
        return f"{num_es(a)} coma {' '.join(num_es(c) for c in b) if b.startswith('0') else num_es(b)}"
    return num_es(s.replace(".", ""))


def _load_lex(profile):
    lex = dict(LEXICON.get(profile, {}))
    if USER_LEX.exists():
        user = json.loads(USER_LEX.read_text(encoding="utf-8"))
        lex.update({k.lower(): v for k, v in user.items()})
    return lex


def _apply_lex(text, lex):
    for k in sorted(lex, key=len, reverse=True):
        def rep(m, v=lex[k]):
            w = m.group(0)
            if w.isupper() and len(w) > 1:
                return v.upper()
            return v[0].upper() + v[1:] if w[0].isupper() else v
        text = re.sub(rf"(?<![\w]){re.escape(k)}(?![\w])", rep, text, flags=re.I)
    return text


def normalize(text, profile="none"):
    t = text
    t = re.sub(r"(\d+(?:[.,]\d+)?)\s*%", lambda m: _num_token(re.match(r"[\d.,]+", m.group(1))) + " por ciento", t)
    t = re.sub(r"(\d+(?:[.,]\d+)?)\s*€", lambda m: _num_token(re.match(r"[\d.,]+", m.group(1))) + " euros", t)
    t = re.sub(r"€\s*(\d+(?:[.,]\d+)?)", lambda m: _num_token(re.match(r"[\d.,]+", m.group(1))) + " euros", t)
    t = re.sub(r"(\d+(?:[.,]\d+)?)\s*\$", lambda m: _num_token(re.match(r"[\d.,]+", m.group(1))) + " dólares", t)
    t = t.replace("&", " y ").replace("+", " más ")
    t = re.sub(r"\b(\d+)\s*[x×]\s*(\d+)\b", lambda m: f"{num_es(m.group(1))} por {num_es(m.group(2))}", t)
    t = re.sub(r"\d+(?:[.,]\d+)?", _num_token, t)
    for k, v in _SIGLAS.items():
        t = re.sub(rf"(?<!\w){k}(?!\w)", v, t)
    t = _apply_lex(t, _load_lex(profile))
    return re.sub(r"[ \t]+", " ", t).strip()


if __name__ == "__main__":
    print(normalize(" ".join(sys.argv[1:]) or sys.stdin.read(), profile=__import__("os").environ.get("TTS_LEX", "none")))
