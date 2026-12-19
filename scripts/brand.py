#!/usr/bin/env python3
"""Genera la cabecera y el logo de ReelCast a partir de las identidades. Uso: .venv-comfyui/bin/python scripts/brand.py"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs/media"
INK, YELLOW, WHITE, GREY = (16, 16, 20), (255, 209, 30), (255, 255, 255), (170, 170, 182)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"   # la misma de los subtitulos


def font(size):
    return ImageFont.truetype(FONT, size)


def rounded(img, radius):
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, img.width - 1, img.height - 1), radius, fill=255)
    img = img.convert("RGBA")
    img.putalpha(mask)
    return img


def mark(size):
    """Logo: un movil vertical amarillo con un triangulo de reproducir."""
    s = size * 4
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((s * .22, s * .03, s * .78, s * .97), s * .13, fill=YELLOW)
    d.polygon([(s * .40, s * .34), (s * .40, s * .66), (s * .66, s * .50)], fill=INK)
    return im.resize((size, size), Image.LANCZOS)


def card(path, name, w=250, h=420):
    im = Image.open(path).convert("RGB")
    k = max(w / im.width, h / im.height)
    im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    x, y = (im.width - w) // 2, (im.height - h) // 2
    im = im.crop((x, y, x + w, y + h))
    d = ImageDraw.Draw(im)
    d.text((w / 2, h - 42), name, font=font(34), fill=YELLOW, anchor="mm", stroke_width=4, stroke_fill=(0, 0, 0))
    return rounded(im, 28)


def banner():
    im = Image.new("RGBA", (1280, 640), INK)
    d = ImageDraw.Draw(im)
    for path, name, x, y, angle in ((ROOT / "config/identities/ana/refs/ref_front.png", "ANA", 720, 90, 4),
                                    (ROOT / "config/identities/hugo/refs/ref_front.png", "HUGO", 980, 120, -4)):
        c = card(path, name).rotate(angle, expand=True, resample=Image.BICUBIC)
        im.alpha_composite(c, (x, y))
    im.alpha_composite(mark(112), (50, 64))
    d.text((74, 300), "Reel", font=font(112), fill=WHITE, anchor="ls")
    d.text((74 + d.textlength("Reel", font=font(112)), 300), "Cast", font=font(112), fill=YELLOW, anchor="ls")
    d.text((78, 372), "Tu reparto de presentadores", font=font(36), fill=WHITE, anchor="ls")
    d.text((78, 420), "virtuales para shorts", font=font(36), fill=WHITE, anchor="ls")
    x = 78
    for label in ("EN ESPAÑOL", "EN TU GPU", "CÓDIGO ABIERTO"):
        w = d.textlength(label, font=font(20))
        d.rounded_rectangle((x, 478, x + w + 30, 520), 21, outline=YELLOW, width=2)
        d.text((x + 15, 499), label, font=font(20), fill=YELLOW, anchor="lm")
        x += w + 44
    d.text((78, 570), "Las personas de la imagen no existen.", font=font(18), fill=GREY, anchor="ls")
    im.convert("RGB").save(OUT / "banner.png", optimize=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    banner()
    mark(256).save(OUT / "logo.png")
    print("ok", OUT)
