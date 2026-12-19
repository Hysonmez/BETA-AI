import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

fontDir = Path(__file__).resolve().parent / "font"
fontFiles = ("BarlowSemiCondensed-SemiBold.ttf", "BarlowSemiCondensed-Bold.ttf")
plateMm = (520.0, 110.0)
bandMm, borderMm, capMm, marginMm, gapMm = 40.0, 2.5, 76.0, 9.0, 26.0
trLetters = "ABCDEFGHIJKLMNOPRSTUVYZ"
layouts = (((1, 4), 0.06), ((1, 5), 0.06), ((2, 3), 0.36), ((2, 4), 0.20), ((3, 2), 0.20), ((3, 3), 0.12))
groupRe = re.compile(r"^(\d{2})([A-Z]{1,3})(\d{2,5})$")
fontCache = {}


def randomPlate(rng):
    letters, digits = layouts[rng.choice(len(layouts), p=[w for _, w in layouts])][0]
    return (f"{rng.integers(1, 82):02d}" + "".join(rng.choice(list(trLetters), letters))
            + "".join(str(d) for d in rng.integers(0, 10, digits)))


def groups(text):
    found = groupRe.match(text.replace(" ", "").upper())
    if not found: raise ValueError(f"{text}: 'NN L NNNN' biçiminde plaka bekleniyordu")
    return found.groups()


def capFont(name, capPx):
    key = (name, round(capPx))
    if key not in fontCache:
        probe = ImageFont.truetype(str(fontDir / name), 400)
        box = probe.getbbox("H")
        fontCache[key] = ImageFont.truetype(str(fontDir / name), max(8, round(400 * capPx / (box[3] - box[1]))))
    return fontCache[key]


def renderPlate(text, scale=2.0, fontName=fontFiles[0], paper=(246, 246, 242), ink=(18, 18, 20), band=(0, 60, 160)):
    width, height = round(plateMm[0] * scale), round(plateMm[1] * scale)
    image = Image.new("RGB", (width, height), ink)
    draw = ImageDraw.Draw(image)
    border, radius = borderMm * scale, 7.0 * scale
    draw.rounded_rectangle([border, border, width - border - 1, height - border - 1], radius=radius, fill=paper)
    draw.rounded_rectangle([border, border, bandMm * scale, height - border - 1], radius=radius, fill=band)
    draw.rectangle([bandMm * scale - radius, border, bandMm * scale, height - border - 1], fill=band)
    small = capFont(fontFiles[1], 17.0 * scale)
    draw.text((bandMm * scale / 2 + border / 2, height - border - 9.0 * scale), "TR", font=small, fill=(250, 250, 250), anchor="ms")
    font = capFont(fontName, capMm * scale)
    parts = groups(text)
    widths = [draw.textlength(p, font=font) for p in parts]
    room = width - (bandMm + marginMm * 2) * scale - border
    gap = min(gapMm * scale, max(6.0 * scale, (room - sum(widths)) / 2))
    squeeze = min(1.0, room / (sum(widths) + 2 * gap))
    layer = Image.new("L", (round(sum(widths) + 2 * gap) + 4, height), 0)
    pen, x = ImageDraw.Draw(layer), 2.0
    for part, w in zip(parts, widths):
        pen.text((x, height / 2 + capMm * scale / 2), part, font=font, fill=255, anchor="ls")
        x += w + gap
    if squeeze < 1.0: layer = layer.resize((max(1, round(layer.width * squeeze)), height), Image.LANCZOS)
    left = round((bandMm + marginMm) * scale + (room - layer.width) / 2)
    image.paste(Image.new("RGB", layer.size, ink), (left, 0), layer)
    return np.asarray(image)[:, :, ::-1].copy()
