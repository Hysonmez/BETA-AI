"""Generate labeled inspection fixtures and evaluate a separate synthetic split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "src"))

from youthx.camera import PREVIEW_HEIGHT, PREVIEW_WIDTH
from evaluate_inspection import evaluate
from youthx.references import Photo, save_photo


def scene(seed, fabric=True, mark=None):
    rng = np.random.default_rng(seed)
    height, width = PREVIEW_HEIGHT, PREVIEW_WIDTH
    yy, xx = np.indices((height, width))
    light = rng.uniform(0.49, 0.68)
    drift = 0.025 * (xx / width + yy / height - 1)
    if fabric:
        weave = (0.040 * np.sin(xx * rng.uniform(1.1, 1.6)) +
                 0.031 * np.sin(yy * rng.uniform(1.2, 1.65)) +
                 rng.normal(0, 0.005, size=xx.shape))
        base = light + drift + weave
        image = np.stack((base + 0.022, base, base - 0.018), axis=2)
        image[:, :33] *= 0.29
        image[:, 288:] *= 0.26
    else:
        base = light + drift + rng.normal(0, 0.002, size=xx.shape)
        pole = (xx > 34) & (xx < 73) & (yy > 10) & (yy < 158)
        base[pole] -= 0.17
        image = np.stack((base * 0.91, base, base * 1.10), axis=2)

    box = None
    if mark is not None:
        center_x = rng.integers(119, 216)
        center_y = rng.integers(54, 127)
        x, y = xx - center_x, yy - center_y
        if mark == "oil":
            ellipse = (x / 18) ** 2 + (y / 13) ** 2
            strength = np.exp(-ellipse)
            image += strength[..., None] * np.array([-0.11, -0.19, -0.25])
            mask = ellipse < 1.3
        elif mark == "discoloration":
            ellipse = (x / 16) ** 2 + (y / 12) ** 2
            strength = np.exp(-ellipse)
            image += strength[..., None] * np.array([0.21, -0.065, -0.085])
            mask = ellipse < 1.2
        elif mark == "scratch":
            mask = (np.abs(x) < 3) & (np.abs(y) < 31)
            image[mask] -= 0.32
        elif mark == "hole":
            mask = (x / 10) ** 2 + (y / 8) ** 2 < 1
            image[mask] = (0.065, 0.062, 0.055)
        elif mark == "texture":
            mask = (np.abs(x) < 19) & (np.abs(y) < 14)
            image[mask] -= weave[mask, None]
        else:
            raise ValueError(mark)
        rows, cols = np.where(mask)
        box = int(cols.min()), int(rows.min()), int(cols.max() + 1), int(rows.max() + 1)

    return np.clip(image * 255, 0, 255).astype(np.uint8), box


def fixtures(base, count):
    cases = [(True, None), (False, None)] + [(True, kind) for kind in ("oil", "scratch", "hole", "discoloration", "texture")]
    for offset in range(count):
        for index, (fabric, kind) in enumerate(cases):
            seed = base + offset * 100 + index
            pixels, box = scene(seed, fabric, kind)
            label = kind or ("fabric" if fabric else "background")
            yield Photo(pixels, label, f"synthetic-{seed:06d}", box, "synthetic")


def create_gallery(output, photos, results):
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default()
    width, tile_h = 320, 219
    canvas = Image.new("RGB", (width * 4, tile_h * 2), "#17212a")
    draw = ImageDraw.Draw(canvas)
    for index, (photo, result) in enumerate(zip(photos[:7], results[:7])):
        x, y = index % 4 * width, index // 4 * tile_h
        canvas.paste(Image.fromarray(photo.pixels), (x, y))
        for left, top, right, bottom in result["boxes"]:
            draw.rectangle((x + left, y + top, x + right, y + bottom), outline="#ff634f", width=2)
        draw.text((x + 8, y + 186), f"Synthetic sample: {photo.label}", fill="#f2f6fa", font=font)
        draw.text((x + 8, y + 201), f"Surface: {result['surface']} | Match: {result['predicted_type'] or 'none'}",
                  fill="#cbd6df", font=font)
    canvas.save(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=TEAM / "runs" / "synthetic-inspection")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    learning = list(fixtures(100, 4))
    testing = list(fixtures(1000, 4))
    for split, photos in (("references", learning), ("test", testing)):
        for photo in photos:
            save_photo(args.output / split, photo)
    report = evaluate(learning, testing)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    create_gallery(args.output / "preview.png", testing, report["cases"])
    print(json.dumps({key: value for key, value in report.items() if key != "cases"}, indent=2))


if __name__ == "__main__":
    main()
