import argparse
import csv
import math
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plaka import capFont, fontFiles, plateMm, randomPlate, renderPlate

frameW, frameH, hfovDeg = 1280, 720, 46.8
focal = frameW / 2 / math.tan(math.radians(hfovDeg / 2))
bodyColors = ((235, 235, 235), (200, 200, 198), (150, 152, 155), (95, 97, 100), (38, 38, 40), (120, 55, 30), (40, 35, 150), (60, 30, 95), (170, 190, 205), (90, 110, 70))
signWords = ("OTOPARK", "GİRİŞ", "ÇIKIŞ", "DUR", "YAVAŞ", "SERVİS", "B BLOK", "PERON 12", "A 104", "KAPI 3", "YAYA GEÇİDİ", "OKUL", "30", "ATÖLYE 2", "DEPO 07")
signColors = (((245, 245, 245), (20, 20, 20)), ((30, 200, 235), (15, 15, 15)), ((160, 70, 20), (245, 245, 245)), ((60, 130, 40), (245, 245, 245)), ((40, 40, 200), (245, 245, 245)))
conditionFields = ("goruntu", "sira", "plaka", "genislik_px", "mesafe_m", "yaw_derece", "pitch_derece", "roll_derece", "bulaniklik_sigma", "hareket_px",
                   "isik_kazanci", "gurultu_sigma", "jpeg_kalite", "golge", "yazi_tipi")


def noiseTexture(rng, height, width, cells):
    total = np.zeros((height, width), np.float32)
    for cell, weight in cells:
        coarse = rng.standard_normal((max(2, height // cell + 2), max(2, width // cell + 2))).astype(np.float32)
        total += weight * cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
    return total


def background(rng):
    base = rng.uniform(72, 168)
    tint = np.array([rng.uniform(-6, 6), rng.uniform(-3, 3), rng.uniform(-6, 6)], np.float32)
    texture = noiseTexture(rng, frameH, frameW, ((1, 5.5), (4, 4.0), (24, 6.0), (140, rng.uniform(4, 14))))
    scene = np.clip(base + tint[None, None, :] + texture[:, :, None], 0, 255)
    for _ in range(rng.integers(0, 4)):
        patch = np.zeros((frameH, frameW), np.float32)
        points = rng.uniform((0, 0), (frameW, frameH), (rng.integers(3, 6), 2)).astype(np.int32)
        cv2.fillPoly(patch, [points], 1.0)
        patch = cv2.GaussianBlur(patch, (0, 0), rng.uniform(8, 40))
        scene += patch[:, :, None] * np.array(rng.choice(((-28, -8, -30), (18, 14, 10), (-20, -20, -20), (-35, 5, -30))), np.float32)
    for _ in range(rng.integers(0, 6)):
        x, slant, thick = rng.uniform(0, frameW), rng.uniform(-0.9, 0.9), rng.uniform(5, 16)
        y1, y2 = sorted(rng.uniform(0, frameH, 2))
        colour = (215, 215, 215) if rng.random() < 0.75 else (60, 190, 225)
        points = np.array([[x + slant * y1, y1], [x + slant * y1 + thick, y1], [x + slant * y2 + thick * 1.5, y2], [x + slant * y2, y2]], np.int32)
        layer = np.zeros((frameH, frameW), np.float32)
        cv2.fillPoly(layer, [points], rng.uniform(0.45, 0.9))
        layer = cv2.GaussianBlur(layer, (0, 0), 1.2)[:, :, None]
        scene = scene * (1 - layer) + np.array(colour, np.float32) * layer
    if rng.random() < 0.3:
        horizon = int(rng.uniform(0.12, 0.3) * frameH)
        sky = np.linspace(rng.uniform(170, 235), rng.uniform(140, 200), horizon, dtype=np.float32)[:, None, None] + np.array([12, 2, -10], np.float32)
        scene[:horizon] = sky
        x = 0
        while x < frameW:
            w, h = int(rng.uniform(60, 240)), int(rng.uniform(0.3, 1.0) * horizon)
            if rng.random() < 0.7: scene[horizon - h:horizon, x:x + w] = rng.uniform(55, 150) + rng.uniform(-10, 10, 3)
            x += w + int(rng.uniform(0, 80))
    return np.clip(scene, 0, 255).astype(np.uint8)


def shade(colour, factor):
    return tuple(int(np.clip(c * factor, 0, 255)) for c in colour)


def vehicleSprite(rng, plate):
    carW, carH = int(rng.uniform(1620, 1900)), int(rng.uniform(1240, 1520))
    pad = 60
    width, height = carW + 2 * pad, carH + 2 * pad + 120
    colour = bodyColors[rng.integers(len(bodyColors))]
    sprite = np.zeros((height, width, 3), np.uint8)
    alpha = np.zeros((height, width), np.uint8)
    roof, shoulder = rng.uniform(0.70, 0.82), rng.uniform(0.40, 0.48)
    left, right, top, bottom = pad, pad + carW, pad, pad + carH
    inset = carW * (1 - roof) / 2
    outline = np.array([[left + inset, top], [right - inset, top], [right, top + carH * shoulder], [right, bottom - 60], [right - 50, bottom],
                        [left + 50, bottom], [left, bottom - 60], [left, top + carH * shoulder]], np.int32)
    cv2.fillPoly(alpha, [outline], 255)
    for y in range(top, bottom):
        t = (y - top) / carH
        sprite[y, :] = shade(colour, 1.12 - 0.34 * t + 0.10 * math.sin(t * 9.0))
    glass = np.array([[left + inset + 70, top + 55], [right - inset - 70, top + 55], [right - 95, top + carH * shoulder - 25], [left + 95, top + carH * shoulder - 25]], np.int32)
    cv2.fillPoly(sprite, [glass], shade((70, 55, 45), rng.uniform(0.5, 1.3)))
    cv2.line(sprite, tuple(glass[0] + (40, 20)), tuple(glass[2] - (220, 30)), shade((150, 140, 130), rng.uniform(0.6, 1.2)), int(rng.uniform(20, 70)))
    lampY, lampH, lampW = int(top + carH * shoulder + rng.uniform(10, 70)), int(rng.uniform(110, 190)), int(rng.uniform(230, 420))
    for x in (left + 25, right - 25 - lampW):
        cv2.rectangle(sprite, (x, lampY), (x + lampW, lampY + lampH), (35, 30, int(rng.uniform(150, 215))), -1)
        cv2.rectangle(sprite, (x + lampW // 3, lampY + lampH // 3), (x + 2 * lampW // 3, lampY + 2 * lampH // 3), (215, 220, 235), -1)
    bumperY = int(top + carH * rng.uniform(0.70, 0.76))
    bumper = shade(colour, rng.uniform(0.72, 0.9)) if rng.random() < 0.65 else (38, 38, 38)
    cv2.rectangle(sprite, (left, bumperY), (right, bottom), bumper, -1)
    cv2.rectangle(sprite, (left + 60, bottom - 95), (right - 60, bottom), (28, 28, 28), -1)
    for y in (int(top + carH * shoulder), bumperY): cv2.line(sprite, (left + 10, y), (right - 10, y), shade(colour, 0.55), 5)
    wheelW, wheelH = int(rng.uniform(190, 250)), 120
    for x in (left + 70, right - 70 - wheelW):
        cv2.rectangle(sprite, (x, bottom - 10), (x + wheelW, bottom + wheelH), (22, 22, 22), -1)
        cv2.rectangle(alpha, (x, bottom - 10), (x + wheelW, bottom + wheelH), 255, -1)
    onBumper = rng.random() < 0.45
    plateW, plateH = round(plateMm[0]), round(plateMm[1])
    centerX = (left + right) // 2 + int(rng.uniform(-25, 25))
    centerY = int(bumperY + (bottom - 95 - bumperY) * 0.5) if onBumper else int(top + carH * rng.uniform(0.565, 0.635))
    x0, y0 = centerX - plateW // 2, centerY - plateH // 2
    frame = int(rng.uniform(8, 26))
    cv2.rectangle(sprite, (x0 - frame, y0 - frame), (x0 + plateW + frame, y0 + plateH + frame), shade((34, 34, 34), rng.uniform(0.6, 1.4)), -1)
    if plate is not None: sprite[y0:y0 + plateH, x0:x0 + plateW] = cv2.resize(plate, (plateW, plateH), interpolation=cv2.INTER_AREA)
    grain = noiseTexture(rng, height, width, ((2, 3.0), (60, 5.0)))
    sprite = np.clip(sprite.astype(np.float32) + grain[:, :, None], 0, 255).astype(np.uint8)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 2.0)
    return sprite, alpha, np.array([[x0, y0], [x0 + plateW, y0], [x0 + plateW, y0 + plateH], [x0, y0 + plateH]], np.float32)


def signSprite(rng):
    word = signWords[rng.integers(len(signWords))]
    paper, ink = signColors[rng.integers(len(signColors))]
    capPx = rng.uniform(70, 110)
    font = capFont(fontFiles[rng.integers(2)], capPx)
    textW = int(ImageDraw.Draw(Image.new("L", (8, 8))).textlength(word, font=font))
    width, height = textW + int(rng.uniform(50, 160)), int(capPx * rng.uniform(1.5, 2.6))
    image = Image.new("RGB", (width, height), paper[::-1])
    ImageDraw.Draw(image).text((width / 2, height / 2 + capPx / 2), word, font=font, fill=ink[::-1], anchor="ms")
    sprite = np.asarray(image)[:, :, ::-1].copy()
    cv2.rectangle(sprite, (0, 0), (width - 1, height - 1), ink, int(rng.uniform(3, 9)))
    return sprite, np.full((height, width), 255, np.uint8), np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)


def rotation(yaw, pitch, roll):
    y, p, r = np.radians([yaw, pitch, roll])
    turn = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    tilt = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    spin = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return spin @ tilt @ turn


def projected(points, origin, turn, distance, center):
    p = np.concatenate([points - origin, np.zeros((len(points), 1))], 1) @ turn.T
    depth = p[:, 2] + distance
    return np.stack([focal * p[:, 0] / depth + center[0], focal * p[:, 1] / depth + center[1]], 1).astype(np.float32)


def place(scene, sprite, alpha, quad, turn, distance, center, shadow=0.0):
    height, width = sprite.shape[:2]
    origin = quad.mean(0)
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    target = projected(corners, origin, turn, distance, center)
    pre = min(1.0, max(0.05, 1.3 * focal / distance))
    if pre < 1.0:
        size = (max(2, round(width * pre)), max(2, round(height * pre)))
        sprite, alpha = cv2.resize(sprite, size, interpolation=cv2.INTER_AREA), cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
        corners = corners * np.array([size[0] / width, size[1] / height], np.float32)
    warp = cv2.getPerspectiveTransform(corners, target)
    layer = cv2.warpPerspective(sprite, warp, (frameW, frameH), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(alpha, warp, (frameW, frameH), flags=cv2.INTER_LINEAR).astype(np.float32)[:, :, None] / 255.0
    if shadow:
        low = target[2:].mean(0)
        under = np.zeros((frameH, frameW), np.float32)
        cv2.ellipse(under, (int(low[0]), int(low[1])), (max(2, int(abs(target[2, 0] - target[3, 0]) * 0.58)), max(2, int(abs(target[2, 0] - target[3, 0]) * 0.09))), 0, 0, 360, shadow, -1)
        scene[:] = (scene * (1 - cv2.GaussianBlur(under, (0, 0), max(1.0, abs(target[2, 0] - target[3, 0]) * 0.03))[:, :, None])).astype(np.uint8)
    scene[:] = (scene * (1 - mask) + layer * mask).astype(np.uint8)
    return projected(quad, origin, turn, distance, center), target


def boundsOf(points):
    return [float(points[:, 0].min()), float(points[:, 1].min()), float(points[:, 0].max()), float(points[:, 1].max())]


def overlaps(a, b, margin=12):
    return not (a[2] + margin < b[0] or b[2] + margin < a[0] or a[3] + margin < b[1] or b[3] + margin < a[1])


def wearPlate(rng, plate):
    out = plate.astype(np.float32) * (1.0 - 0.10 * np.clip(noiseTexture(rng, *plate.shape[:2], ((6, 0.6), (40, 0.8))), 0, 1)[:, :, None])
    shadowed = rng.random() < 0.22
    if shadowed:
        edge = np.clip((np.arange(plate.shape[1], dtype=np.float32) - rng.uniform(0.2, 0.8) * plate.shape[1]) / (0.06 * plate.shape[1]) * rng.choice((-1, 1)), 0, 1)
        out *= (1.0 - rng.uniform(0.3, 0.55) * edge)[None, :, None]
    if rng.random() < 0.12:
        glare = np.zeros(plate.shape[:2], np.float32)
        cv2.circle(glare, (int(rng.uniform(0, plate.shape[1])), int(rng.uniform(0, plate.shape[0]))), int(rng.uniform(40, 120)), 1.0, -1)
        out += cv2.GaussianBlur(glare, (0, 0), 35)[:, :, None] * rng.uniform(40, 110)
    return np.clip(out, 0, 255).astype(np.uint8), shadowed


def cameraEffects(rng, scene):
    gain, sigma, noise, quality = rng.uniform(0.5, 1.2), float(np.clip(rng.normal(0.5, 0.35), 0.0, 1.2)), rng.uniform(0.5, 7.0), int(rng.uniform(72, 96))
    motion = int(rng.choice((0, 0, 0, 0, 3, 3, 5, 5, 7)))
    img = scene.astype(np.float32) * gain + rng.uniform(-10, 10)
    yy, xx = np.mgrid[0:frameH, 0:frameW].astype(np.float32)
    img *= (1.0 - rng.uniform(0.0, 0.22) * (((xx - frameW / 2) / (frameW / 2)) ** 2 + ((yy - frameH / 2) / (frameH / 2)) ** 2) / 2)[:, :, None]
    if sigma > 0.15: img = cv2.GaussianBlur(img, (0, 0), sigma)
    if motion:
        kernel = np.zeros((motion, motion), np.float32)
        angle = rng.uniform(0, math.pi)
        for step in np.linspace(-(motion - 1) / 2, (motion - 1) / 2, motion * 3):
            kernel[int(round((motion - 1) / 2 + step * math.sin(angle))), int(round((motion - 1) / 2 + step * math.cos(angle)))] = 1.0
        img = cv2.filter2D(img, -1, kernel / kernel.sum())
    img += rng.standard_normal(img.shape).astype(np.float32) * noise
    return np.clip(img, 0, 255).astype(np.uint8), {"isik_kazanci": round(gain, 3), "bulaniklik_sigma": round(sigma if sigma > 0.15 else 0.0, 2), "hareket_px": motion,
                                                   "gurultu_sigma": round(noise, 2), "jpeg_kalite": quality}


def plateWidths(rng, count):
    return sorted(np.exp(rng.uniform(math.log(58), math.log(330), count)))


def layoutScene(rng, plateCount, signCount, bareVehicles):
    scene, taken, rows = background(rng), [], []
    jobs = [("arac", w) for w in plateWidths(rng, plateCount)] + [("bos", w) for w in plateWidths(rng, bareVehicles)] + [("tabela", 0)] * signCount
    for kind, widthPx in sorted(jobs, key=lambda j: j[1]):
        for _ in range(40):
            yaw, pitch, roll = rng.uniform(-38, 38), rng.uniform(-6, 24), rng.uniform(-6, 6)
            turn = rotation(yaw, pitch, roll)
            if kind == "tabela":
                sprite, alpha, quad = signSprite(rng)
                distance = focal * sprite.shape[1] / rng.uniform(70, 320)
                text, fontName, shadowed = "", "", False
            else:
                text = randomPlate(rng) if kind == "arac" else ""
                fontName = fontFiles[rng.integers(len(fontFiles))]
                plate, shadowed = wearPlate(rng, renderPlate(text, 1.0, fontName)) if text else (None, False)
                sprite, alpha, quad = vehicleSprite(rng, plate)
                distance = focal * plateMm[0] / widthPx
            center = (rng.uniform(0.12, 0.88) * frameW, rng.uniform(0.15, 0.85) * frameH)
            origin = quad.mean(0)
            plateQuad = projected(quad, origin, turn, distance, center)
            whole = boundsOf(projected(np.array([[0, 0], [sprite.shape[1], 0], [sprite.shape[1], sprite.shape[0]], [0, sprite.shape[0]]], np.float32), origin, turn, distance, center))
            box = boundsOf(plateQuad)
            if box[0] < 6 or box[1] < 6 or box[2] > frameW - 6 or box[3] > frameH - 6 or any(overlaps(whole, other) for other in taken): continue
            place(scene, sprite, alpha, quad, turn, distance, center, rng.uniform(0.25, 0.55) if kind != "tabela" else 0.0)
            taken.append(whole)
            if kind == "arac":
                rows.append({"plaka": text, "kutu": box, "genislik_px": round(box[2] - box[0], 1), "mesafe_m": round(distance / 1000.0, 2), "yaw_derece": round(yaw, 1),
                             "pitch_derece": round(pitch, 1), "roll_derece": round(roll, 1), "golge": int(shadowed), "yazi_tipi": fontName.split("-")[-1].split(".")[0]})
            break
    return scene, rows


def composeScene(rng, plateCount, signCount, bareVehicles):
    scene, rows = layoutScene(rng, plateCount, signCount, bareVehicles)
    scene, effects = cameraEffects(rng, scene)
    return scene, [row | effects for row in rows], effects


def plan(rng, count, negatives):
    plates = rng.choice((1, 2, 3), count - negatives, p=(0.62, 0.28, 0.10))
    jobs = [(int(n), int(rng.integers(0, 3)), int(rng.random() < 0.15)) for n in plates] + [(0, int(rng.integers(1, 4)), int(rng.integers(0, 3))) for _ in range(negatives)]
    return [jobs[i] for i in rng.permutation(len(jobs))]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Kişisel veri içermeyen sentetik test setini üretir: rastgele (kurmaca) plaka numaraları, yordamsal araç arkası ve "
                                                 "zemin, kamera etkileri (bulanıklık, gürültü, ışık, JPEG). Aynı tohum aynı seti verir")
    parser.add_argument("--cikti", default=str(Path(__file__).resolve().parents[2] / "test-seti"), help="test seti kökü")
    parser.add_argument("--adet", type=int, default=240, help="görüntü sayısı")
    parser.add_argument("--plakasiz", type=int, default=32, help="plakasız (yalnız çeldirici içeren) görüntü sayısı")
    parser.add_argument("--tohum", type=int, default=20261220, help="rastgele sayı tohumu")
    args = parser.parse_args(argv)
    out, rng = Path(args.cikti), np.random.default_rng(args.tohum)
    for name in ("goruntuler", "etiketler", "metinler"):
        shutil.rmtree(out / name, ignore_errors=True)
        (out / name).mkdir(parents=True)
    (out / "siniflar.txt").write_text("plaka\n", encoding="utf-8", newline="\n")
    conditions, total = [], 0
    for index, (plateCount, signCount, bare) in enumerate(plan(rng, args.adet, args.plakasiz), 1):
        scene, rows, effects = composeScene(rng, plateCount, signCount, bare)
        name = f"sentetik_{index:03d}"
        cv2.imwrite(str(out / "goruntuler" / f"{name}.jpg"), scene, [cv2.IMWRITE_JPEG_QUALITY, effects["jpeg_kalite"]])
        boxes = [r["kutu"] for r in rows]
        (out / "etiketler" / f"{name}.txt").write_text("".join(f"0 {(b[0] + b[2]) / 2 / frameW:.6f} {(b[1] + b[3]) / 2 / frameH:.6f} {(b[2] - b[0]) / frameW:.6f} {(b[3] - b[1]) / frameH:.6f}\n" for b in boxes),
                                                       encoding="utf-8", newline="\n")
        (out / "metinler" / f"{name}.txt").write_text("".join(r["plaka"] + "\n" for r in rows), encoding="utf-8", newline="\n")
        conditions += [{"goruntu": f"{name}.jpg", "sira": i} | {k: v for k, v in r.items() if k != "kutu"} for i, r in enumerate(rows)]
        total += len(rows)
    with open(out / "kosullar.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=conditionFields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(conditions)
    print(f"{args.adet} görüntü, {total} plaka, {args.plakasiz} plakasız görüntü: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
