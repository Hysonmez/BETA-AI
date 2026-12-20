"""Gerçek kamera ve araç verisi içermeyen, tekrar üretilebilir işlev testi."""
import argparse
import csv
import math
import random
from pathlib import Path


def road_patch(rng, label):
    # 32x32 tek kanallı, öndeki yol bölgesini temsil eden sentetik yama.
    x0, y0 = rng.randint(13, 19), rng.randint(13, 19)
    brightness = rng.randint(105, 155)
    radius = rng.randint(7, 10)
    pixels = bytearray()
    for y in range(32):
        for x in range(32):
            value = brightness + (y - 16) * 0.45 + rng.gauss(0, 9)
            if label == 1:
                d = ((x - x0) / radius) ** 2 + ((y - y0) / 5) ** 2
                if d < 1:
                    value -= 83
                elif d < 1.45:
                    value += 22
            elif label == 2 and abs(y - y0) < 4:
                value += 66 if y < y0 else -64
            pixels.append(max(0, min(255, round(value))))
    return bytes(pixels)


def generate(directory):
    directory.mkdir(parents=True, exist_ok=False)
    rng = random.Random(20261213)
    # Saniye, m/s, görüntü sınıfı. 8 m ilerideki yama için iki farklı hız.
    with (directory / "kareler.csv").open("w", newline="") as index, (
        directory / "yol.gray"
    ).open("wb") as stream:
        writer = csv.writer(index)
        writer.writerow(["t_ns", "speed_m_s"])
        for frame in range(180):
            label = 0
            if frame in (19, 20, 21, 79, 80, 81, 149, 150, 151):
                label = 1
            if frame in (49, 50, 51):
                label = 2
            speed = 16 if 40 <= frame < 70 else 8
            writer.writerow([frame * 100_000_000, speed])
            stream.write(road_patch(rng, label))

    with (directory / "imu.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["t_ns", "ax_m_s2", "ay_m_s2", "az_m_s2",
                         "gx_deg_s", "gy_deg_s", "gz_deg_s"])
        for sample in range(1800):
            t = sample / 100
            shock = sum(amplitude * math.exp(-((t - center) / width) ** 2)
                        for center, amplitude, width in
                        [(3, 4.2, 0.035), (5.5, 3.4, 0.065), (11, 3.1, 0.04)])
            turn = 13 <= t < 13.8
            values = [0, 1.3 if turn else 0, -9.80665 - shock, 0, 0, 22 if turn else 0]
            writer.writerow([sample * 10_000_000, *(
                round(value + rng.gauss(0, 0.055), 5) for value in values
            )])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    generate(parser.parse_args().output)
