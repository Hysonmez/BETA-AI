"""Eşzamanlı kamera ve IMU akışlarını zaman damgası sırasıyla yeniden oynat."""
import argparse
import csv
import json
import math
from collections import deque
from pathlib import Path

from goruntu import Onnx, Reference, classify


def frames(directory):
    with (directory / "kareler.csv").open(newline="") as timestamps, (
        directory / "yol.gray"
    ).open("rb") as stream:
        previous = -1
        for row in csv.DictReader(timestamps):
            stamp = int(row["t_ns"])
            speed = float(row["speed_m_s"])
            if stamp <= previous or not math.isfinite(speed) or speed < 0:
                raise ValueError("Kamera zamanı veya hız geçersiz.")
            pixels = stream.read(1024)
            if len(pixels) != 1024:
                raise ValueError("Kamera karesi eksik.")
            yield stamp, speed, pixels
            previous = stamp
        if stream.read(1):
            raise ValueError("Zaman damgası eksik kare var.")


class Fusion:
    def __init__(self, lookahead_m):
        self.lookahead_m = lookahead_m
        self.candidates = deque()
        self.position = 0
        self.last_time = None
        self.speed = 0
        self.next_shock = 0
        self.turn = False
        self.events = []

    def advance(self, stamp):
        if self.last_time is not None:
            self.position += self.speed * (stamp - self.last_time) / 1e9
        self.last_time = stamp
        while self.candidates and stamp - self.candidates[0][0] > 3_000_000_000:
            self.candidates.popleft()

    def camera(self, stamp, speed, label, score):
        self.advance(stamp)
        self.speed = speed
        if label != "normal" and score >= 0.70:
            self.candidates.append((stamp, self.position, label, score))

    def imu(self, stamp, values):
        self.advance(stamp)
        ax, ay, az, gx, gy, gz = values
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Geçersiz IMU örneği.")
        turning = abs(gz) > 15 and math.hypot(ax, ay) > 0.8
        if turning and not self.turn:
            self.events.append({"t_ns": stamp, "karar": "manevra", "kaynak": "imu"})
        self.turn = turning
        shock = abs(abs(az) - 9.80665)
        if shock < 2 or stamp < self.next_shock:
            return
        self.next_shock = stamp + 400_000_000
        event = {"t_ns": stamp, "karar": "darbe", "kaynak": "imu"}
        target = self.position - self.lookahead_m
        matches = [item for item in self.candidates if abs(item[1] - target) <= 1.5]
        if matches:
            frame, position, label, score = min(matches, key=lambda item: abs(item[1] - target))
            event.update(karar=label, kaynak="goruntu+imu", kare_ns=frame,
                         mesafe_m=round(self.position - position, 2), skor=round(score, 4))
            self.candidates = deque(item for item in self.candidates if abs(item[1] - target) > 1.5)
        self.events.append(event)


def replay(directory, model, lookahead_m=8.0):
    if not math.isfinite(lookahead_m) or lookahead_m <= 0:
        raise ValueError("Bakış mesafesi pozitif olmalı.")
    fusion = Fusion(lookahead_m)
    camera = frames(directory)
    pending = next(camera, None)
    count = 0
    previous = -1
    with (directory / "imu.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            stamp = int(row["t_ns"])
            if stamp <= previous:
                raise ValueError("IMU zaman damgaları sıralı olmalı.")
            while pending and pending[0] <= stamp:
                frame, speed, pixels = pending
                fusion.camera(frame, speed, *classify(model.predict(pixels)))
                count += 1
                pending = next(camera, None)
            values = [float(row[key]) for key in
                      ("ax_m_s2", "ay_m_s2", "az_m_s2", "gx_deg_s", "gy_deg_s", "gz_deg_s")]
            fusion.imu(stamp, values)
            previous = stamp
    if not count or pending:
        raise ValueError("Kamera kaydı eksik veya IMU bitişinden sonraya uzanıyor.")
    return {"kare": count, "olaylar": fusion.events}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--motor", choices=["tidl", "onnx", "referans"], required=True)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--mesafe", type=float, default=8.0)
    args = parser.parse_args()
    model = Reference() if args.motor == "referans" else Onnx(args.motor == "tidl", args.artifacts)
    result = replay(args.directory, model, args.mesafe)
    print(json.dumps({"motor": args.motor, **result}))
