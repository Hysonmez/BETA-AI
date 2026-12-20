#!/usr/bin/env python3
"""Altı sabit konumdan IMU kalibrasyonu ve bağımsız sabit kayıt denetimi."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, pstdev

GRAVITY = 9.80665
ACCEL = ("ax_m_s2", "ay_m_s2", "az_m_s2")
GYRO = ("gx_deg_s", "gy_deg_s", "gz_deg_s")
RAW = ("ax_raw", "ay_raw", "az_raw", "gx_raw", "gy_raw", "gz_raw")


def vector(data, key):
    values = data[key]
    if not isinstance(values, list) or len(values) != 3 or not all(
        type(value) in (int, float) and math.isfinite(value) for value in values
    ):
        raise ValueError(f"Geçersiz kalibrasyon vektörü: {key}")
    return values


def load_calibration(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != 1
        or data.get("sensor_profile") != "ICM-20948:4g:500dps"
    ):
        raise ValueError("Kalibrasyon sürümü veya sensör profili uyuşmuyor.")
    bias = vector(data, "accel_bias_m_s2")
    scale = vector(data, "accel_scale")
    gyro = vector(data, "gyro_bias_deg_s")
    if not all(0.85 <= value <= 1.15 for value in scale):
        raise ValueError("İvmeölçer ölçek katsayıları beklenen aralığın dışında.")
    return bias, scale, gyro


def corrected(values, calibration):
    bias, scale, gyro = calibration
    return (
        *((value - offset) * gain for value, offset, gain in zip(values[:3], bias, scale)),
        *(value - offset for value, offset in zip(values[3:], gyro)),
    )


def summarize(path, require_face=False):
    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) < 300:
        raise ValueError("En az 300 örnek gerekli.")
    timestamps = [int(row["t_ns"]) for row in rows]
    gaps = [b - a for a, b in zip(timestamps, timestamps[1:])]
    if min(gaps) <= 0 or max(gaps) > 100_000_000:
        raise ValueError("Zaman damgalarında sıra hatası veya 100 ms üzerinde boşluk var.")
    if any(abs(int(row[key])) >= 32767 for row in rows for key in RAW):
        raise ValueError("Ham ölçüm kanallarında doyum görüldü.")
    columns = [[float(row[key]) for row in rows] for key in (*ACCEL, *GYRO)]
    if not all(math.isfinite(value) for column in columns for value in column):
        raise ValueError("Sonlu olmayan ölçüm bulundu.")
    averages = [mean(column) for column in columns]
    noise = [pstdev(column) for column in columns]
    first, stop = 0, len(rows)
    if max(noise[:3]) > 0.18 or max(noise[3:]) > 0.6:
        # Yerleşme hareketini atmak için en az yaklaşık üç saniyelik
        # kesintisiz ve sabit bir bölüm ara.
        best_score = 1.0
        last_start = len(rows) - 300
        for start in sorted({*range(0, last_start + 1, 20), last_start}):
            segment = [column[start:start + 300] for column in columns]
            deviation = [pstdev(column) for column in segment]
            score = max(max(deviation[:3]) / 0.18, max(deviation[3:]) / 0.6)
            if score < best_score:
                candidate = [mean(column) for column in segment]
                if math.hypot(*candidate[3:]) <= 5:
                    first, stop = start, start + 300
                    averages, noise, best_score = candidate, deviation, score
        if best_score == 1.0:
            raise ValueError("Kart yaklaşık üç saniye boyunca yeterince sabit kalmadı.")
    if math.hypot(*averages[3:]) > 5:
        raise ValueError("Açısal hız sabit bir konum için fazla yüksek.")
    norm = math.hypot(*averages[:3])
    if not 8.5 <= norm <= 11:
        raise ValueError("İvme normu sabit kart için beklenen aralığın dışında.")
    axis = max(range(3), key=lambda index: abs(averages[index]))
    if require_face and math.hypot(*(v for i, v in enumerate(averages[:3]) if i != axis)) > 1.2:
        raise ValueError("Kart yüzeyi yeterince düz veya dik değil.")
    face = ("+" if averages[axis] > 0 else "-") + "XYZ"[axis]
    return {
        "face": face, "samples": stop - first, "captured_samples": len(rows),
        "used_from_ns": timestamps[first], "used_to_ns": timestamps[stop - 1],
        "mean": averages, "stddev": noise,
        "rate_hz": (len(rows) - 1) * 1e9 / (timestamps[-1] - timestamps[0]),
    }


def fit(paths):
    faces = {}
    for path in paths:
        result = summarize(path, require_face=True)
        face = result["face"]
        if face in faces:
            raise ValueError(f"{face} konumu birden fazla ölçülmüş.")
        faces[face] = result
    if set(faces) != {sign + axis for sign in "+-" for axis in "XYZ"}:
        raise ValueError("Üç eksenin de pozitif ve negatif konumu gerekli.")
    bias, scale = [], []
    for index, axis in enumerate("XYZ"):
        high = faces["+" + axis]["mean"][index]
        low = faces["-" + axis]["mean"][index]
        bias.append((high + low) / 2)
        scale.append(2 * GRAVITY / (high - low))
    if not all(0.85 <= value <= 1.15 for value in scale):
        raise ValueError("İvmeölçer ölçek katsayıları beklenen aralığın dışında.")
    gyro = [mean(face["mean"][index] for face in faces.values()) for index in range(3, 6)]
    return {
        "schema_version": 1, "sensor_profile": "ICM-20948:4g:500dps",
        "accel_bias_m_s2": bias, "accel_scale": scale, "gyro_bias_deg_s": gyro,
        "faces": faces,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    check = sub.add_parser("konum")
    check.add_argument("input", type=Path)
    check.add_argument("--serbest", action="store_true")
    calculate = sub.add_parser("hesapla")
    calculate.add_argument("output", type=Path)
    calculate.add_argument("inputs", nargs=6, type=Path)
    verify = sub.add_parser("dogrula")
    verify.add_argument("input", type=Path)
    verify.add_argument("calibration", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "konum":
            result = summarize(args.input, require_face=not args.serbest)
        elif args.action == "hesapla":
            result = fit(args.inputs)
            with args.output.open("x", encoding="utf-8") as file:
                json.dump(result, file, indent=2, allow_nan=False)
                file.write("\n")
        else:
            result = summarize(args.input)
            calibration = load_calibration(args.calibration)
            before = result["mean"]
            after = corrected(before, calibration)
            result.update(
                accel_error_before=abs(math.hypot(*before[:3]) - GRAVITY),
                accel_error_after=abs(math.hypot(*after[:3]) - GRAVITY),
                gyro_norm_before=math.hypot(*before[3:]),
                gyro_norm_after=math.hypot(*after[3:]),
            )
        print(json.dumps(result, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Kalibrasyon hatası: {error}\n")


if __name__ == "__main__":
    main()
