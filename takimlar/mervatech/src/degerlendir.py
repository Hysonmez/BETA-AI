
import argparse
import csv
import json
import math
import time
from pathlib import Path
from datetime import datetime
from statistics import mean

from adaptive_engine import ThermalEngine


def evaluate(test_dir):
    files = sorted(Path(test_dir).rglob("*.csv"))

    if not files:
        raise RuntimeError("No CSV test files found.")

    total_error = 0.0
    total_baseline = 0.0
    total_shadow = 0.0
    total_samples = 0

    covered = 0
    interval_count = 0
    fallback_count = 0

    latencies = []
    sessions = []

    for file in files:
        engine = ThermalEngine(horizon=15)
        result = None
        previous_time = None

        with file.open(encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)

            for row in reader:
                temperature = float(
                    row.get("temperature") or row["sicaklik"]
                )

                humidity = float(
                    row.get("humidity") or row["nem"]
                )

                if not math.isfinite(temperature):
                    raise ValueError("Invalid temperature")

                if not math.isfinite(humidity) or not 0 <= humidity <= 100:
                    raise ValueError("Invalid humidity")

                timestamp = datetime.fromisoformat(
                    row.get("timestamp") or row["zaman"]
                )

                if previous_time is not None:
                    gap = (
                        timestamp - previous_time
                    ).total_seconds()

                    if not 1.0 <= gap <= 3.0:
                        raise ValueError(
                            f"Sampling gap in {file.name}: {gap}s"
                        )

                previous_time = timestamp

                start = time.perf_counter()

                result = engine.process(
                    temperature, humidity
                )

                elapsed = (
                    time.perf_counter() - start
                ) * 1000

                if result is not None:
                    latencies.append(elapsed)

        if result is None or not engine.evaluated:
            raise RuntimeError(
                f"Insufficient samples: {file.name}"
            )

        total_error += engine.total_error
        total_baseline += engine.total_baseline_error
        total_shadow += engine.total_shadow_error
        total_samples += engine.evaluated

        covered += engine.covered
        interval_count += engine.interval_count
        fallback_count += engine.fallback_count

        sessions.append({
            "file": file.name,
            "samples": engine.evaluated,
            "mae": result["model_mae"],
            "baseline_mae": result["baseline_mae"],
            "shadow_mae": result["shadow_mae"]
        })

    mae = total_error / total_samples
    baseline = total_baseline / total_samples
    shadow = total_shadow / total_samples

    improvement = (
        100 * (baseline - mae) / baseline
        if baseline > 0 else None
    )

    ordered = sorted(latencies)

    p95 = ordered[
        max(0, math.ceil(len(ordered) * 0.95) - 1)
    ]

    return {
        "metrik_adi": "MAE",
        "metrik_degeri": mae,
        "gecikme_ort_ms": mean(latencies),
        "gecikme_p95_ms": p95,
        "ornek_sayisi": total_samples,
        "ek_metrikler": {
            "temel_mae": baseline,
            "shadow_mae": shadow,
            "iyilesme_yuzde": improvement,
            "tahmin_suresi_s": 30,
            "coverage": (
                covered / interval_count
                if interval_count else None
            ),
            "interval_count": interval_count,
            "fallback_count": fallback_count,
            "evaluation": "prequential",
            "sessions": sessions
        }
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-seti", required=True)
    parser.add_argument("--sonuc", required=True)
    args = parser.parse_args()

    result = evaluate(args.test_seti)

    output = Path(args.sonuc)
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as file:
        json.dump(
            result, file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )

    print(json.dumps(result, indent=2))
    print("Evaluation completed:", output)


if __name__ == "__main__":
    main()
