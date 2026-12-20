
import csv
import time
import math
import argparse
from pathlib import Path
from datetime import datetime, timezone
from adaptive_engine import ThermalEngine
from model_state import save_state, load_state
from resource_monitor import ResourceMonitor
from sensor_guard import SensorGuard
import json


def find_sensor():
    for device in Path("/sys/bus/iio/devices").glob("iio:device*"):
        name = device / "name"

        if name.exists():
            if name.read_text().strip() == "hdc2010":
                return device

    raise RuntimeError("HDC2010 sensor not found.")


def read_sensor(sensor):
    def read(filename):
        return float(
            (sensor / filename).read_text().strip()
        )

    temperature = (
        (read("in_temp_raw") + read("in_temp_offset"))
        * read("in_temp_scale") / 1000
    )

    humidity = (
        read("in_humidityrelative_raw")
        * read("in_humidityrelative_scale") / 1000
    )

    if not math.isfinite(temperature):
        raise ValueError("Invalid temperature")

    if not math.isfinite(humidity) or not 0 <= humidity <= 100:
        raise ValueError("Invalid humidity")

    return temperature, humidity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=600)
    parser.add_argument("--output", default="termogoz_live.csv")
    parser.add_argument("--state-in", default=None)
    parser.add_argument("--state-out", default=None)
    args = parser.parse_args()

    if args.samples < 1:
        parser.error("--samples must be positive")

    if args.state_out:
        if Path(args.state_out).resolve() == Path(args.output).resolve():
            parser.error("State and CSV paths must differ")

        model_path = Path(__file__).resolve().parent.parent / "model" / "thermal_model.json"

        if Path(args.state_out).resolve() == model_path.resolve():
            parser.error("Cannot overwrite initial model configuration")

    sensor = find_sensor()
    engine = ThermalEngine(horizon=15)

    if args.state_in:
        load_state(engine, args.state_in)
        print("LEARNED MODEL LOADED:", args.state_in)
    else:
        print("MODEL INITIALIZATION: COLD START")

    print("=" * 65)
    print("TERMO-GOZ | ADAPTIVE EDGE INTELLIGENCE")
    print("Hardware: T3 Gemstone O1")
    print("Sensor:", sensor)
    print("Forecast horizon: 30 seconds")
    print("Inference: Local CPU / Offline")
    print("=" * 65)

    fields = [
        "timestamp", "sample", "temperature", "humidity",
        "prediction", "shadow_prediction", "mode",
        "lower", "upper", "dew_point", "dew_margin",
        "heating_rate", "anomaly", "drift", "warnings",
        "weight_persistence", "weight_trend", "weight_online",
        "model_mae", "baseline_mae", "shadow_mae",
        "coverage", "fallback_count", "evaluated",
        "inference_ms"
    ]

    monitor = ResourceMonitor()
    guard = SensorGuard()
    start = time.monotonic()

    with open(args.output, "x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        file.flush()

        try:
            for i in range(args.samples):

                delay = start + i * 2.0 - time.monotonic()

                if delay > 0:
                    time.sleep(delay)

                try:
                    temperature, humidity = read_sensor(sensor)
                except (OSError, ValueError) as exc:
                    print("SENSOR READ ERROR:", exc, flush=True)
                    temperature = float("nan")
                    humidity = float("nan")

                faults = guard.validate(
                    temperature, humidity, time.monotonic()
                )

                if faults:
                    print("SENSOR FAULT:", faults, flush=True)

                    engine.pending.clear()
                    engine.temperatures.clear()
                    engine.humidities.clear()

                    start = time.monotonic() - i * 2.0

                    continue

                timestamp = datetime.now(
                    timezone.utc
                ).isoformat()

                t0 = time.perf_counter()

                result = engine.process(
                    temperature, humidity
                )

                inference_ms = (
                    time.perf_counter() - t0
                ) * 1000

                row = {
                    "timestamp": timestamp,
                    "sample": i + 1,
                    "temperature": temperature,
                    "humidity": humidity
                }

                if result is None:
                    print(
                        f"[WARMUP {len(engine.temperatures)}/30] "
                        f"T: {temperature:.2f} C | "
                        f"RH: {humidity:.2f}%",
                        flush=True
                    )

                else:
                    physics = result["physics"]
                    detection = result["detection"] or {}
                    interval = result["interval"]
                    weights = result["weights"]

                    row.update({
                        "prediction": result["prediction"],
                        "shadow_prediction": result["shadow_prediction"],
                        "mode": result["mode"],
                        "lower": interval[0] if interval else None,
                        "upper": interval[1] if interval else None,
                        "dew_point": physics["dew_point"],
                        "dew_margin": physics["dew_margin"],
                        "heating_rate": physics["heating_rate"],
                        "anomaly": detection.get("anomaly"),
                        "drift": detection.get("drift"),
                        "warnings": "|".join(physics["warnings"]),
                        "weight_persistence": weights["persistence"],
                        "weight_trend": weights["trend"],
                        "weight_online": weights["online"],
                        "model_mae": result["model_mae"],
                        "baseline_mae": result["baseline_mae"],
                        "shadow_mae": result["shadow_mae"],
                        "coverage": result["coverage"],
                        "fallback_count": result["fallback_count"],
                        "evaluated": result["evaluated"],
                        "inference_ms": inference_ms
                    })

                    print(
                        f"[{i+1:04d}] "
                        f"T: {temperature:.2f} C | "
                        f"RH: {humidity:.2f}% | "
                        f"+30s: {result['prediction']:.3f} C | "
                        f"{result['mode']} | "
                        f"{inference_ms:.3f} ms",
                        flush=True
                    )

                    if physics["warnings"]:
                        print("WARNING:", physics["warnings"])

                    if detection.get("anomaly"):
                        print("ALERT: ANOMALY DETECTED")

                    if detection.get("drift"):
                        print("ALERT: MODEL DRIFT")

                writer.writerow(row)
                file.flush()

                if args.state_out and (i + 1) % 30 == 0:
                    save_state(engine, args.state_out)
                    print("MODEL CHECKPOINT SAVED", flush=True)

        except KeyboardInterrupt:
            print("\nMeasurement stopped by user.")

    if args.state_out:
        save_state(engine, args.state_out)
        print("LEARNED MODEL SAVED:", args.state_out)

    resources = monitor.measure()
    resources['sensor_quality'] = guard.report()

    resource_path = Path(
        str(args.output) + ".resources.json"
    )

    with resource_path.open("x", encoding="utf-8") as f:
        json.dump(resources, f, indent=2, allow_nan=False)

    print("\nRESOURCE REPORT")
    print(json.dumps(resources, indent=2))
    print("Resource report:", resource_path)
    print("Data saved:", args.output)


if __name__ == "__main__":
    main()



