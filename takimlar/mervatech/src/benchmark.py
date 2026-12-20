
import math
import random
from adaptive_engine import ThermalEngine

rng = random.Random(42)

scenarios = {
    "Stable": [
        35.0 for i in range(600)
    ],
    "Periodic": [
        35 + math.sin(i / 30)
        for i in range(600)
    ],
    "Noisy": [
        35 + math.sin(i / 30) + rng.gauss(0, 0.15)
        for i in range(600)
    ],
    "Heating": [
        30 + i * 0.015
        for i in range(600)
    ],
    "Sudden change": [
        35 if i < 300 else 39
        for i in range(600)
    ],
    "Changing conditions": [
        35 + math.sin(i / 30)
        if i < 300
        else 37 + math.sin(i / 8)
        for i in range(600)
    ]
}

print("TERMO-GOZ | SYNTHETIC BENCHMARK")
print("=" * 65)

for name, values in scenarios.items():

    for horizon in (15, 30):

        engine = ThermalEngine(horizon)
        anomalies = 0
        drifts = 0

        for temperature in values:
            result = engine.process(temperature, 45.0)

            if result and result["detection"]:
                anomalies += int(
                    result["detection"]["anomaly"]
                )
                drifts += int(
                    result["detection"]["drift"]
                )

        model = result["model_mae"]
        baseline = result["baseline_mae"]

        improvement = (
            100 * (baseline - model) / baseline
            if baseline > 0 else None
        )

        print(f"\nScenario: {name}")
        print(f"Horizon: {horizon * 2} seconds")
        print(f"AI MAE: {model:.6f} C")
        print(f"Baseline MAE: {baseline:.6f} C")

        if improvement is not None:
            print(f"Improvement: {improvement:.2f}%")
        else:
            print("Improvement: N/A")

        print(f"Anomaly alerts: {anomalies}")
        print(f"Drift alerts: {drifts}")
        print("-" * 40)
