
import math
import json
from pathlib import Path
from collections import deque
from statistics import mean, pstdev


MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "model"
    / "thermal_model.json"
)


def load_model():
    with MODEL_PATH.open("r", encoding="utf-8") as f:
        config = json.load(f)

    online = config["online_model"]
    ensemble = config["ensemble"]
    gate = config["performance_gate"]

    if len(online["weights"]) != 10:
        raise ValueError("Expected 10 model weights")

    if not all(math.isfinite(w) for w in online["weights"]):
        raise ValueError("Invalid model weights")

    if not math.isfinite(online["bias"]):
        raise ValueError("Invalid model bias")

    if not 0 < online["learning_rate"] <= 1:
        raise ValueError("Invalid learning rate")

    if not 0 < ensemble["alpha"] <= 1:
        raise ValueError("Invalid ensemble alpha")

    if not math.isfinite(ensemble["epsilon"]) or ensemble["epsilon"] <= 0:
        raise ValueError("Invalid ensemble epsilon")

    if set(ensemble["initial_errors"]) != {
        "persistence", "trend", "online"
    }:
        raise ValueError("Invalid ensemble models")

    if not all(
        math.isfinite(v) and v >= 0
        for v in ensemble["initial_errors"].values()
    ):
        raise ValueError("Invalid initial errors")

    if type(gate["window"]) is not int or gate["window"] < 1:
        raise ValueError("Invalid gate window")

    if not math.isfinite(gate["error_ratio"]) or gate["error_ratio"] < 1:
        raise ValueError("Invalid gate ratio")

    if config["window_size"] != 30:
        raise ValueError("V4 requires a 30-sample window")

    if config["sampling_interval_seconds"] != 2:
        raise ValueError("V4 requires 2-second sampling")

    if type(config["horizon_steps"]) is not int or config["horizon_steps"] < 1:
        raise ValueError("Invalid prediction horizon")

    return config
from statistics import mean, pstdev


def extract_features(temperatures, humidities):
    t = list(temperatures)
    h = list(humidities)

    return [
        t[-1],
        mean(t),
        pstdev(t),
        max(t) - min(t),
        t[-1] - t[0],
        t[-1] - t[-5],
        h[-1],
        mean(h),
        pstdev(h),
        h[-1] - h[0]
    ]


class OnlineModel:
    def __init__(self, n_features, learning_rate=0.05):
        self.weights = [0.0] * n_features
        self.bias = 0.0
        self.learning_rate = learning_rate

    def predict(self, features):
        return self.bias + sum(
            w * x for w, x in zip(self.weights, features)
        )

    def update(self, features, target):
        prediction = self.predict(features)
        error = target - prediction

        norm = 1.0 + sum(x * x for x in features)
        step = self.learning_rate * error / norm

        for i in range(len(self.weights)):
            self.weights[i] += step * features[i]

        self.bias += step

        return error


class AdaptiveEnsemble:
    def __init__(self):
        self.names = ["persistence", "trend", "online"]

        self.errors = {
            name: 0.1 for name in self.names
        }

        self.alpha = 0.15
        self.epsilon = 0.001

    def get_weights(self):
        scores = {
            name: 1.0 / (error + self.epsilon)
            for name, error in self.errors.items()
        }

        total = sum(scores.values())

        return {
            name: score / total
            for name, score in scores.items()
        }

    def predict(self, predictions):
        weights = self.get_weights()

        return sum(
            weights[name] * predictions[name]
            for name in self.names
        )

    def update(self, predictions, actual):
        for name in self.names:
            error = abs(actual - predictions[name])

            self.errors[name] = (
                (1 - self.alpha) * self.errors[name]
                + self.alpha * error
            )


class UncertaintyEstimator:
    def __init__(self, window=120):
        self.residuals = deque(maxlen=window)

    def update(self, prediction, actual):
        error = abs(actual - prediction)
        self.residuals.append(error)

    def interval(self, prediction):
        if len(self.residuals) < 30:
            return None

        errors = sorted(self.residuals)
        n = len(errors)

        index = min(
            n - 1,
            math.ceil((n + 1) * 0.90) - 1
        )

        margin = errors[index]

        return (
            prediction - margin,
            prediction + margin
        )


class AnomalyDetector:
    def __init__(self):
        self.errors = deque(maxlen=120)

    def update(self, prediction, actual):
        error = abs(actual - prediction)

        anomaly = False
        drift = False
        score = 0.0

        if len(self.errors) >= 30:
            center = mean(self.errors)
            spread = max(pstdev(self.errors), 0.01)

            score = (error - center) / spread
            anomaly = score > 3.0

        if len(self.errors) >= 60:
            history = list(self.errors)

            recent = mean(history[-15:])
            previous = mean(history[:-15])

            drift = recent > 2 * max(previous, 0.01)

        self.errors.append(error)

        return {
            "anomaly": anomaly,
            "drift": drift,
            "score": score,
            "error": error
        }


def physics_analysis(temperatures, humidity,
                     prediction=None, threshold=45.0):

    t = list(temperatures)
    current = t[-1]

    rh = max(0.1, min(humidity, 100.0))

    a = 17.62
    b = 243.12

    gamma = (
        math.log(rh / 100.0)
        + (a * current) / (b + current)
    )

    dew_point = (b * gamma) / (a - gamma)

    dew_margin = current - dew_point

    elapsed = (len(t) - 1) * 2.0

    heating_rate = (
        (current - t[0]) / elapsed * 60
        if elapsed > 0 else 0.0
    )

    warnings = []

    if current >= threshold:
        warnings.append("HIGH_TEMPERATURE")

    elif prediction is not None and prediction >= threshold:
        warnings.append("PREDICTED_OVERHEATING")

    if dew_margin < 3.0:
        warnings.append("LOW_DEW_POINT_MARGIN")

    if heating_rate > 1.0:
        warnings.append("RAPID_HEATING")

    return {
        "dew_point": dew_point,
        "dew_margin": dew_margin,
        "heating_rate": heating_rate,
        "warnings": warnings
    }

class ThermalEngine:
    def __init__(self, horizon=None):
        self.config = load_model()

        self.horizon = (
            self.config["horizon_steps"]
            if horizon is None else horizon
        )

        if type(self.horizon) is not int or self.horizon < 1:
            raise ValueError("Invalid prediction horizon")

        self.window_size = self.config["window_size"]

        self.temperatures = deque(maxlen=self.window_size)
        self.humidities = deque(maxlen=self.window_size)

        online_config = self.config["online_model"]

        self.online = OnlineModel(
            10,
            learning_rate=online_config["learning_rate"]
        )

        self.online.weights = list(online_config["weights"])
        self.online.bias = online_config["bias"]

        ensemble_config = self.config["ensemble"]

        self.ensemble = AdaptiveEnsemble()
        self.ensemble.errors = dict(
            ensemble_config["initial_errors"]
        )
        self.ensemble.alpha = ensemble_config["alpha"]
        self.ensemble.epsilon = ensemble_config["epsilon"]

        self.uncertainty = UncertaintyEstimator()
        self.detector = AnomalyDetector()

        self.pending = deque()
        self.step = 0

        gate_config = self.config["performance_gate"]

        self.gate_window = gate_config["window"]
        self.gate_ratio = gate_config["error_ratio"]

        self.shadow_errors = deque(maxlen=self.gate_window)
        self.reference_errors = deque(maxlen=self.gate_window)

        self.total_error = 0.0
        self.total_baseline_error = 0.0
        self.total_shadow_error = 0.0
        self.evaluated = 0

        self.covered = 0
        self.interval_count = 0
        self.fallback_count = 0

    def process(self, temperature, humidity):
        self.step += 1

        self.temperatures.append(temperature)
        self.humidities.append(humidity)

        detection = None

        while self.pending and self.pending[0]["due"] <= self.step:
            old = self.pending.popleft()

            actual_error = abs(
                temperature - old["prediction"]
            )

            baseline_error = abs(
                temperature - old["temperature"]
            )

            shadow_error = abs(
                temperature - old["shadow"]
            )

            self.total_error += actual_error
            self.total_baseline_error += baseline_error
            self.total_shadow_error += shadow_error
            self.evaluated += 1

            self.shadow_errors.append(shadow_error)
            self.reference_errors.append(baseline_error)

            if old["interval"] is not None:
                lower, upper = old["interval"]
                self.interval_count += 1

                if lower <= temperature <= upper:
                    self.covered += 1

            self.ensemble.update(
                old["predictions"], temperature
            )

            self.uncertainty.update(
                old["prediction"], temperature
            )

            detection = self.detector.update(
                old["shadow"], temperature
            )

            self.online.update(
                old["features"],
                temperature - old["temperature"]
            )

        if len(self.temperatures) < 30:
            return None

        features = extract_features(
            self.temperatures, self.humidities
        )

        trend = (
            (temperature - self.temperatures[0]) / 29
        )

        predictions = {
            "persistence": temperature,
            "trend": temperature + trend * self.horizon,
            "online": temperature + self.online.predict(features)
        }

        shadow = self.ensemble.predict(predictions)

        prediction = shadow
        mode = "ADAPTIVE_AI"

        if len(self.shadow_errors) >= self.gate_window:
            ai_error = mean(self.shadow_errors)
            ref_error = mean(self.reference_errors)

            if ai_error > ref_error * self.gate_ratio:
                prediction = temperature
                mode = "BASELINE_FALLBACK"
                self.fallback_count += 1

        interval = self.uncertainty.interval(prediction)

        self.pending.append({
            "due": self.step + self.horizon,
            "temperature": temperature,
            "features": features,
            "predictions": predictions,
            "prediction": prediction,
            "shadow": shadow,
            "interval": interval
        })

        physics = physics_analysis(
            self.temperatures,
            humidity,
            prediction
        )

        return {
            "temperature": temperature,
            "humidity": humidity,
            "prediction": prediction,
            "shadow_prediction": shadow,
            "mode": mode,
            "interval": interval,
            "weights": self.ensemble.get_weights(),
            "detection": detection,
            "physics": physics,
            "model_mae": (
                self.total_error / self.evaluated
                if self.evaluated else None
            ),
            "baseline_mae": (
                self.total_baseline_error / self.evaluated
                if self.evaluated else None
            ),
            "shadow_mae": (
                self.total_shadow_error / self.evaluated
                if self.evaluated else None
            ),
            "coverage": (
                self.covered / self.interval_count
                if self.interval_count else None
            ),
            "fallback_count": self.fallback_count,
            "evaluated": self.evaluated
        }

