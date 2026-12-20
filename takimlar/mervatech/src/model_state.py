import json
import math
import hashlib
from pathlib import Path
from datetime import datetime, timezone


def config_hash(engine):
    data = json.dumps(
        engine.config, sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def save_state(engine, filename):
    path = Path(filename)

    state = {
        "schema_version": 1,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "config_hash": config_hash(engine),
        "horizon": engine.horizon,
        "weights": list(engine.online.weights),
        "bias": engine.online.bias,
        "ensemble_errors": dict(engine.ensemble.errors),
        "session_evaluated": engine.evaluated
    }

    temporary = path.with_suffix(path.suffix + ".tmp")

    temporary.write_text(
        json.dumps(state, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    temporary.replace(path)

    return path


def load_state(engine, filename):
    path = Path(filename)

    state = json.loads(
        path.read_text(encoding="utf-8")
    )

    if state["schema_version"] != 1:
        raise ValueError("Unsupported state version")

    if state["config_hash"] != config_hash(engine):
        raise ValueError("Incompatible model configuration")

    if state["horizon"] != engine.horizon:
        raise ValueError("Incompatible prediction horizon")

    weights = state["weights"]
    bias = state["bias"]
    errors = state["ensemble_errors"]

    if len(weights) != len(engine.online.weights):
        raise ValueError("Invalid weight count")

    if not all(math.isfinite(w) for w in weights):
        raise ValueError("Invalid weights")

    if not math.isfinite(bias):
        raise ValueError("Invalid bias")

    if set(errors) != set(engine.ensemble.names):
        raise ValueError("Invalid ensemble models")

    if not all(
        math.isfinite(v) and v >= 0
        for v in errors.values()
    ):
        raise ValueError("Invalid ensemble errors")

    engine.online.weights = list(weights)
    engine.online.bias = bias
    engine.ensemble.errors = dict(errors)

    return state
