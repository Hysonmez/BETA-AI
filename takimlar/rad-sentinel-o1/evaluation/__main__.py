"""Bash ile verilen yolları kullanır. Jüri dizinine kendiliğinden yönelmez."""

from collections.abc import Sequence
import json
import os
from pathlib import Path
import platform
import sys

from runtime.config import RuntimeConfig
from runtime.runner import load_engine, model_info


def main(argv: Sequence[str]) -> int:
    stage = "environment"
    try:
        if len(argv) != 2 or not all(arg.strip() for arg in argv):
            raise ValueError("TEST_SETI ve CIKTI_DIZINI yolları gerekli.")
        if not Path(os.environ["TAKIM_DIZINI"]).samefile(Path(__file__).resolve().parents[1]):
            raise ValueError("TAKIM_DIZINI ile değerlendirme modülü uyuşmuyor.")
        dataset, destination = map(Path, argv)
        stage = "model_load"
        engine = load_engine(RuntimeConfig.load(None, {}))
        import numpy as np
        import onnxruntime as ort
        from .jury_evaluator import EvaluationError, evaluate
        from .reports import output_directory, publish

        stage = "output"
        destination = output_directory(destination, dataset)
        stage = "evaluation"
        result = evaluate(dataset, engine)
        stage = "publish"
        publish(destination, result, {
            "data_origin": "synthetic",
            "model": model_info(engine),
            "environment": {
                "os": platform.system(), "machine": platform.machine(),
                "python": platform.python_version(), "numpy": np.__version__,
                "onnxruntime": ort.__version__,
            },
        })
        return 0
    except Exception as error:
        report = {"status": "error", "stage": stage, "message": str(error)}
        if stage == "evaluation" and isinstance(error, EvaluationError):
            report.update(error.counts)
        print("RAD-SENTINEL O1", json.dumps(report, allow_nan=False), file=sys.stderr)
        return 2 if stage == "environment" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
