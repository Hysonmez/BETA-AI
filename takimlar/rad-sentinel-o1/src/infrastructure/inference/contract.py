"""ONNX dışa aktarımı ile çalışma zamanının paylaştığı sabitler ve dosya özeti."""

from hashlib import sha256
import json
from math import prod
from pathlib import Path

from ...application.features import INPUT_SHAPE


ROOT = Path(__file__).resolve().parents[3]
MODEL = Path("model/rad_sentinel.onnx")
METADATA = Path("model/metadata.json")
PREPROCESSING = Path("configs/preprocessing.json")
DEFAULT_ARTIFACTS = Path("model/tidl_artifacts")
CPU_PROVIDER = "CPUExecutionProvider"
TIDL_PROVIDER = "TIDLExecutionProvider"
MODEL_VERSION = "1.0.0"
OPSET = 17
INPUT_NAME = "features"
OUTPUT_NAME = "logits"
INPUT_SIZE = (1, prod(INPUT_SHAPE))
OUTPUT_SIZE = (1, 5)
CONTRACT_KEY = "rad_sentinel.contract"


def preprocessing_digest(root: Path, path: Path = PREPROCESSING) -> str:
    # Aşama 7'deki gibi Windows ve Linux satır sonlarını LF olarak karşılaştır.
    return sha256((root / path).read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def canonical(data: dict) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def manifest(contract: dict, payload: bytes) -> dict:
    return {**contract, "model_size_bytes": len(payload), "sha256": sha256(payload).hexdigest()}
