"""Show-and-teach visual inspection: few-shot anomaly detection on the T3 Gemstone O1.

Core package. Depends only on numpy, onnxruntime and OpenCV so it runs unchanged on the
board and on the training PC.
"""

from .config import Config
from .memory import MemoryBank, min_sq_dists
from .metrics import auroc, percentile
from .scoring import anomaly_map, image_score

__all__ = ["Config", "MemoryBank", "min_sq_dists", "auroc", "percentile", "anomaly_map", "image_score"]
__version__ = "0.1.0"
