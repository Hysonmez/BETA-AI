"""Configuration shared by the board and the training PC."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

# Keys of model/model.json that override Config fields (they depend on the network).
MODEL_KEYS = ("input_size", "emb_dim", "map_size", "mean", "std")


@dataclass(frozen=True)
class Config:
    input_size: int = 256
    emb_dim: int = 128
    map_size: int = 32                 # input_size / 8
    mean: tuple = (0.485, 0.456, 0.406)
    std: tuple = (0.229, 0.224, 0.225)
    bank_max: int = 4096
    bank_policy: str = "novelty"       # all | random | novelty
    topk: int = 10                     # patches averaged for the image score
    blur_sigma: float = 1.0            # Gaussian blur on the map (in map cells)
    calib_images: int = 5              # last N taught images set the threshold
    threshold_sigma: float = 3.0
    seed: int = 0

    @classmethod
    def from_model_json(cls, path, **overrides) -> "Config":
        """Reads the network-dependent fields from model.json; other fields keep defaults."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        kwargs = {k: (tuple(data[k]) if k in ("mean", "std") else data[k]) for k in MODEL_KEYS if k in data}
        kwargs.update(overrides)
        return cls(**kwargs)

    def replace(self, **changes) -> "Config":
        return dataclasses.replace(self, **changes)
