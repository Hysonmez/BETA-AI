"""Scene configuration: model, classes and risk thresholds in one YAML file.

Everything tunable at the venue lives in configs/scene.<name>.yaml so the board
never needs a code change. Loading is strict on purpose -- a typo in a class name
should fail loudly at start-up, not silently disable a class.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


class ConfigError(ValueError):
    """Raised when a scene file is malformed or inconsistent."""


@dataclass(frozen=True)
class ModelConfig:
    path: str
    imgsz: int = 640
    conf: float = 0.35
    iou: float = 0.45
    providers: tuple[str, ...] = ("CPUExecutionProvider",)
    # Optional TIDL split-model support: the compiled TIDL graph plus a CPU
    # post-processing ONNX for the tail layers TIDL cannot execute safely.
    postproc: str | None = None
    artifacts: str | None = None
    debug_level: int = 0


@dataclass(frozen=True)
class RiskConfig:
    """Thresholds for turning detections into a warning.

    growth_threshold is relative bbox-height growth per second. For a bbox that
    tracks an object's silhouette, h ~ 1/d, so dh/dt / h equals closing speed
    divided by distance -- and its reciprocal is the time to contact.
    """

    act_on: tuple[str, ...] = ("chair", "table", "potted_plant", "box", "bag")
    ignore: tuple[str, ...] = ()
    growth_threshold: float = 0.08
    ttc_warn_s: float = 3.0
    window_s: float = 1.0
    confirm_frames: int = 3
    clear_frames: int = 6
    min_hits: int = 2


@dataclass(frozen=True)
class SceneConfig:
    name: str
    model: ModelConfig
    risk: RiskConfig
    zone_polygon: tuple[tuple[float, float], ...]
    class_names: tuple[str, ...]
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    fps: int = 30

    @property
    def zone_xy(self) -> list[tuple[float, float]]:
        return list(self.zone_polygon)

    def class_index(self, name: str) -> int:
        try:
            return self.class_names.index(name)
        except ValueError as exc:
            raise ConfigError(f"class {name!r} is not in class_names") from exc


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ConfigError(message)


def load_scene(path: str | Path) -> SceneConfig:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"scene file not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    _require(isinstance(raw, dict), f"{path}: expected a mapping at the top level")

    model_raw = raw.get("model") or {}
    _require("path" in model_raw, f"{path}: model.path is required")
    postproc = model_raw.get("postproc")
    artifacts = model_raw.get("artifacts")
    model = ModelConfig(
        path=str(model_raw["path"]),
        imgsz=int(model_raw.get("imgsz", 640)),
        conf=float(model_raw.get("conf", 0.35)),
        iou=float(model_raw.get("iou", 0.45)),
        providers=tuple(model_raw.get("providers", ["CPUExecutionProvider"])),
        postproc=str(postproc) if postproc else None,
        artifacts=str(artifacts) if artifacts else None,
        debug_level=int(model_raw.get("debug_level", 0)),
    )

    names = raw.get("class_names") or []
    _require(len(names) >= 1, f"{path}: class_names must list the model's classes")
    names = tuple(str(n) for n in names)

    risk_raw = raw.get("risk") or {}
    risk = RiskConfig(
        act_on=tuple(risk_raw.get("act_on", ("chair", "table", "potted_plant", "box", "bag"))),
        ignore=tuple(risk_raw.get("ignore", ())),
        growth_threshold=float(risk_raw.get("growth_threshold", 0.08)),
        ttc_warn_s=float(risk_raw.get("ttc_warn_s", 3.0)),
        window_s=float(risk_raw.get("window_s", 1.0)),
        confirm_frames=int(risk_raw.get("confirm_frames", 3)),
        clear_frames=int(risk_raw.get("clear_frames", 6)),
        min_hits=int(risk_raw.get("min_hits", 2)),
    )

    unknown = [c for c in risk.act_on if c not in names]
    _require(not unknown, f"{path}: act_on names not in class_names: {unknown}")
    unknown = [c for c in risk.ignore if c not in names]
    _require(not unknown, f"{path}: ignore names not in class_names: {unknown}")
    _require(risk.growth_threshold > 0, f"{path}: risk.growth_threshold must be positive")

    zone_raw = raw.get("zone_polygon") or []
    _require(len(zone_raw) >= 3, f"{path}: zone_polygon needs at least 3 points")
    zone = []
    for point in zone_raw:
        _require(isinstance(point, (list, tuple)) and len(point) == 2,
                 f"{path}: zone_polygon points must be [x, y]")
        x, y = float(point[0]), float(point[1])
        _require(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0,
                 f"{path}: zone_polygon coordinates are normalised 0-1, got {x}, {y}")
        zone.append((x, y))

    camera_raw = raw.get("camera") or {}

    return SceneConfig(
        name=str(raw.get("name", path.stem)),
        model=model,
        risk=risk,
        zone_polygon=tuple(zone),
        class_names=names,
        camera_index=int(camera_raw.get("index", 0)),
        frame_width=int(camera_raw.get("width", 1280)),
        frame_height=int(camera_raw.get("height", 720)),
        fps=int(camera_raw.get("fps", 30)),
    )
