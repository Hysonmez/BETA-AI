"""Local camera examples and reference-based fabric and defect recognition."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np

from youthx.camera import PREVIEW_HEIGHT, PREVIEW_WIDTH
from youthx.inspection import Region, box_iou, locate_defects

LABELS = {
    "fabric": "Temiz hedef kumaş",
    "background": "Kumaş yok / yabancı yüzey",
    "oil": "Yağ lekesi",
    "discoloration": "Kir / renk lekesi",
    "scratch": "Çizik / iplik izi",
    "hole": "Delik / yırtık",
    "texture": "Dokuma / doku bozukluğu",
    "foreign_object": "Kumaş üzerindeki yabancı cisim",
    "other": "Diğer kusur",
}
SCENE_LABELS = ("fabric", "background")
DEFECT_LABELS = tuple(label for label in LABELS if label not in SCENE_LABELS)
STAIN_LABELS = ("oil", "discoloration")
MIN_EXAMPLES = 3


@dataclass(frozen=True)
class Photo:
    pixels: np.ndarray
    label: str
    group: str
    box: tuple[int, int, int, int] | None = None
    source: str = "camera"


def _validate(photo):
    if (photo.label not in LABELS or not photo.group.strip() or len(photo.group) > 80 or
            photo.source not in ("camera", "synthetic")):
        raise ValueError("Geçerli etiket ve numune kimliği gerekli.")
    if photo.pixels.shape != (PREVIEW_HEIGHT, PREVIEW_WIDTH, 3) or photo.pixels.dtype != np.uint8:
        raise ValueError("Geçersiz RGB fotoğraf biçimi.")
    if photo.label in SCENE_LABELS:
        if photo.box is not None:
            raise ValueError("Yüzey etiketi tüm fotoğrafa uygulanır.")
        return
    if photo.box is None or len(photo.box) != 4:
        raise ValueError("Bu etiket için görüntüdeki bir kusur kutusunu seçin.")
    left, top, right, bottom = photo.box
    if not (0 <= left < right <= PREVIEW_WIDTH and 0 <= top < bottom <= PREVIEW_HEIGHT):
        raise ValueError("Kusur kutusu görüntü sınırları dışında.")


def save_photo(directory, photo, *, sequence=None):
    _validate(photo)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    captured = datetime.now(timezone.utc)
    path = directory / f"{captured:%Y%m%dT%H%M%S}-{uuid4().hex[:12]}.npz"
    with NamedTemporaryFile(dir=directory, prefix=".capture-", delete=False) as output:
        temp = Path(output.name)
        try:
            np.savez_compressed(
                output, pixels=photo.pixels, label=photo.label, group=photo.group,
                box=np.array(photo.box or (), dtype=np.int16), source=photo.source,
                captured=captured.isoformat(), sequence=-1 if sequence is None else sequence,
            )
            output.flush()
            os.fsync(output.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return path


def load_photos(directory, source="camera"):
    for path in sorted(directory.glob("*.npz")):
        try:
            with np.load(path, allow_pickle=False) as data:
                origin = str(data["source"].item())
                if origin != source:
                    continue
                box = tuple(map(int, data["box"]))
                photo = Photo(data["pixels"], str(data["label"].item()), str(data["group"].item()),
                              box or None, origin)
            _validate(photo)
        except (OSError, ValueError, KeyError) as error:
            raise ValueError(f"Fotoğraf okunamadı: {path.name}") from error
        yield photo


def _gray(pixels):
    return 0.24 * pixels[..., 0] + 0.62 * pixels[..., 1] + 0.14 * pixels[..., 2]


def _scene_features(rgb):
    height, width, _ = rgb.shape
    center = rgb[height // 8:height * 7 // 8, width // 5:width * 4 // 5]
    gray = _gray(center[::3, ::3].astype(np.float32) / 255)
    right = _gray(center[::3, 1::3].astype(np.float32) / 255)
    below = _gray(center[1::3, ::3].astype(np.float32) / 255)
    horizontal = np.abs(right - gray[:, :right.shape[1]])
    vertical = np.abs(below - gray[:below.shape[0]])
    gradients = np.concatenate((horizontal.ravel(), vertical.ravel()))
    chroma = np.median(center[::4, ::4].astype(np.float32) / 255, axis=(0, 1))
    return np.array([
        np.median(gray) / 0.19,
        (chroma[0] - chroma[1]) / 0.13,
        (chroma[2] - chroma[1]) / 0.13,
        np.log1p(100 * np.median(gradients)) / 0.52,
        np.log1p(100 * np.percentile(gradients, 80)) / 0.62,
        np.log((np.median(horizontal) + 0.007) /
               (np.median(vertical) + 0.007)) / 0.50,
    ], dtype=np.float32)


def region_bounds(region):
    return region.left, region.top, region.right, region.bottom


def _defect_features(rgb, box):
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    margin = max(6, min(16, max(width, height) // 3))
    y0, y1 = max(0, top - margin), min(rgb.shape[0], bottom + margin)
    x0, x1 = max(0, left - margin), min(rgb.shape[1], right + margin)
    neighborhood = rgb[y0:y1, x0:x1]
    ring = np.ones(neighborhood.shape[:2], dtype=bool)
    ring[top - y0:bottom - y0, left - x0:right - x0] = False
    outside = neighborhood[ring]
    surface = np.median(outside if len(outside) else neighborhood.reshape(-1, 3), axis=0)
    # A hand-drawn box and a detected box can have different padding. Estimate
    # the mark's own shape and measure transitions across its visible boundary.
    expanded = rgb[max(0, top - 2):bottom + 2, max(0, left - 2):right + 2].astype(np.float32) / 255
    difference = expanded - surface / 255
    strength = np.max(np.abs(difference), axis=2)
    inside = rgb[top:bottom, left:right].astype(np.float32) / 255 - surface / 255
    peak = np.percentile(np.max(np.abs(inside), axis=2), 75)
    strongest = difference[strength >= peak]
    red, green, blue = np.median(strongest, axis=0) if len(strongest) else (0, 0, 0)
    foreground = strength >= max(0.045, peak * 0.52)
    rows, columns = np.nonzero(foreground)
    gray = _gray(expanded)
    edges = [np.abs(np.diff(gray, axis=axis))[np.diff(foreground, axis=axis)] for axis in (0, 1)]
    gradients = np.concatenate(edges)
    gradient = np.median(gradients) if len(gradients) else 0
    patch_gray = _gray(neighborhood.astype(np.float32) / 255)
    detail = (np.abs(np.diff(patch_gray, axis=0, prepend=patch_gray[:1])) +
              np.abs(np.diff(patch_gray, axis=1, prepend=patch_gray[:, :1]))) * 0.5
    texture_change = float(detail[~ring].mean() - detail[ring].mean()) if len(outside) else 0.0
    if len(rows):
        width, height = int(columns.max() - columns.min() + 1), int(rows.max() - rows.min() + 1)
    return np.array([
        np.log(max(width, height) / min(width, height)) / 0.74,
        _gray(np.array([red, green, blue])) / 0.18,
        (red - green) / 0.10,
        (blue - green) / 0.10,
        min(1.5, gradient / max(0.05, peak)) / 0.35,
        len(rows) / (width * height * 0.26),
        texture_change / 0.04,
    ], dtype=np.float32)


def _distance(samples, feature):
    return float(np.sqrt(np.mean((samples - feature) ** 2, axis=1)).min())


def _exposure_distance(samples, feature, levels):
    # Allow a bounded illumination shift for both competing surfaces.
    # Preserve chroma and the three directional texture measurements.
    delta = samples - feature
    delta[:, 0] = np.maximum(np.abs(delta[:, 0]) - levels / (255 * .19), 0)
    return float(np.sqrt(np.mean(delta ** 2, axis=1)).min())


def _clean_regions(pixels):
    regions, _ = locate_defects(pixels, faint_stains=True)
    return [(region_bounds(region), _defect_features(pixels, region_bounds(region))) for region in regions]


@dataclass(frozen=True)
class Defect:
    region: Region
    kind: str
    matched: bool = False
    score: float | None = None

    @property
    def label(self):
        if self.matched:
            return f"{LABELS[self.kind]} adayı"
        return {
            "line": "Çizgisel iz",
            "stain": "Leke / renk farkı",
            "dark": "Koyu bölge",
            "light": "Açık bölge",
            "texture": "Doku değişimi",
        }[self.kind]


class ReferenceModel:
    def __init__(self, photos=()):
        references = {label: [] for label in LABELS}
        marked_fabric = []
        self.clean_regions = []
        for photo in photos:
            references[photo.label].append(self._features(photo))
            if photo.label in DEFECT_LABELS:
                marked_fabric.append(_scene_features(photo.pixels))
            elif photo.label == "fabric":
                self.clean_regions.extend(_clean_regions(photo.pixels))
        self.references = {label: np.stack(values) for label, values in references.items() if values}
        self.marked_fabric = np.stack(marked_fabric) if marked_fabric else None

    @staticmethod
    def _features(photo):
        if photo.label in SCENE_LABELS:
            return _scene_features(photo.pixels)
        return _defect_features(photo.pixels, photo.box)

    def count(self, label):
        return len(self.references.get(label, ()))

    def learned(self, photo):
        _validate(photo)
        model = ReferenceModel()
        model.references = self.references.copy()
        model.marked_fabric = self.marked_fabric
        model.clean_regions = self.clean_regions
        feature = self._features(photo)[None, :]
        previous = self.references.get(photo.label)
        model.references[photo.label] = feature if previous is None else np.concatenate((previous, feature))
        if photo.label in DEFECT_LABELS:
            surface = _scene_features(photo.pixels)[None, :]
            model.marked_fabric = (surface if self.marked_fabric is None else
                                   np.concatenate((self.marked_fabric, surface)))
        elif photo.label == "fabric":
            model.clean_regions = self.clean_regions + _clean_regions(photo.pixels)
        return model

    @property
    def ready(self):
        return all(self.count(label) >= MIN_EXAMPLES for label in SCENE_LABELS)

    def target(self, rgb):
        if not self.ready:
            return "setup"
        feature = _scene_features(rgb)
        fabric = _distance(self.references["fabric"], feature)
        if self.marked_fabric is not None:
            fabric = min(fabric, _distance(self.marked_fabric, feature))
        background = _distance(self.references["background"], feature)
        margin = max(0.035, 0.20 * max(fabric, background))
        if fabric <= 1.25 and fabric + margin < background:
            return "fabric"
        if background <= 1.25 and background + margin < fabric:
            return "foreign"
        if 0.24 < feature[0] * .19 < .90:
            # Only retry ambiguous frames. Never override a foreign decision.
            adjusted = _exposure_distance(self.references["fabric"], feature, 48)
            if self.marked_fabric is not None:
                adjusted = min(adjusted, _exposure_distance(self.marked_fabric, feature, 48))
            # Give a matching background texture a veto even in stronger light.
            other = _exposure_distance(self.references["background"], feature, 96)
            if adjusted < .35 and adjusted + max(.035, .20 * other) < other:
                return "fabric"
        return "unknown"

    def describe(self, rgb, region, *, features=None):
        labels = STAIN_LABELS if region.signal == "faint_stain" else DEFECT_LABELS
        candidates = [label for label in labels
                      if (label == "texture") == (region.signal == "texture") and self.count(label) >= MIN_EXAMPLES]
        if candidates:
            if features is None:
                features = _defect_features(rgb, region_bounds(region))
            distances = sorted((_distance(self.references[label], features), label) for label in candidates)
            distance, label = distances[0]
            if distance <= 0.65 and (len(distances) == 1 or distances[1][0] - distance >= 0.16):
                return Defect(region, label, matched=True)

        if region.signal == "texture":
            return Defect(region, "texture")
        if region.signal == "faint_stain":
            return Defect(region, "stain")
        width, height = region.right - region.left, region.bottom - region.top
        if max(width, height) >= 4 * min(width, height):
            return Defect(region, "line")
        if region.signal == "color" or (width * height >= 36 and region.contrast < 0.15):
            return Defect(region, "stain")
        return Defect(region, "light" if region.signal == "light" else "dark")

    def inspect(self, rgb, sensitivity=0.55):
        use_stains = any(self.count(label) >= MIN_EXAMPLES for label in STAIN_LABELS)
        regions, bounds = locate_defects(rgb, sensitivity, faint_stains=use_stains)
        detections = []
        for region in sorted(regions, key=lambda item: item.signal == "faint_stain"):
            box = region_bounds(region)
            comparable = [features for previous, features in self.clean_regions if box_iou(previous, box) >= 0.50]
            features = None
            if comparable:
                features = _defect_features(rgb, box)
                if _distance(np.stack(comparable), features) <= 0.28:
                    continue
            candidate = self.describe(rgb, region, features=features)
            if region.signal == "faint_stain":
                if not candidate.matched or any(hit.kind == candidate.kind and
                                                box_iou(region_bounds(hit.region), box) >= 0.45
                                                for hit in detections):
                    continue
            detections.append(candidate)
        return sorted(detections, key=lambda hit: (hit.region.top, hit.region.left)), bounds
