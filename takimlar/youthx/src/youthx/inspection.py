"""White balance and local defect regions for the live preview."""
from dataclasses import dataclass

import numpy as np

from youthx.camera import RGB_LEVELS


@dataclass(frozen=True)
class Region:
    left: int
    top: int
    right: int
    bottom: int
    contrast: float
    signal: str = "dark"


class WhiteBalance:
    def __init__(self):
        self.gains = None
        self.table = None
        self.frames = 0

    def render(self, samples):
        if self.frames % 8 == 0:
            height, width = samples.shape[:2]
            reference = samples[height // 8:height * 7 // 8:4, width // 4:width * 3 // 4:4]
            green = reference[..., 1]
            low, high = np.percentile(green, (65, 95))
            good = (green >= max(low, 384)) & (green <= high) & (reference.max(axis=2) < 4000)
            if good.sum() >= 16:
                levels = np.maximum(np.median(reference[good], axis=0) - 256, 64)
                gains = np.clip(levels[1] / levels, 0.5, 3.5)
                self.gains = gains if self.gains is None else 0.7 * self.gains + 0.3 * gains
                values = np.arange(4096, dtype=np.float32)[:, None] - 256
                indices = np.clip(values * self.gains + 256, 0, 4095).astype(np.uint16)
                self.table = RGB_LEVELS[indices]
        self.frames += 1
        if self.table is None:
            return RGB_LEVELS[samples & 4095]
        # A single table index per sample avoids a broadcast channel index.
        rgb = np.empty(samples.shape, np.uint8)
        for channel in range(3):
            rgb[..., channel] = self.table[samples[..., channel] & 4095, channel]
        return rgb


def _mean_along(values, radius, axis):
    moved = np.moveaxis(values, axis, -1)
    padded = np.pad(moved, [(0, 0)] * (moved.ndim - 1) + [(radius + 1, radius)], mode="edge")
    sums = np.cumsum(padded, axis=-1, dtype=np.float32)
    size = 2 * radius + 1
    return np.moveaxis((sums[..., size:] - sums[..., :-size]) / size, -1, axis)


def material_bounds(gray):
    width = gray.shape[1]
    columns = np.median(gray[::3], axis=0)
    columns = _mean_along(columns, 2, 0)
    middle = np.median(columns[width // 4:width * 3 // 4])

    def edge(profile):
        border = np.median(profile[:max(4, width // 16)])
        if abs(border - middle) < max(0.12, middle * 0.20):
            return 3
        near_material = np.abs(profile[:width // 4] - middle) < abs(border - middle) * 0.50
        starts = np.flatnonzero(near_material[:-4] & near_material[4:])
        return min(int(starts[0]) + 9, width // 4) if len(starts) else 3

    return edge(columns), width - edge(columns[::-1])


def _regions(mask, strength, minimum):
    # Join overlapping horizontal runs in adjacent rows with 8-connectivity.
    transitions = np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1)
    row_numbers, columns = np.nonzero(transitions)
    if not len(columns):
        return []
    starts, ends = columns[::2], columns[1::2]
    widths = ends - starts
    offsets = np.concatenate((np.array([0]), np.cumsum(widths[:-1])))
    peaks = np.maximum.reduceat(strength[mask], offsets)
    runs = list(zip(row_numbers[::2].tolist(), starts.tolist(), ends.tolist(), peaks.tolist()))
    parents = list(range(len(runs)))
    previous = []
    current = []
    previous_row = -2
    first = 0

    def root(label):
        while label != parents[label]:
            parents[label] = parents[parents[label]]
            label = parents[label]
        return label

    for label, (row, left, right, _) in enumerate(runs):
        if row != previous_row:
            previous, current = (current if row == previous_row + 1 else []), []
            previous_row = row
            first = 0
        while first < len(previous) and previous[first][1] < left:
            first += 1
        for prior_left, _, prior_label in previous[first:]:
            if prior_left > right:
                break
            parents[root(prior_label)] = root(label)
        current.append((left, right, label))

    groups = {}
    for label, (row, left, right, contrast) in enumerate(runs):
        label = root(label)
        group = groups.get(label)
        if group is None:
            groups[label] = [left, row, right, row + 1, right - left, contrast]
        else:
            group[0] = min(group[0], left)
            group[2] = max(group[2], right)
            group[3] = row + 1
            group[4] += right - left
            group[5] = max(group[5], contrast)

    return [
        Region(int(left), int(top), int(right), int(bottom), peak)
        for left, top, right, bottom, area, peak in groups.values()
        if area >= 12 and max(right - left, bottom - top) >= 5 and peak >= minimum
    ]


def locate_defects(rgb, sensitivity=0.55, *, faint_stains=False):
    gray = (0.24 * rgb[..., 0].astype(np.float32) + 0.62 * rgb[..., 1] + 0.14 * rgb[..., 2]) / 255
    left, right = material_bounds(gray)
    material = gray[:, left:right]
    softened = _mean_along(_mean_along(material, 1, 1), 1, 0)
    across = _mean_along(softened, 23, 1)
    along = _mean_along(softened, 18, 0)
    row_level = np.median(softened[:, ::3], axis=1, keepdims=True)
    dark = np.minimum(np.maximum(across, along) - softened, row_level - softened)
    light = np.minimum(softened - np.minimum(across, along), softened - row_level)
    noise = np.median(np.abs(material[::3, ::3] - softened[::3, ::3]))
    minimum = max(0.060, 4.5 * float(noise)) * (0.5 + sensitivity / 1.10)
    detections = []
    for strength, signal in ((dark, "dark"), (light, "light")):
        pieces = _regions(strength > minimum * 0.60, strength, minimum)
        detections.extend(Region(box.left + left, box.top, box.right + left, box.bottom, box.contrast, signal)
                          for box in pieces)

    # A color stain can keep almost the same brightness as the surrounding fabric.
    patch = rgb[:, left:right].astype(np.float32) / 255
    opponent = patch[..., (0, 2)] - patch[..., 1, None]
    opponent = _mean_along(_mean_along(opponent, 1, 1), 1, 0)
    reference = np.median(opponent[:, ::3], axis=1, keepdims=True)
    nearby = _mean_along(opponent, 22, 1)
    distance = np.minimum(np.max(np.abs(opponent - reference), axis=2),
                          np.max(np.abs(opponent - nearby), axis=2))
    color_minimum = minimum * 1.10
    for box in _regions(distance > color_minimum * 0.48, distance, color_minimum):
        chroma = Region(box.left + left, box.top, box.right + left, box.bottom, box.contrast, "color")
        if not any(_overlap(chroma, other) for other in detections):
            detections.append(chroma)

    horizontal = np.abs(np.diff(material, axis=1, prepend=material[:, :1]))
    vertical = np.abs(np.diff(material, axis=0, prepend=material[:1]))
    texture = _mean_along(_mean_along((horizontal + vertical) * 0.5, 3, 1), 3, 0)
    row_texture = np.median(texture[:, ::3], axis=1, keepdims=True)
    local_texture = _mean_along(texture, 40, 1)
    deviation = np.maximum(
        np.minimum(texture - row_texture, texture - local_texture),
        np.minimum(row_texture - texture, local_texture - texture),
    )
    texture_minimum = max(0.014, 0.46 * float(np.median(row_texture)))
    for box in _regions(deviation > texture_minimum * 0.70, deviation, texture_minimum):
        if (box.right - box.left) * (box.bottom - box.top) < 64:
            continue
        changed = Region(box.left + left, box.top, box.right + left, box.bottom, box.contrast, "texture")
        if not any(_overlap(changed, other, padding=6) for other in detections):
            detections.append(changed)

    if faint_stains:
        wide_across = _mean_along(softened, 47, 1)
        wide_along = _mean_along(softened, 40, 0)
        shade = np.maximum(wide_across, wide_along) - softened
        floor = max(0.031, minimum * 0.52)
        for box in _regions(shade > floor * 0.48, shade, floor):
            width, height = box.right - box.left, box.bottom - box.top
            if (width * height < 100 or height > 0.82 * material.shape[0] or
                    width > 0.62 * material.shape[1] or box.left < 3 or box.right > material.shape[1] - 3):
                continue
            detections.append(Region(box.left + left, box.top, box.right + left, box.bottom,
                                     box.contrast, "faint_stain"))
    return sorted(detections, key=lambda box: (box.top, box.left)), (left, right)


def _overlap(first, second, padding=0):
    width = max(0, min(first.right, second.right + padding) - max(first.left, second.left - padding))
    height = max(0, min(first.bottom, second.bottom + padding) - max(first.top, second.top - padding))
    smaller = min((box.right - box.left) * (box.bottom - box.top) for box in (first, second))
    return width * height >= 0.45 * smaller


def box_iou(first, second):
    width = max(0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0, min(first[3], second[3]) - max(first[1], second[1]))
    overlap = width * height
    area = sum((box[2] - box[0]) * (box[3] - box[1]) for box in (first, second))
    return overlap / (area - overlap)
