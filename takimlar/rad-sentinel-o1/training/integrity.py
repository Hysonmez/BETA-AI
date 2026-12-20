"""Diskteki kayıtların kökenini, etiketlerini ve kümeler arası ayrımı doğrular."""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import combinations
import json
from pathlib import Path

from simulation.engine import Sample, parse_timestamp
from simulation.files import read_samples
from src.application.features import FEATURE_NAMES, extract_features

from .sessions import LABELS, SPLITS, STRIDE, WINDOW, WINDOWS_PER_SESSION, sessions, windows
from .storage import LOCAL, REPORT, ROOT, read_index, read_window, source_path, split_path


@dataclass
class Identities:
    sessions: set[str] = field(default_factory=set)
    seeds: set[int] = field(default_factory=set)
    measurements: set[tuple] = field(default_factory=set)
    inputs: set[tuple] = field(default_factory=set)

    def add_record(self, sample: Sample) -> None:
        # Ad, zaman veya sıra değişse bile aynı ölçümün kopyası bulunabilsin.
        self.measurements.add((sample.temperature_c, sample.humidity_pct, sample.pressure_hpa))


def check_separation(groups: dict[str, Identities]) -> dict:
    counts = {}
    for left, right in combinations(groups, 2):
        pair = {}
        for kind in ("sessions", "seeds", "measurements", "inputs"):
            collisions = getattr(groups[left], kind) & getattr(groups[right], kind)
            if collisions:
                raise ValueError(f"{left}/{right} kesişimi: {kind} ({len(collisions)})")
            pair[kind] = len(collisions)
        counts[f"{left}_{right}"] = pair
    return counts


def observed_label(window: tuple[Sample, ...]) -> str:
    """Sadece veri denetiminde gözlenen bozulmayı üretim planından bağımsız doğrular."""
    pairs = list(zip(window, window[1:]))
    steps = [b.sequence - a.sequence for a, b in pairs]
    times = [
        (parse_timestamp(b.timestamp) - parse_timestamp(a.timestamp)).total_seconds()
        for a, b in pairs
    ]
    bad_types = sum(isinstance(row.temperature_c, str) for row in window)
    normal = [1] * (WINDOW - 1)
    if steps == times == normal:
        if bad_types == 0:
            return "valid_record"
        if bad_types == 1:
            return "invalid_format"
    elif bad_types == 0:
        if steps == times and sorted(steps) == [*normal[:-1], 2]:
            return "missing_record"
        if steps == times and sorted(steps) == [0, *normal[:-1]]:
            left, right = pairs[steps.index(0)]
            if left == right:
                return "duplicate_record"
        if steps == normal and sorted(times) == [-1, *normal[:-2], 3]:
            if times.index(3) == times.index(-1) + 1:
                return "timestamp_inconsistent"
    raise ValueError("Pencere tek bir tanımlı kayıt bütünlüğü senaryosuna uymuyor.")


def verified_development_windows(
    root: Path, seed: int, split: str
) -> Iterator[tuple[tuple[Sample, ...], int]]:
    """Kayıt ve hedefin aynı oturumdan geldiğini doğrular. Jüri dizinini açmaz."""
    if split not in ("train", "validation"):
        raise ValueError("Yalnızca train ve validation kullanılabilir.")
    directory = split_path(root, split)
    targets = read_index(directory)
    group = "eğitim" if split == "train" else "doğrulama"
    for session in sessions(seed):
        if session.split != split:
            continue
        original = tuple(session.simulator().generate(STRIDE * WINDOWS_PER_SESSION))
        for name, expected_target, expected in windows(session, original):
            target = targets.pop(name, None)
            if target != expected_target:
                raise ValueError(f"{name} örneği eksik veya hedefi hatalı.")
            records = read_window(directory, name)
            if records != expected:
                raise ValueError(f"{name} {group} oturumuyla eşleşmiyor.")
            yield records, target
    if targets:
        raise ValueError(f"{split} oturumları dışında kalan dosya var.")


def verified_training_windows(root: Path, seed: int) -> Iterator[tuple[Sample, ...]]:
    """Ölçek hesabı yalnızca doğrulanmış eğitim gözlemlerini alır."""
    for records, _ in verified_development_windows(root, seed, "train"):
        yield records


def inspect_dataset(root: Path, seed: int) -> dict:
    groups = {split: Identities() for split in SPLITS}
    targets = {split: read_index(split_path(root, split)) for split in SPLITS}
    stats = {}
    for split, labels in targets.items():
        distribution = Counter(LABELS[target] for target in labels.values())
        expected_count = SPLITS[split] * WINDOWS_PER_SESSION
        if len(labels) != expected_count or set(distribution) != set(LABELS):
            raise ValueError(f"{split} örnek sayısı veya sınıf kapsamı uyuşmuyor.")
        stats[split] = {
            "examples": len(labels),
            "class_counts": {label: distribution[label] for label in LABELS},
            "sessions": [],
        }

    plan = list(sessions(seed))
    expected_paths = {source_path(root, session) for session in plan}
    if set((root / LOCAL / "originals").rglob("*.csv")) != expected_paths:
        raise ValueError("Özgün oturum dosyaları eksik veya fazladan dosya var.")
    for session in plan:
        split = session.split
        group = groups[split]
        group.sessions.add(session.name)
        group.seeds.add(session.seed)
        stats[split]["sessions"].append({
            "id": session.name, "seed": session.seed, "start": session.start.isoformat(),
            "first_example": session.number * WINDOWS_PER_SESSION + 1,
            "examples": WINDOWS_PER_SESSION,
        })
        original = tuple(read_samples(source_path(root, session)))
        expected = session.simulator().generate(STRIDE * WINDOWS_PER_SESSION)
        if original != tuple(expected):
            raise ValueError(f"Özgün oturum yeniden üretilemedi: {session.name}")
        for row in original:
            group.add_record(row)
        for name, target, expected_window in windows(session, original):
            if targets[split].pop(name, None) != target:
                raise ValueError(f"{name} hatalı etikete veya yanlış kümeye sahip.")
            window = read_window(split_path(root, split), name)
            if observed_label(window) != LABELS[target]:
                raise ValueError(f"{name} etiketi gözlenen kayıt bütünlüğünü yansıtmıyor.")
            if window != expected_window:
                raise ValueError(f"{name} özgün oturum ve hata planıyla eşleşmiyor.")
            for row in window:
                group.add_record(row)
            features = extract_features(window)
            if features in group.inputs:
                raise ValueError(f"{split} içinde aynı model girdisi tekrarlandı: {name}")
            group.inputs.add(features)

    if any(targets.values()):
        raise ValueError("Oturum planı dışındaki örnekler mevcut.")
    return {
        "version": 1,
        "data_origin": "synthetic",
        "physical_validation": False,
        "seed": seed,
        "window_length": WINDOW,
        "source_stride": STRIDE,
        "feature_names": list(FEATURE_NAMES),
        "class_order": list(LABELS),
        "splits": stats,
        "overlap": check_separation(groups),
    }


def verify_dataset(root: Path = ROOT) -> dict:
    report = json.loads((root / REPORT).read_text(encoding="utf-8"))
    if not isinstance(report, dict) or "seed" not in report:
        raise ValueError("Veri kümesi raporu geçersiz.")
    current = inspect_dataset(root, report["seed"])
    if current != report:
        raise ValueError("Kayıtlı rapor, doğrulanan veri kümesiyle uyuşmuyor.")
    return current
