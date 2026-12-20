"""Convert the DIMDA IMU archive to a single 100 Hz external test voyage.

Louédec, Dagdilelis, Blanke, Andersen & Galeazzi (2026), DTU.
DIMDA, version 1, https://doi.org/10.11583/DTU.35249317.v1 (CC BY 4.0).
Usage: python3 -m training.import_voyage20 path/to/imu.zip new_output_dir
No network, training, label selection or resampling across gaps.
"""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

SOURCE = "https://doi.org/10.11583/DTU.35249317.v1"
ARCHIVE_URL = "https://ndownloader.figshare.com/files/72359575"
ARCHIVE_MD5 = "87fef0375ea34eddeb05a52bb11d86d3"
HEADER = ("timestamp,roll_deg,pitch_deg,yaw_deg,gyro_x_rad_s,gyro_y_rad_s,"
          "gyro_z_rad_s,accel_x_mps2,accel_y_mps2,accel_z_mps2")
KEY = "dimda01"
STEP = 10_000_000


def digest(filename, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with open(filename, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def segments(t_ns):
    """Half-open indices into a 100 Hz series, never cross a missing period."""
    if t_ns.dtype != np.int64 or t_ns.ndim != 1:
        raise ValueError("int64 timestamps required")
    if not len(t_ns):
        return
    diffs = np.diff(t_ns)
    if np.any(diffs < STEP) or np.any(diffs % STEP):
        raise ValueError("invalid timestamp order or time grid")
    cuts = np.r_[0, 1 + np.flatnonzero(diffs != STEP), len(t_ns)]
    for start, stop in zip(cuts[:-1], cuts[1:]):
        yield int(start), int(stop)


def aggregate(ticks, imu):
    """Input ticks count 100 microseconds. Each row uses its own four past samples."""
    if (ticks.dtype != np.int64 or ticks.ndim != 1 or len(ticks) < 4 or
            imu.shape != (len(ticks), 6) or not np.isfinite(imu).all()):
        raise ValueError("invalid IMU data")
    delta = np.diff(ticks)
    if np.any(delta <= 0) or np.any(delta % 25):
        raise ValueError("invalid 400 Hz clock")
    elapsed = (ticks - ticks[0]) // 25
    # Global phase relative to the first observation, including lost packets.
    # A slot is eligible only when all four consecutive samples are present.
    end = np.flatnonzero(elapsed % 4 == 3)
    end = end[end >= 3]
    end = end[elapsed[end] - elapsed[end - 3] == 3]
    t_ns = elapsed[end] * 2_500_000
    x = sum(imu[end - j] for j in range(4)) * 0.25
    x[:, :3] = np.rad2deg(x[:, :3])
    return t_ns, x.astype("<f4")


def build(archive, destination):
    """Merge the original size-based chunks in time order before aggregation."""
    archive, destination = Path(archive), Path(destination)
    if digest(archive, "md5") != ARCHIVE_MD5:
        raise ValueError("source differs from DTU Figshare file 72359575")
    parts, sources = [], []
    with ZipFile(archive) as z:
        files = sorted(i for i in z.namelist() if i.endswith(".csv"))
        if len(files) != 11 or len(set(files)) != len(files):
            raise ValueError("expected all 11 source files")
        for name in files:
            with z.open(name) as f:
                if f.readline().decode("ascii").strip() != HEADER:
                    raise ValueError(f"unexpected header in {name}")
                part = np.loadtxt(f, delimiter=",", usecols=(0, 4, 5, 6, 7, 8, 9))
            parts.append(part)
            sources.append({"name": name, "rows": len(part), "crc32": f"{z.getinfo(name).CRC:08x}"})
    data = np.concatenate(parts)
    del parts
    scaled = data[:, 0] * 10_000
    ticks = np.rint(scaled).astype(np.int64)
    if not np.isfinite(scaled).all() or (np.abs(ticks - scaled) > .01).any():
        raise ValueError("timestamp conversion loses precision")
    t_ns, x = aggregate(ticks, data[:, 1:])
    spans = list(segments(t_ns))
    count400 = int((ticks[-1] - ticks[0]) // 25 + 1)
    destination.mkdir(parents=True, exist_ok=False)
    filename = destination / (KEY + ".npz")
    np.savez_compressed(filename, t_ns=t_ns, x=x)
    record = {
        "key": KEY, "role": "external_test_only", "voyages": 1,
        "title": "DIMDA: A Maritime Dataset for Radar Navigation",
        "authors": ["Morgan Pierre André Louédec", "Dimitrios Dagdilelis", "Mogens Blanke",
                    "Rasmus H. Andersen", "Roberto Galeazzi"],
        "publisher": "Technical University of Denmark, 2026",
        "source": SOURCE, "source_url": ARCHIVE_URL,
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "source_md5": ARCHIVE_MD5, "source_sha256": digest(archive),
        "source_parts": sources, "vessel": "TUCO Prozero", "sensor": "Xsens MTi 10-series",
        "changes": ("One voyage, 11 CSV parts combined in timestamp order. "
                    "Non-overlapping complete groups of four 400 Hz measurements, "
                    "arithmetic mean stamped at last input, time relative to first raw sample. "
                    "No interpolation. No location or orientation. Angular rates converted to degrees/s."),
        "fields": ["gyro_x_deg_s", "gyro_y_deg_s", "gyro_z_deg_s",
                   "accel_x_m_s2", "accel_y_m_s2", "accel_z_m_s2"],
        "raw_rows": len(ticks), "missing_packets": count400 - len(ticks),
        "duration_ns": int(ticks[-1] - ticks[0]) * 100_000,
        "skipped_incomplete_groups": count400 // 4 - len(t_ns),
        "remaining_tail_slots": count400 % 4,
        "rows": len(t_ns), "continuous_segments": len(spans),
        "requests_300_stride500": sum(max(0, (b-a-300)//500 + 1) for a,b in spans),
        "sha256": digest(filename),
    }
    (destination / "manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    return record


def voyages(folder):
    """Yield only the externally reserved DIMDA sequence and validate its shape."""
    folder = Path(folder)
    s = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    file = folder / (KEY + ".npz")
    if (s["key"] != KEY or s["role"] != "external_test_only" or s["source_md5"] != ARCHIVE_MD5
            or s["sha256"] != digest(file)):
        raise ValueError("unexpected source or modified IMU data")
    with np.load(file, allow_pickle=False) as z:
        if set(z.files) != {"t_ns", "x"}:
            raise ValueError("only relative time and motion channels allowed")
        t_ns, x = z["t_ns"], z["x"]
    if (t_ns.shape != (s["rows"],) or x.shape != (s["rows"], 6) or x.dtype != np.float32 or
            not np.isfinite(x).all() or len(list(segments(t_ns))) != s["continuous_segments"]):
        raise ValueError("incorrect motion data")
    yield KEY, t_ns, x


def audit(folder):
    """Compare all nine 2 s block-level histories to V1.10 and old fit records.

    This detects exact duplicates of stored 10 Hz gyro means only. It does
    not certify statistical independence or detect transformed duplicates.
    """
    from collections import Counter
    from training.source17 import follow
    from training.replay110 import ALL, ROOT, cases

    def fingerprints(series):
        value = np.array(series, dtype="<f4", order="C", copy=True)
        if value.shape[1:] != (20, 3):
            raise ValueError("expected twenty 3-axis blocks")
        value[value == 0] = 0
        return (row.tobytes() for row in value)

    counts, new = Counter(), set()
    windows = 0
    for _, t, x in voyages(folder):
        starts = [i for a,b in segments(t) for i in range(a, b-299, 500)]
        clips = x[np.asarray(starts)[:, None] + np.arange(300), :3]
        means = clips.reshape(-1, 30, 10, 3).mean(axis=2)
        for j in range(9):
            new.update(fingerprints(means[:, j:j+20]))
        windows += 9 * len(starts)

    def compare(name, series):
        counts[name] += len(series)
        if not new.isdisjoint(fingerprints(series)):
            raise ValueError("duplicate 2 s history in " + name)

    def full(name, series):
        compare(name, np.lib.stride_tricks.sliding_window_view(series, 20, axis=0).swapaxes(1, 2))

    for i in range(4):
        with np.load(ROOT / f"data/gyro{i}.npz", allow_pickle=False) as z:
            full("Pohang", z["gyro"])
    for i in range(6, 12):
        with np.load(ROOT / f"data/cal12-{i}.npz", allow_pickle=False) as z:
            full("DMIAN", z["h"][:, :15].reshape(-1, 5, 3).mean(1))
    for part in ("fit", "dev"):
        for _, _, x, _ in follow(part):
            full("CANOE", x)
    for group in ALL:
        for _, _, g, _, _ in cases(group):
            for j in range(10):
                compare(group, g[:, j:j+20])
    return dict(windows=windows, distinct=len(new), scanned=dict(counts), total=sum(counts.values()),
                exact_matches=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    stats = build(args.archive, args.destination)
    for key, ticks, values in voyages(args.destination):
        print(key, len(ticks), "samples,", stats["continuous_segments"], "continuous segments,",
              stats["requests_300_stride500"], "requests, one vessel")
    if args.audit:
        print(json.dumps(audit(args.destination), indent=2))
