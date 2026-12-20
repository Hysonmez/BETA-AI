"""İndirilen gerçek açık titreşim verilerini (Zenodo 6813857 + CWRU) 225 Hz ICM-20948 formatına dönüştürür.

Kaynaklar:
- Pozitif (`darbe_vurus`, label 1): Zenodo 6813857 gerçek darbe çekici ivmeölçer kayıtları (Waveforms Point01..25.tdms)
- Olumsuz (`arka_plan`, label 0): CWRU Bearing NumPy (`12 kHz` motor/rulman titreşimleri, 1730/1750/1772/1797 RPM)

Özellikler:
- Harici `nptdms` paketi olmadan saf Python `struct` ile TDMS ikili okuyucu.
- `scipy.signal.resample_poly` ile anti-aliasing 225 Hz indirgeme.
- Mekân/koşul bazlı sıfır veri sızıntısı (`Point01..16` + `1730/1750 RPM` train; `Point17..20` + `1772 RPM` val; `Point21..25` + `1797 RPM` test).
- Genlik hilesini önlemek için tüm klipler aynı örtüşen fiziksel `0.015–0.080 g` RMS aralığına ölçeklenir.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.signal import resample_poly

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.imu_frontend import DEFAULT_FS, highpass_filter


def read_zenodo_tdms(path: Path) -> Tuple[np.ndarray, np.ndarray, float]:
    """Zenodo 6813857 TDMS dosyasından (force_n, accel_g, fs) dizilerini saf Python ile okur."""
    b = path.read_bytes()
    if len(b) < 28:
        raise ValueError(f"TDMS dosyası çok kısa: {path}")
    magic, _toc, _ver, _next_off, raw_off = struct.unpack_from("<4sIIQQ", b, 0)
    if magic != b"TDSm":
        raise ValueError(f"Geçersiz TDMS başlığı ({magic!r}): {path}")

    n_samples = 32768
    raw_start = 28 + int(raw_off)
    needed_bytes = n_samples * 2 * 8
    if raw_start + needed_bytes > len(b):
        raise ValueError(f"TDMS ham veri boyutu yetersiz: {path}")

    force_n = np.frombuffer(b, dtype="<f8", count=n_samples, offset=raw_start).copy()
    accel_g = np.frombuffer(b, dtype="<f8", count=n_samples, offset=raw_start + n_samples * 8).copy()

    if not (np.isfinite(force_n).all() and np.isfinite(accel_g).all()):
        raise ValueError(f"TDMS verisinde NaN/Inf bulundu: {path}")

    orig_fs = 25600.0 / 3.0  # wf_increment = 0.0001171875 s
    return force_n.astype(np.float64), accel_g.astype(np.float64), orig_fs


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    Q = Q * signs
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    return Q.astype(np.float32)


def _gravity_vec(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3).astype(np.float32)
    v /= max(float(np.linalg.norm(v)), 1e-6)
    return v


def _embed_1d_to_icm3d(
    sig_1d: np.ndarray,
    rng: np.random.Generator,
    target_rms_g: float,
    fs: int = DEFAULT_FS,
) -> np.ndarray:
    """5 Hz HPF sonrası 1B sinyali fiziksel ICM-20948 3B vektörüne (yerçekimi + MEMS gürültüsü) yerleştirir."""
    hp = highpass_filter(sig_1d[:, None], fs=fs)[:, 0]
    rms = float(np.sqrt(np.mean(hp * hp)))
    if rms > 1e-8:
        hp = hp * (float(target_rms_g) / rms)

    axis_vec = rng.normal(size=3).astype(np.float32)
    axis_vec /= max(float(np.linalg.norm(axis_vec)), 1e-6)
    xyz = hp[:, None] * axis_vec[None, :]
    xyz = xyz @ _random_rotation(rng).T
    xyz += rng.normal(0.0, 0.0015, size=xyz.shape).astype(np.float32)
    xyz += _gravity_vec(rng)[None, :]
    return xyz.astype(np.float32)


def _build_knock_clips_from_tdms(
    tdms_path: Path,
    split: str,
    rng: np.random.Generator,
    clip_sec: float = 4.0,
) -> List[Tuple[np.ndarray, str, str]]:
    """Tek bir ölçüm noktasının gerçek darbe tepkisinden 8 adet 225 Hz klip üretir."""
    force_n, accel_g, _ = read_zenodo_tdms(tdms_path)
    # 25600/3 Hz -> 225 Hz: 25600/3 * 27 / 1024 = 225.0 Hz
    accel_225 = resample_poly(accel_g, up=27, down=1024).astype(np.float64)
    force_225 = resample_poly(force_n, up=27, down=1024).astype(np.float64)

    accel_hp = highpass_filter(accel_225[:, None], fs=DEFAULT_FS)[:, 0].astype(np.float32)
    peak_idx = int(np.argmax(np.abs(force_225)))

    pre = int(round(0.05 * DEFAULT_FS))
    post = int(round(0.80 * DEFAULT_FS))
    start_p = max(0, peak_idx - pre)
    end_p = min(len(accel_hp), peak_idx + post)
    impulse = accel_hp[start_p:end_p]

    clip_n = int(round(DEFAULT_FS * clip_sec))
    loc = f"zenodo_{tdms_path.stem.replace(' ', '_').lower()}"
    out: List[Tuple[np.ndarray, str, str]] = []

    # 1) Orijinal ham darbe kaydı (4.0 sn'ye tamamlanır)
    raw_1d = np.zeros(clip_n, dtype=np.float32)
    use_n = min(len(accel_hp), clip_n)
    raw_1d[:use_n] = accel_hp[:use_n]
    out.append((raw_1d, loc, "raw"))

    # 2) Aynı noktanın gerçek darbe tepkisiyle 0.9–3.0 Hz arası 7 düzenli vuruş klibi
    rates = [0.95, 1.2, 1.5, 1.8, 2.1, 2.5, 2.9]
    for rate in rates:
        canvas = np.zeros(clip_n, dtype=np.float32)
        period_n = int(round(DEFAULT_FS / rate))
        t_pos = int(rng.integers(int(0.15 * DEFAULT_FS), max(int(0.20 * DEFAULT_FS), min(period_n, int(0.55 * DEFAULT_FS)))))
        while t_pos < clip_n - int(0.15 * DEFAULT_FS):
            avail = min(len(impulse), clip_n - t_pos)
            gain = float(rng.uniform(0.7, 1.3))
            canvas[t_pos : t_pos + avail] += gain * impulse[:avail]
            jitter = int(round(period_n * float(rng.uniform(0.92, 1.08))))
            t_pos += max(int(0.22 * DEFAULT_FS), jitter)
        out.append((canvas, loc, f"rhythmic_{rate:.2f}hz"))

    return out


def _collect_cwru_files(cwru_root: Path) -> Dict[str, List[Path]]:
    rpm_map: Dict[str, List[Path]] = {"1730": [], "1750": [], "1772": [], "1797": []}
    for fpath in sorted(cwru_root.rglob("*.npz")):
        name = fpath.name
        if not (name.endswith("DE12.npz") or name.endswith("FE.npz") or name.endswith("DE48.npz")):
            continue
        for rpm in rpm_map:
            if f"{rpm} RPM" in str(fpath) or name.startswith(f"{rpm}_"):
                rpm_map[rpm].append(fpath)
                break
    return rpm_map


def _sample_cwru_segments(
    files: List[Path],
    target_count: int,
    rng: np.random.Generator,
    clip_sec: float = 4.0,
) -> Tuple[List[Tuple[np.ndarray, str]], np.ndarray]:
    """12/48 kHz CWRU kayıtlarını 225 Hz'e indirgeyip 4 sn kliplere ve uzun FA/h arka planına böler."""
    clip_n = int(round(DEFAULT_FS * clip_sec))
    pool: List[Tuple[np.ndarray, str]] = []
    long_parts: List[np.ndarray] = []

    for fpath in files:
        up, down = (3, 640) if fpath.name.endswith("DE48.npz") else (3, 160)
        with np.load(fpath) as data:
            key = "DE" if "DE" in data else ("FE" if "FE" in data else list(data.keys())[0])
            sig = np.asarray(data[key], dtype=np.float64).reshape(-1)
        sig_225 = resample_poly(sig, up=up, down=down)
        hp = highpass_filter(sig_225[:, None], fs=DEFAULT_FS)[:, 0].astype(np.float32)
        long_parts.append(hp)
        for start in range(0, len(hp) - clip_n + 1, clip_n):
            pool.append((hp[start : start + clip_n], fpath.stem))

    if len(pool) < target_count:
        raise RuntimeError(f"Yeterli CWRU segmenti yok: gereken {target_count}, bulunan {len(pool)}")

    chosen_idx = rng.choice(len(pool), size=target_count, replace=False)
    selected = [pool[int(i)] for i in sorted(chosen_idx)]
    concat_bg = np.concatenate(long_parts, axis=0) if long_parts else np.zeros(0, dtype=np.float32)
    return selected, concat_bg


def main() -> None:
    parser = argparse.ArgumentParser(description="Zenodo 6813857 + CWRU gerçek açık veri setini oluştur")
    parser.add_argument("--raw-dir", default="data/open_raw")
    parser.add_argument("--out-dir", default="data/open_real")
    parser.add_argument("--test-export-dir", default="test-seti-real")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    raw_dir = Path(args.raw_dir)
    zenodo_dir = raw_dir / "zenodo_6813857"
    cwru_dir = raw_dir / "cwru"

    tdms_files = sorted(zenodo_dir.glob("Waveforms Point*.tdms"))
    if len(tdms_files) < 25:
        raise FileNotFoundError(f"Beklenen 25 TDMS dosyası bulunamadı: {zenodo_dir} ({len(tdms_files)})")

    rpm_files = _collect_cwru_files(cwru_dir)
    for rpm, flist in rpm_files.items():
        if not flist:
            raise FileNotFoundError(f"CWRU {rpm} RPM 12 kHz dosyaları bulunamadı: {cwru_dir}")

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    test_export = Path(args.test_export_dir)
    if test_export.exists():
        shutil.rmtree(test_export)
    test_export.mkdir(parents=True, exist_ok=True)

    # Sızıntısız Zenodo nokta ayrımı
    tdms_splits = {
        "train": tdms_files[:16],   # Point01..16 -> 16 * 8 = 128 klip
        "val": tdms_files[16:20],   # Point17..20 -> 4 * 8 = 32 klip
        "test": tdms_files[20:25],  # Point21..25 -> 5 * 8 = 40 klip
    }

    meta_rows: List[Dict[str, object]] = []
    test_rows: List[Dict[str, object]] = []
    clip_idx = 0

    for split, files in tdms_splits.items():
        for tdms_path in files:
            for sig_1d, loc, variant in _build_knock_clips_from_tdms(tdms_path, split=split, rng=rng):
                clip_idx += 1
                rms_target = float(rng.uniform(0.015, 0.080))
                accel = _embed_1d_to_icm3d(sig_1d, rng=rng, target_rms_g=rms_target, fs=DEFAULT_FS)
                gyro = rng.normal(0.0, 0.15, size=accel.shape).astype(np.float32)
                fname = f"zenodo_knock_{split}_{clip_idx:04d}.npz"
                np.savez_compressed(clips_dir / fname, accel=accel, gyro=gyro, fs=np.int32(DEFAULT_FS))
                row = {
                    "filepath": f"clips/{fname}",
                    "label": "darbe_vurus",
                    "split": split,
                    "location": loc,
                    "surface": "aluminum_plate_6813857",
                    "distance_m": 0.3,
                    "source": f"zenodo_6813857_{variant}",
                }
                meta_rows.append(row)
                if split == "test":
                    shutil.copy2(clips_dir / fname, test_export / fname)
                    test_rows.append({**row, "filepath": fname})

    # Sızıntısız CWRU RPM ayrımı
    cwru_splits = [
        ("train", "cwru_1730rpm", rpm_files["1730"], 64),
        ("train", "cwru_1750rpm", rpm_files["1750"], 64),
        ("val", "cwru_1772rpm", rpm_files["1772"], 32),
        ("test", "cwru_1797rpm", rpm_files["1797"], 40),
    ]

    long_bg_1797 = np.zeros(0, dtype=np.float32)
    for split, loc, flist, count in cwru_splits:
        segs, concat_bg = _sample_cwru_segments(flist, target_count=count, rng=rng)
        if split == "test":
            long_bg_1797 = concat_bg
        for seg_1d, stem in segs:
            clip_idx += 1
            rms_target = float(rng.uniform(0.015, 0.080))
            accel = _embed_1d_to_icm3d(seg_1d, rng=rng, target_rms_g=rms_target, fs=DEFAULT_FS)
            gyro = rng.normal(0.0, 0.15, size=accel.shape).astype(np.float32)
            fname = f"cwru_bg_{split}_{clip_idx:04d}.npz"
            np.savez_compressed(clips_dir / fname, accel=accel, gyro=gyro, fs=np.int32(DEFAULT_FS))
            row = {
                "filepath": f"clips/{fname}",
                "label": "arka_plan",
                "split": split,
                "location": loc,
                "surface": "motor_bearing_cwru",
                "distance_m": 0.0,
                "source": f"cwru_{stem}",
            }
            meta_rows.append(row)
            if split == "test":
                shutil.copy2(clips_dir / fname, test_export / fname)
                test_rows.append({**row, "filepath": fname})

    fieldnames = ["filepath", "label", "split", "location", "surface", "distance_m", "source"]
    with open(out_dir / "metadata.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(meta_rows)

    with open(test_export / "metadata.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(test_rows)

    # FA/h testi için 120 saniyelik kesintisiz gerçek CWRU 1797 RPM kaydı
    long_bg_dir = out_dir / "long_bg"
    long_bg_dir.mkdir(parents=True, exist_ok=True)
    target_n = 120 * DEFAULT_FS
    if len(long_bg_1797) < target_n:
        reps = int(np.ceil(target_n / max(1, len(long_bg_1797))))
        long_bg_1797 = np.tile(long_bg_1797, reps)
    long_1d = long_bg_1797[:target_n]
    long_accel = _embed_1d_to_icm3d(long_1d, rng=rng, target_rms_g=0.040, fs=DEFAULT_FS)
    long_gyro = rng.normal(0.0, 0.15, size=long_accel.shape).astype(np.float32)
    np.savez_compressed(
        long_bg_dir / "cwru_1797rpm_120s.npz",
        accel=long_accel,
        gyro=long_gyro,
        fs=np.int32(DEFAULT_FS),
    )

    counts = {s: sum(1 for r in meta_rows if r["split"] == s) for s in ("train", "val", "test")}
    print(f"[GERÇEK VERİ HAZIR] train={counts['train']} | val={counts['val']} | test={counts['test']} -> {out_dir}")


if __name__ == "__main__":
    main()
