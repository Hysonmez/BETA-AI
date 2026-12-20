"""T3-GEM-O1 ICM-20948 kayıt, jitter testi ve etiketleme CLI aracı."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.canli_dinle_imu import ICM20948Reader
from src.imu_frontend import DEFAULT_FS


def append_metadata(meta_path: Path, row: dict) -> None:
    exists = meta_path.exists()
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["filepath", "label", "split", "location", "surface", "distance_m", "source", "duration_s", "fs_actual"]
    with open(meta_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="ICM-20948 İvmeölçer Kayıt Aracı")
    parser.add_argument("--out-dir", default="data/raw_own", help="Kayıtların kaydedileceği klasör")
    parser.add_argument("--metadata", default="data/metadata.csv", help="Etiket CSV yolu")
    parser.add_argument("--label", choices=["arka_plan", "darbe_vurus"], default="darbe_vurus")
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--location", default="mekan_1", help="Mekân ID (eğitim/test ayrımı için zorunlu)")
    parser.add_argument("--surface", default="beton", help="Yüzey türü: beton, metal_boru, ahsap")
    parser.add_argument("--distance", type=float, default=1.0, help="Mesafe (metre)")
    parser.add_argument("--duration", type=float, default=5.0, help="Kayıt süresi (saniye)")
    parser.add_argument("--fs", type=int, default=DEFAULT_FS, help="Hedef örnekleme hızı (Hz)")
    parser.add_argument("--backend", choices=["auto", "iio", "i2c", "simulate"], default="auto")
    parser.add_argument("--jitter-test", action="store_true", help="Sadece zamanlama kararlılığını raporlar")
    args = parser.parse_args()

    reader = ICM20948Reader(backend=args.backend, fs=args.fs)
    n_samples = int(round(args.duration * args.fs))
    dt = 1.0 / float(args.fs)

    accel_list = np.zeros((n_samples, 3), dtype=np.float32)
    gyro_list = np.zeros((n_samples, 3), dtype=np.float32)
    ts_ns = np.zeros(n_samples, dtype=np.int64)

    print(f"[KAYIT BAŞLIYOR] label={args.label} | surface={args.surface} | fs={args.fs} Hz | süre={args.duration} sn")
    t0 = time.perf_counter()
    t_next = t0
    for i in range(n_samples):
        a, g = reader.read_sample()
        ts_ns[i] = time.time_ns()
        accel_list[i] = a
        gyro_list[i] = g
        if args.backend != "simulate":
            t_next += dt
            rem = t_next - time.perf_counter()
            if rem > 0:
                time.sleep(rem)
    elapsed = time.perf_counter() - t0
    actual_fs = n_samples / max(elapsed, 1e-6)
    jitter_pct = abs(actual_fs - args.fs) / float(args.fs) * 100.0
    print(f"[BİTTİ] Örnek={n_samples} | Süre={elapsed:.3f} sn | Gerçek Hz={actual_fs:.2f} | Sapma=%{jitter_pct:.2f}")

    if args.jitter_test:
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    fname = f"{args.label}_{args.surface}_{args.location}_{stamp}.npz"
    fpath = out_dir / fname

    np.savez_compressed(
        fpath,
        accel=accel_list,
        gyro=gyro_list,
        timestamps_ns=ts_ns,
        fs=np.int32(args.fs),
    )

    meta_path = Path(args.metadata)
    try:
        rel_path = str(fpath.relative_to(meta_path.parent)).replace("\\", "/")
    except ValueError:
        rel_path = str(fpath).replace("\\", "/")

    append_metadata(
        meta_path,
        {
            "filepath": rel_path,
            "label": args.label,
            "split": args.split,
            "location": args.location,
            "surface": args.surface,
            "distance_m": args.distance,
            "source": "icm20948_own",
            "duration_s": round(args.duration, 2),
            "fs_actual": round(actual_fs, 2),
        },
    )
    print(f"[KAYDEDİLDİ] {fpath} -> {meta_path}")


if __name__ == "__main__":
    main()
