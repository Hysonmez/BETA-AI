"""T3-GEM-O1 üzerinde eşzamanlı Ses (.wav) + IMU (.npz) etiketli veri toplama aracı.

Kartta sıfır ek paketle (stdlib + NumPy) çalışır; her klipte hem `16 kHz` mono
`.wav` ses kaydı hem `225 Hz` 3B ivme+jiroskop `.npz` kaydı alıp `metadata.csv`
dosyasına işler.
"""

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

from src.donanim import ImuAkisi, MikrofonAkisi
from src.imu_onuc import DEFAULT_FS
from src.ses_onuc import SES_V2_SINIFLARI, SR, wav_kaydet

VERI_TOPLA_SINIFLARI = list(SES_V2_SINIFLARI)


def _metadata_ekle(meta_path: Path, row: dict) -> None:
    yeni = not meta_path.exists() or meta_path.stat().st_size == 0
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    alanlar = [
        "ses_dosya",
        "imu_dosya",
        "sinif",
        "imu_etiket",
        "split",
        "mekan",
        "yuzey",
        "mesafe_m",
        "sure_sn",
        "imu_fs_gercek",
        "senkron_fark_ms",
    ]
    with open(meta_path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=alanlar)
        if yeni:
            w.writeheader()
        w.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Eşzamanlı Ses V2 + IMU Etiketli Veri Toplama")
    parser.add_argument("--sinif", required=True, choices=VERI_TOPLA_SINIFLARI)
    parser.add_argument("--imu-etiket", choices=["arka_plan", "darbe_vurus"], default="arka_plan")
    parser.add_argument("--mekan", required=True, help="Mekân ID (ör. masa_1, beton_1)")
    parser.add_argument("--yuzey", default="masa", help="Yüzey türü (masa, beton, metal_boru)")
    parser.add_argument("--mesafe", type=float, default=1.0, help="Mesafe (metre)")
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--klip", type=int, default=5, help="Toplanacak klip sayısı")
    parser.add_argument("--sure", type=float, default=3.0, help="Her klip süresi (saniye; V2 pencere=3 sn)")
    parser.add_argument("--geri-sayim", type=float, default=2.0, help="Klip öncesi geri sayım (sn)")
    parser.add_argument("--cikti-dizini", default="kendi_verim")
    parser.add_argument("--audio-backend", choices=["auto", "gstreamer", "simulate"], default="auto")
    parser.add_argument("--imu-backend", choices=["auto", "iio", "spi", "i2c", "simulate"], default="auto")
    parser.add_argument("--alsa-device", default="hw:1,0")
    args = parser.parse_args()

    klip_sure = max(1.0, float(args.sure))
    cikti = Path(args.cikti_dizini)
    ses_dir = cikti / "ses" / args.split / args.sinif
    imu_dir = cikti / "imu"
    ses_dir.mkdir(parents=True, exist_ok=True)
    imu_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cikti / "metadata.csv"

    imu_etiket = args.imu_etiket

    mik = MikrofonAkisi(backend=args.audio_backend, alsa_device=args.alsa_device, sr=SR)
    imu = ImuAkisi(
        backend=args.imu_backend,
        fs=DEFAULT_FS,
        buffer_sec=max(5.0, klip_sure + 1.0),
    )
    mik.baslat()
    imu.baslat()

    # Donanım akışlarının ilk örneklerle dolması için kısa bekleme
    time.sleep(0.3)
    print(f"[HAZIR] Sınıf={args.sinif} | Mekân={args.mekan} | Split={args.split} | Ses={mik.backend} | IMU={imu.backend}")

    try:
        for i in range(1, args.klip + 1):
            if args.geri_sayim > 0:
                print(f"\n[{i}/{args.klip}] {args.geri_sayim:.0f} sn sonra başlıyor ({args.sinif})...", flush=True)
                time.sleep(args.geri_sayim)

            print(f"[{i}/{args.klip}] KAYIT BAŞLADI ({klip_sure:.1f} sn)...", flush=True)
            parcalar_ses = []
            parcalar_acc = []
            parcalar_gyr = []
            farklar_ms = []
            t0 = time.perf_counter()
            adim = 0.25
            while (time.perf_counter() - t0) < klip_sure:
                time.sleep(min(adim, max(0.02, klip_sure - (time.perf_counter() - t0))))
                s_buf, _, s_ts = mik.snapshot_zamanli()
                a_buf, g_buf, _, i_ts = imu.snapshot_zamanli()
                farklar_ms.append(abs(s_ts - i_ts) * 1000.0)
                # Son 0.25 sn dilimini topla
                n_s = int(round(SR * adim))
                n_i = int(round(DEFAULT_FS * adim))
                parcalar_ses.append(s_buf[-n_s:].copy())
                parcalar_acc.append(a_buf[-n_i:].copy())
                parcalar_gyr.append(g_buf[-n_i:].copy())

            ses_kayit = np.concatenate(parcalar_ses, axis=0)
            acc_kayit = np.concatenate(parcalar_acc, axis=0)
            gyr_kayit = np.concatenate(parcalar_gyr, axis=0)
            senkron_fark_ms = float(np.mean(farklar_ms)) if farklar_ms else 0.0

            damga = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            ad = f"{args.sinif}_{args.mekan}_{args.yuzey}_{damga}".lower()
            ses_yol = ses_dir / f"{ad}.wav"
            imu_yol = imu_dir / f"{ad}.npz"

            wav_kaydet(ses_yol, ses_kayit, sr=SR)
            np.savez_compressed(
                imu_yol,
                accel=acc_kayit.astype(np.float32),
                gyro=gyr_kayit.astype(np.float32),
                fs=np.int32(DEFAULT_FS),
            )

            _metadata_ekle(
                meta_path,
                {
                    "ses_dosya": str(ses_yol.relative_to(cikti)).replace("\\", "/"),
                    "imu_dosya": str(imu_yol.relative_to(cikti)).replace("\\", "/"),
                    "sinif": args.sinif,
                    "imu_etiket": imu_etiket,
                    "split": args.split,
                    "mekan": args.mekan,
                    "yuzey": args.yuzey,
                    "mesafe_m": args.mesafe,
                    "sure_sn": round(klip_sure, 2),
                    "imu_fs_gercek": round(imu.gercek_fs, 2),
                    "senkron_fark_ms": round(senkron_fark_ms, 2),
                },
            )
            print(
                f"[KAYDEDİLDİ] {ses_yol.name} + {imu_yol.name} "
                f"(IMU fs={imu.gercek_fs:.1f} Hz, Δt={senkron_fark_ms:.1f} ms)"
            )
    finally:
        mik.durdur()
        imu.durdur()
    print(f"\n[BİTTİ] {args.klip} klip '{cikti}' dizinine kaydedildi -> {meta_path}")


if __name__ == "__main__":
    main()
