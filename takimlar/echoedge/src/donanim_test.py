"""T3-GEM-O1 donanım ve Edge AI hızlandırıcı hızlı tanılama betiği.

SSH üzerinden `sudo python3 src/donanim_test.py` ile çalıştırılarak:
1) TIDLExecutionProvider / ONNX Runtime durumu
2) Model yükleme ve warm-up gecikmeleri (Ses + IMU)
3) SPI / I2C / IIO ICM-20948 sensör taraması ve örnek okuma
4) ALSA / GStreamer mikrofon testi
tek ekranda raporlanır.
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cikarim_motoru import ImuModeli, SesModeli
from src.donanim import ImuAkisi, MikrofonAkisi


def main() -> None:
    print("=== T3-GEM-O1 DONANIM VE EDGE AI TANILAMA ===")
    print(f"Python: {sys.version.split()[0]} | NumPy: {np.__version__} | ORT: {ort.__version__}")
    print(f"ORT Providers: {ort.get_available_providers()}")
    print(f"Root yetkisi : {'EVET' if getattr(os, 'geteuid', lambda: 1)() == 0 else 'HAYIR (TIDL/SPI için sudo önerilir)'}")

    print("\n--- 1. Model & Hızlandırıcı Testi ---")
    try:
        ses_m = SesModeli(
            model_path=PROJECT_ROOT / "model/ses/gemstone_audio_v2.onnx",
            config_path=PROJECT_ROOT / "model/ses/config_v2.json",
            artifacts_dir=PROJECT_ROOT / "model/ses/artifacts",
        )
        r_ses = ses_m.tahmin_et(np.zeros(48000, dtype=np.float32))
        print(f"[OK] Ses Modeli : provider={ses_m.provider} | toplam={r_ses['toplam_ms']:.2f} ms | model={r_ses['model_ms']:.2f} ms")
    except Exception as exc:
        print(f"[HATA] Ses Modeli yüklenemedi: {exc}")

    try:
        imu_m = ImuModeli(
            model_path=PROJECT_ROOT / "model/imu/seismic_net.onnx",
            frontend_config_path=PROJECT_ROOT / "model/imu/frontend_config.json",
            artifacts_dir=PROJECT_ROOT / "model/imu/tidl_artifacts",
        )
        r_imu = imu_m.tahmin_et(np.zeros((450, 3), dtype=np.float32), fs=225)
        print(f"[OK] IMU Modeli : provider={imu_m.provider} | toplam={r_imu['toplam_ms']:.2f} ms | model={r_imu['model_ms']:.2f} ms")
    except Exception as exc:
        print(f"[HATA] IMU Modeli yüklenemedi: {exc}")

    print("\n--- 2. Sistem Donanım Düğümleri ---")
    print("SPI düğümleri :", sorted(glob.glob("/dev/spidev*")) or "yok")
    print("I2C düğümleri :", sorted(glob.glob("/dev/i2c-*")) or "yok")
    iio_list = []
    for d in sorted(glob.glob("/sys/bus/iio/devices/iio:device*")):
        ad = (Path(d) / "name").read_text(errors="ignore").strip() if (Path(d) / "name").exists() else "?"
        iio_list.append(f"{d}({ad})")
    print("IIO aygıtları :", iio_list or "yok")
    print("GStreamer     :", MikrofonAkisi._gst_yolu() or "bulunamadı")
    if shutil.which("arecord"):
        out = subprocess.run(["arecord", "-l"], capture_output=True, text=True)
        print("ALSA kayıt    :\n" + (out.stdout.strip() or out.stderr.strip()))

    print("\n--- 3. Canlı Sensör Kısa Okuma Testi ---")
    imu = ImuAkisi(backend="auto")
    imu.baslat()
    time.sleep(0.6)
    acc, gyr, _ = imu.snapshot()
    imu.durdur()
    print(f"IMU backend={imu.backend} ({imu.cihaz_yolu}) | son ivme={np.round(acc[-1], 4).tolist()} g | son gyro={np.round(gyr[-1], 3).tolist()} dps")

    mik = MikrofonAkisi(backend="auto")
    mik.baslat()
    time.sleep(0.4)
    ses, _ = mik.snapshot()
    mik.durdur()
    rms = float(np.sqrt(np.mean(ses[-4000:] ** 2)))
    print(f"Mik backend={mik.backend} (alsa={mik.alsa_device}) | son RMS={rms:.5f}")


if __name__ == "__main__":
    main()
