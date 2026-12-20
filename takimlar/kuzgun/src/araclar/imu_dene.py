#!/usr/bin/env python3
"""Kartta IMU erişimini sınar: SPI aygıtı, WHO_AM_I, anlık okuma, FIFO hızı ve gürültü tabanı.

    sudo python3 src/araclar/imu_dene.py [--sure 20] [--aygit /dev/spidev0.3]

Sonuç ekrana ve --rapor dosyasına (JSON) yazılır. Kartta hiçbir ayar ya da paket değiştirmez.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from kuzgun_sismo import ayarlar, onislem  # noqa: E402
from kuzgun_sismo.imu.icm20948 import ICM20948  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aygit", default=ayarlar.IMU_SPI)
    ap.add_argument("--sure", type=float, default=20.0, help="FIFO deneme süresi (s)")
    # Repo dışına: takım klasöründe izlenmeyen dosya kalırsa ölçüm aracı "commit dışı değişiklik" görür.
    # Kullanıcı kimliği adda: sudo'lu ve sudo'suz çalıştırma aynı /tmp dosyasına yazmaya çalışmasın.
    ap.add_argument("--rapor", default=f"/tmp/kuzgun_imu_dene_{os.getuid()}.json")
    args = ap.parse_args()

    rapor: dict = {"aygit": args.aygit, "spidev_listesi": sorted(glob.glob("/dev/spidev*")),
                   "root": os.geteuid() == 0}
    print("SPI aygıtları:", rapor["spidev_listesi"])
    if not os.path.exists(args.aygit):
        print(f"HATA: {args.aygit} yok", file=sys.stderr)
        print(json.dumps(rapor, indent=2))
        return 1

    imu = ICM20948(args.aygit)
    try:
        imu.yapilandir(fifo=False)
        rapor["who_am_i"] = f"0x{imu.kimlik():02X}"
        print("WHO_AM_I:", rapor["who_am_i"], "(beklenen 0xEA)")

        anlik = np.array([imu.anlik_oku() for _ in range(20)])
        rapor["anlik_ort_mg"] = anlik.mean(axis=0).round(1).tolist()
        rapor["anlik_buyukluk_mg"] = float(np.linalg.norm(anlik.mean(axis=0)).round(1))
        print("Anlık ortalama (mg):", rapor["anlik_ort_mg"], " |g| =", rapor["anlik_buyukluk_mg"],
              "(yaklaşık 1000 olmalı)")

        # Yoklama (polling) zamanlaması: FIFO çalışmazsa kullanılacak yedek yöntem
        t_bas = time.monotonic()
        araliklar = []
        onceki = t_bas
        for _ in range(300):
            imu.anlik_oku()
            simdi = time.monotonic()
            araliklar.append(simdi - onceki)
            onceki = simdi
            hedef = t_bas + len(araliklar) / 100.0
            if hedef > simdi:
                time.sleep(hedef - simdi)
        rapor["yoklama_okuma_us"] = float(np.median(araliklar[1:]) * 1e6)

        # FIFO
        imu.fifo_baslat()
        imu.fifo_sifirla()
        bas = time.monotonic()
        bloklar, sayilar = [], []
        while time.monotonic() - bas < args.sure:
            time.sleep(0.05)
            sayilar.append(imu.fifo_sayisi())
            bloklar.append(imu.fifo_oku())
        gecen = time.monotonic() - bas
        veri = np.concatenate(bloklar) if bloklar else np.empty((0, 3))
        rapor["fifo_ornek"] = int(len(veri))
        rapor["fifo_olculen_odr_hz"] = round(len(veri) / gecen, 3)
        rapor["fifo_nominal_odr_hz"] = round(imu.odr_hz, 3)
        rapor["fifo_tasma"] = imu.tasma_sayisi
        rapor["fifo_en_fazla_bayt"] = int(max(sayilar) if sayilar else 0)
        print(f"FIFO: {len(veri)} örnek / {gecen:.1f} s = {rapor['fifo_olculen_odr_hz']} Hz "
              f"(nominal {imu.odr_hz:.2f}), taşma: {imu.tasma_sayisi}, en fazla {rapor['fifo_en_fazla_bayt']} bayt")
        if len(veri) > 200:
            rapor["fifo_ort_mg"] = veri.mean(axis=0).round(1).tolist()
            # 100 Hz'e taşıyıp ön işlemeyle aynı yüksek geçiren süzgeçten geçen gürültü
            t = np.arange(len(veri)) / max(rapor["fifo_olculen_odr_hz"], 1.0)
            v100 = onislem.yeniden_ornekle(t, veri)
            hp = onislem.yuksek_geciren(v100)
            rapor["gurultu_rms_mg"] = hp.std(axis=0).round(3).tolist()
            rapor["gurultu_tepe_mg"] = np.abs(hp).max(axis=0).round(2).tolist()
            rapor["ardisik_ayni_ornek_orani"] = float(np.mean(np.all(np.diff(veri, axis=0) == 0, axis=1)))
            print("FIFO ortalama (mg):", rapor["fifo_ort_mg"])
            print("Gürültü RMS (mg, >0.44 Hz):", rapor["gurultu_rms_mg"], " tepe:", rapor["gurultu_tepe_mg"])
            print("Ardışık aynı örnek oranı:", round(rapor["ardisik_ayni_ornek_orani"], 4), "(0'a yakın olmalı)")
    finally:
        imu.kapat()

    Path(args.rapor).write_text(json.dumps(rapor, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Rapor:", args.rapor)
    tamam = rapor.get("who_am_i") == "0xEA" and rapor.get("fifo_ornek", 0) > 0.9 * args.sure * 100
    print("SONUÇ:", "TAMAM" if tamam else "SORUN VAR, raporu paylaşın")
    return 0 if tamam else 2


if __name__ == "__main__":
    sys.exit(main())
