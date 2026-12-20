#!/usr/bin/env python3
"""Kart üstü IMU'dan uzun süreli gürültü kaydı (eğitim ve test için gerçek ortam verisi).

    sudo python3 src/araclar/imu_kaydet.py --sure 3600 --oturum A --cikti ~/kuzgun_kayit

Çıktı: <cikti>/imu_<oturum>_<tarih>.npz  (zaman_sn, ivme_mg [N,3], odr_hz, meta) ve her 10 dakikada
bir ara kayıt (ayrı iş parçacığında, sıkıştırmasız; FIFO okuması durmaz). Kayıt kişisel veri içermez: yalnızca masadaki kartın titreşimi.
Uzaktan erişim kartlarında dosyalar kalıcı değildir; kayıt bitince bilgisayarınıza kopyalayın.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from kuzgun_sismo import ayarlar  # noqa: E402
from kuzgun_sismo.imu.icm20948 import AkisOkuyucu, ICM20948  # noqa: E402


def kaydet(yol: Path, zaman: np.ndarray, ivme: np.ndarray, odr: float, meta: dict, sikistir: bool = True) -> None:
    gecici = yol.with_name(yol.stem + ".tmp.npz")   # np.savez .npz uzantısını korur
    yaz = np.savez_compressed if sikistir else np.savez
    yaz(gecici, zaman_sn=zaman, ivme_mg=ivme.astype(np.float32), odr_hz=np.float64(odr),
        meta=json.dumps(meta, ensure_ascii=False))
    gecici.replace(yol)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sure", type=float, default=3600.0, help="kayıt süresi (s)")
    ap.add_argument("--oturum", default="A", help="A: eğitim gürültüsü, B: test gürültüsü")
    ap.add_argument("--cikti", default=str(Path.home() / "kuzgun_kayit"))
    ap.add_argument("--aygit", default=ayarlar.IMU_SPI)
    ap.add_argument("--not", dest="aciklama", default="", help="ortam notu (ör. masa, klima açık)")
    args = ap.parse_args()

    cikti = Path(args.cikti).expanduser()
    cikti.mkdir(parents=True, exist_ok=True)
    damga = datetime.now().strftime("%Y%m%d_%H%M%S")
    yol = cikti / f"imu_{args.oturum}_{damga}.npz"
    meta = {"oturum": args.oturum, "baslangic": damga, "aygit": args.aygit, "not": args.aciklama,
            "dlpf": 4, "olcek": "+-2g", "smplrt_div": ayarlar.IMU_SMPLRT_DIV}

    imu = ICM20948(args.aygit)
    imu.yapilandir(fifo=True)
    zaman, ivme = [], []
    yazici: threading.Thread | None = None
    son_kayit = time.monotonic()
    bas = time.monotonic()
    odr = imu.odr_hz
    print(f"Kayıt başladı: {yol} ({args.sure:.0f} s). Durdurmak için Ctrl+C.")
    try:
        for t, blok, odr in AkisOkuyucu(imu):
            zaman.append(t - bas)
            ivme.append(blok)
            simdi = time.monotonic()
            if simdi - son_kayit >= 600 and (yazici is None or not yazici.is_alive()):
                # İlk sürümde büyüyen kayıt bu döngüde sıkıştırılarak yazılıyordu; her ara kayıtta okuma 1-3.5 s
                # durdu ve IMU FIFO'su taştı. Şimdi diziler birleştirilir ve yazma ayrı iş parçacığında yapılır.
                z, a = np.concatenate(zaman), np.concatenate(ivme)
                zaman, ivme = [z], [a]
                meta["ornek"] = int(len(a))
                yazici = threading.Thread(target=kaydet, args=(yol, z, a, odr, dict(meta), False), daemon=True)
                yazici.start()
                son_kayit = simdi
                print(f"  ara kayıt: {meta['ornek']} örnek, ODR {odr:.3f} Hz, taşma {imu.tasma_sayisi}")
            if simdi - bas >= args.sure:
                break
    except KeyboardInterrupt:
        print("Durduruldu.")
    finally:
        imu.kapat()
        if yazici is not None:
            yazici.join()
    if not ivme:
        print("HATA: hiç örnek alınamadı", file=sys.stderr)
        return 1
    meta.update(ornek=int(sum(len(b) for b in ivme)), sure_sn=round(time.monotonic() - bas, 1),
                tasma=imu.tasma_sayisi)
    kaydet(yol, np.concatenate(zaman), np.concatenate(ivme), odr, meta)
    print(f"Bitti: {meta['ornek']} örnek, ODR {odr:.3f} Hz, taşma {imu.tasma_sayisi} -> {yol}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
