"""AeroSonic (YPAD-0523) metadata'sından proje manifesti üretir.

AeroSonic lisansı **CC BY-NC 4.0**: yalnızca eğitimde kullanılır, test setine
girmez. Uçak sınıfından yalnızca pistonlu/turboprop (sabit kanat İHA'ya en yakın
imzalar) alınır; turbofan jetler bilerek dışarıda bırakılır. Sessizlik kayıtları
sahadan gelen gerçek negatiflerdir; her `--silence-adim` kayıttan biri alınır.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="AeroSonic manifest uretimi")
    ayristirici.add_argument("--meta", type=Path, required=True)
    ayristirici.add_argument("--cikti", type=Path, required=True)
    ayristirici.add_argument("--engtipler", default="Piston,Turboprop")
    ayristirici.add_argument("--silence-adim", type=int, default=8)
    ayarlar = ayristirici.parse_args()

    istenen = {s.strip() for s in ayarlar.engtipler.split(",") if s.strip()}
    satirlar = []
    sayac = {"ucak": 0, "arka-plan": 0}
    with open(ayarlar.meta, newline="", encoding="utf-8") as f:
        for i, satir in enumerate(csv.DictReader(f)):
            if str(satir.get("class", "")).strip() != "1":
                continue
            if satir.get("engtype", "").strip() not in istenen:
                continue
            ad = satir["filename"].strip()
            sinif_no = str(satir.get("class", "")).strip()
            satirlar.append({"yol": f"aerosonic/audio/audio/{sinif_no}/{ad}", "sinif": "ucak",
                             "grup": Path(ad).stem, "kaynak": "aerosonic"})
            sayac["ucak"] += 1

    with open(ayarlar.meta, newline="", encoding="utf-8") as f:
        for i, satir in enumerate(csv.DictReader(f)):
            if str(satir.get("class", "")).strip() != "0":
                continue
            if i % max(1, ayarlar.silence_adim) != 0:
                continue
            ad = satir["filename"].strip()
            sinif_no = str(satir.get("class", "")).strip()
            satirlar.append({"yol": f"aerosonic/audio/audio/{sinif_no}/{ad}", "sinif": "arka-plan",
                             "grup": Path(ad).stem, "kaynak": "aerosonic"})
            sayac["arka-plan"] += 1

    ayarlar.cikti.parent.mkdir(parents=True, exist_ok=True)
    with open(ayarlar.cikti, "w", newline="", encoding="utf-8") as f:
        y = csv.DictWriter(f, fieldnames=("yol", "sinif", "grup", "kaynak"))
        y.writeheader()
        y.writerows(sorted(satirlar, key=lambda s: s["yol"]))
    print(f"{len(satirlar)} dosya -> {ayarlar.cikti} {sayac}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
