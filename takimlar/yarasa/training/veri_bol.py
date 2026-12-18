"""Manifesti eğitim ve test olarak ikiye ayırır; test dosyaları eğitime girmez.

Test seçimi kaynak ve sınıf başına düzenli aralıklarla yapılır (her 5. RW-DAD
dosyası, her 4. DDT dosyası). Böylece aynı uçuşun/oturumun pencereleri iki tarafa
da düşmez; `grup` alanı zaten dosya bazlıdır.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def oku(yol: Path) -> list[dict]:
    with open(yol, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def yaz(yol: Path, satirlar: list[dict]) -> None:
    yol.parent.mkdir(parents=True, exist_ok=True)
    with open(yol, "w", newline="", encoding="utf-8") as f:
        yazici = csv.DictWriter(f, fieldnames=("yol", "sinif", "grup", "kaynak"))
        yazici.writeheader()
        yazici.writerows(satirlar)


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="manifest egitim/test bolumu")
    ayristirici.add_argument("--manifest", type=Path, required=True)
    ayristirici.add_argument("--egitim", type=Path, required=True)
    ayristirici.add_argument("--test", type=Path, required=True)
    ayarlar = ayristirici.parse_args()

    satirlar = oku(ayarlar.manifest)
    test: list[dict] = []

    rw = sorted((s for s in satirlar if s["kaynak"] == "rw-dad"), key=lambda s: s["yol"])
    test.extend(rw[::5])

    ddt = [s for s in satirlar if s["kaynak"] == "ddt"]
    for sinif in sorted({s["sinif"] for s in ddt}):
        grup = sorted((s for s in ddt if s["sinif"] == sinif), key=lambda s: s["yol"])
        test.extend(grup[::4])

    test_yollar = {s["yol"] for s in test}
    egitim = [s for s in satirlar if s["yol"] not in test_yollar]
    yaz(ayarlar.egitim, egitim)
    yaz(ayarlar.test, test)

    print(f"egitim {len(egitim)} dosya, test {len(test)} dosya")
    for ad, kume in (("egitim", egitim), ("test", test)):
        sayim: dict[str, int] = {}
        for s in kume:
            sayim[s["sinif"]] = sayim.get(s["sinif"], 0) + 1
        print(f"{ad} siniflar: {sayim}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
