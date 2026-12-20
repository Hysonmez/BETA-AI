"""İndirilen ses setlerini tek bir manifest CSV'sinde birleştirir.

Çıktı: `yol,sinif,grup,kaynak`. `yol` veri köküne göredir; `grup` aynı kaynaktan
gelen pencerelerin eğitim/doğrulama arasında sızmaması için kullanılır.

Desteklenen düzenler (indirilen paketlerin açılmış hâli):

- `rw-dad/`      : RW-DAD 8 kanallı 30 s uçuş kayıtları -> drone
- `drone-noise/` : DroneNoise DB gerçek üst uçuşlar -> drone
- `esc50/`       : ESC-50 + meta/esc50.csv -> helikopter / ucak / arka-plan
- `ddt/`         : DroneDetectionThesis -> klasör adından drone / helikopter / arka-plan

Sınıf adları modelin sırasıyla aynıdır: drone, helikopter, ucak, arka-plan.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

SINIFLAR = ("drone", "helikopter", "ucak", "arka-plan")
SES_UZANTILARI = (".wav", ".flac", ".ogg")


def _sesler(kok: Path) -> list[Path]:
    return sorted(
        yol for yol in kok.rglob("*")
        if yol.is_file() and yol.suffix.lower() in SES_UZANTILARI
        and not yol.name.startswith("._") and "__MACOSX" not in yol.parts
    )


def _ekle(satirlar: list[dict], yol: Path, kok: Path, sinif: str, grup: str, kaynak: str) -> None:
    satirlar.append({
        "yol": str(yol.relative_to(kok)),
        "sinif": sinif,
        "grup": grup,
        "kaynak": kaynak,
    })


def rw_dad(satirlar: list[dict], kok: Path, veri: Path) -> None:
    for yol in _sesler(veri):
        if "calib" in yol.name.lower():
            continue
        _ekle(satirlar, yol, kok, "drone", yol.stem, "rw-dad")


def drone_noise(satirlar: list[dict], kok: Path, veri: Path) -> None:
    for yol in _sesler(veri):
        ad = yol.name.lower()
        sinif = "arka-plan" if ("back" in ad or "noise" in ad or "calib" in ad) else "drone"
        _ekle(satirlar, yol, kok, sinif, yol.stem, "drone-noise")


def esc50(satirlar: list[dict], kok: Path, veri: Path) -> None:
    csvler = sorted(veri.rglob("esc50.csv"))
    if not csvler:
        print("esc50: esc50.csv bulunamadi, atlandi", file=sys.stderr)
        return
    meta = csvler[0]
    esleme = {"helicopter": "helikopter", "airplane": "ucak"}
    with open(meta, newline="", encoding="utf-8") as f:
        for satir in csv.DictReader(f):
            dosya = satir["filename"].strip()
            kategori = satir["category"].strip().lower()
            adaylar = list(meta.parent.parent.rglob(dosya))
            if not adaylar:
                continue
            _ekle(satirlar, adaylar[0], kok, esleme.get(kategori, "arka-plan"),
                  Path(dosya).stem, "esc50")


def ddt(satirlar: list[dict], kok: Path, veri: Path) -> None:
    for yol in _sesler(veri):
        parcalar = [p.lower() for p in yol.parts]
        if any("helicopter" in p or "helikopter" in p for p in parcalar):
            sinif = "helikopter"
        elif any("drone" in p or "uav" in p or "quad" in p for p in parcalar):
            sinif = "drone"
        elif any("background" in p or "noise" in p or "negative" in p for p in parcalar):
            sinif = "arka-plan"
        else:
            continue
        _ekle(satirlar, yol, kok, sinif, yol.stem, "ddt")


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="ses setlerini tek manifestte birlestir")
    ayristirici.add_argument("--veri-koku", type=Path, required=True)
    ayristirici.add_argument("--cikti", type=Path, required=True)
    ayarlar = ayristirici.parse_args()

    kok: Path = ayarlar.veri_koku
    satirlar: list[dict] = []
    for ad, islev in (
        ("rw-dad", rw_dad),
        ("drone-noise", drone_noise),
        ("esc50", esc50),
        ("ddt", ddt),
    ):
        veri = kok / ad
        if not veri.is_dir():
            print(f"{ad}: dizin yok, atlandi", file=sys.stderr)
            continue
        once = len(satirlar)
        islev(satirlar, kok, veri)
        print(f"{ad}: {len(satirlar) - once} dosya")

    if not satirlar:
        raise SystemExit("manifest bos: once indirme ve acma adimini kontrol et")

    ayarlar.cikti.parent.mkdir(parents=True, exist_ok=True)
    with open(ayarlar.cikti, "w", newline="", encoding="utf-8") as f:
        yazici = csv.DictWriter(f, fieldnames=("yol", "sinif", "grup", "kaynak"))
        yazici.writeheader()
        yazici.writerows(sorted(satirlar, key=lambda s: s["yol"]))

    sayim: dict[str, int] = {}
    kaynak_sayim: dict[str, int] = {}
    for satir in satirlar:
        sayim[satir["sinif"]] = sayim.get(satir["sinif"], 0) + 1
        kaynak_sayim[satir["kaynak"]] = kaynak_sayim.get(satir["kaynak"], 0) + 1
    print(f"toplam {len(satirlar)} dosya -> {ayarlar.cikti}")
    print("siniflar:", sayim)
    print("kaynaklar:", kaynak_sayim)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
