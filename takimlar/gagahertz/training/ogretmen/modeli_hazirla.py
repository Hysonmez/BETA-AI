"""Perch (öğretmen) arşivini doğrular ve TensorFlow modelini yerel diske kurar.

Yalnız PC/eğitim içindir; karta gitmez, degerlendir.sh yolunda yer almaz.
"""

import argparse
import hashlib
import os
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath

OGRETMEN_DIZINI = Path(__file__).resolve().parent
VARSAYILAN_MODEL = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "gagahertz" / "perch-v2"
MODEL_DOSYALARI = {
    "saved_model.pb",
    "fingerprint.pb",
    "variables/variables.index",
    "variables/variables.data-00000-of-00001",
    "assets/labels.csv",
    "assets/perch_v2_ebird_classes.csv",
}


def modeli_hazirla(hedef: Path, arsiv: Path | None) -> None:
    satirlar = (OGRETMEN_DIZINI / "perch-indir.txt").read_text(encoding="utf-8").splitlines()
    kayit = next(satir for satir in satirlar if satir.strip() and not satir.lstrip().startswith("#"))
    ad, adres, beklenen = kayit.split()
    hedef = hedef.expanduser().resolve()

    def kurulu() -> bool:
        isaret = hedef / "arsiv.sha256"
        return (
            isaret.is_file()
            and isaret.read_text(encoding="ascii").strip() == beklenen
            and all((hedef / ad).is_file() for ad in MODEL_DOSYALARI)
        )

    if kurulu():
        return
    if hedef.exists():
        raise ValueError(f"Model dizini mevcut ve doğrulanamadı: {hedef}. --hedef ile yeni bir dizin seçin.")

    hedef.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".perch-", dir=hedef.parent) as gecici:
        gecici = Path(gecici)
        if arsiv is None:
            arsiv = gecici / ad
            istek = urllib.request.Request(adres, headers={"User-Agent": "t3gc-olcum"})
            print("Perch v2 CPU arşivi Kaggle'dan indiriliyor…", flush=True)
            with urllib.request.urlopen(istek, timeout=60) as yanit, arsiv.open("wb") as dosya:
                shutil.copyfileobj(yanit, dosya)

        ozet = hashlib.sha256()
        with arsiv.open("rb") as dosya:
            for parca in iter(lambda: dosya.read(1 << 20), b""):
                ozet.update(parca)
        if ozet.hexdigest() != beklenen:
            raise ValueError(f"Model arşivinin SHA256 özeti uyuşmuyor: {arsiv}")

        cikan = gecici / "model"
        bulunan = set()
        with tarfile.open(arsiv, "r:gz") as paket:
            for uye in paket:
                yol = PurePosixPath(uye.name).as_posix()
                if yol not in MODEL_DOSYALARI:
                    continue
                if not uye.isfile() or yol in bulunan:
                    raise ValueError(f"Geçersiz model dosyası: {yol}")
                cikis = cikan / yol
                cikis.parent.mkdir(parents=True, exist_ok=True)
                with paket.extractfile(uye) as kaynak, cikis.open("wb") as hedef_dosya:
                    shutil.copyfileobj(kaynak, hedef_dosya)
                bulunan.add(yol)
        if MODEL_DOSYALARI - bulunan:
            raise ValueError("Model arşivinde gerekli SavedModel dosyaları eksik")
        for ad in ("LICENSE-Perch", "NOTICE-Perch"):
            shutil.copyfile(OGRETMEN_DIZINI / ad, cikan / ad)
        (cikan / "arsiv.sha256").write_text(beklenen + "\n", encoding="ascii")
        try:
            cikan.rename(hedef)
        except OSError:
            if not kurulu():
                raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hedef", type=Path, default=VARSAYILAN_MODEL)
    parser.add_argument("--arsiv", type=Path, help="Daha önce indirilen özgün Kaggle arşivi")
    secenekler = parser.parse_args()
    try:
        modeli_hazirla(secenekler.hedef, secenekler.arsiv)
    except (OSError, ValueError, tarfile.TarError) as hata:
        parser.exit(1, f"Model kurulamadı: {hata}\n")
    print(f"Perch v2 hazır: {secenekler.hedef.expanduser().resolve()}")


if __name__ == "__main__":
    main()
