"""Test görsellerinin eğitim ve doğrulama ile çakışması. Resmî skor değildir.

    py -3 src/evaluation/sizinti_denetimi.py
"""

import hashlib
import json
import re
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parents[2]
UZANTI = {".jpg", ".jpeg", ".png"}
VIDEO = re.compile(r"(v\d+_kare_\d+|s\d+_v\d+_kare_\d+|kare_\d+)", re.I)
AILE = re.compile(r"^(p\d+_s\d+|p\d+_h\d+|extra\d+|r\d+)", re.I)


def _dosyalar(kok):
    if not kok.is_dir():
        return []
    return sorted(yol for yol in kok.rglob("*") if yol.is_file() and yol.suffix.lower() in UZANTI)


def _sha(yol):
    return hashlib.sha256(yol.read_bytes()).hexdigest()


def _dhash(yol):
    import cv2 as cv
    import numpy as np

    goruntu = cv.imread(str(yol), cv.IMREAD_GRAYSCALE)
    if goruntu is None:
        return None
    kucuk = cv.resize(goruntu, (9, 8), interpolation=cv.INTER_AREA)
    fark = kucuk[:, 1:] > kucuk[:, :-1]
    deger = 0
    for bit in fark.flatten():
        deger = (deger << 1) | int(bit)
    return deger


def _hamming(a, b):
    return int((a ^ b).bit_count())


def denetle():
    gruplar = {
        "train": _dosyalar(KOK / "training" / "v19" / "veri" / "images" / "train"),
        "val": _dosyalar(KOK / "training" / "v19" / "veri" / "images" / "val"),
        "test": _dosyalar(KOK / "training" / "v19" / "veri" / "images" / "test"),
        "test_seti": _dosyalar(KOK / "test-seti" / "goruntuler"),
    }
    ozet = {ad: {yol.name: _sha(yol) for yol in yollar} for ad, yollar in gruplar.items()}
    hash_test = {}
    for ad, tablo in ozet.items():
        for dosya, deger in tablo.items():
            hash_test.setdefault(deger, []).append(ad + "/" + dosya)
    capraz_hash = []
    for deger, yerler in hash_test.items():
        kumeler = {yer.split("/", 1)[0] for yer in yerler}
        if "test" in kumeler and ({"train", "val"} & kumeler):
            capraz_hash.append({"sha256": deger, "yerler": yerler})
    kopya_test_seti = 0
    test_hash = set(ozet["test"].values())
    for deger in ozet["test_seti"].values():
        if deger in test_hash:
            kopya_test_seti += 1

    egitim = []
    for ad in ("train", "val"):
        for yol in gruplar[ad]:
            egitim.append((ad, yol.name, _dhash(yol)))
    yakin = []
    ayni_algisal = []
    for yol in gruplar["test"]:
        dh = _dhash(yol)
        if dh is None:
            continue
        for ad, dosya, diger in egitim:
            if diger is None:
                continue
            mesafe = _hamming(dh, diger)
            if mesafe == 0:
                ayni_algisal.append({"test": yol.name, "diger": ad + "/" + dosya, "hamming": 0})
            elif mesafe <= 5:
                yakin.append({"test": yol.name, "diger": ad + "/" + dosya, "hamming": mesafe})

    video = []
    aile = {}
    for yol in gruplar["test"]:
        if VIDEO.search(yol.stem):
            video.append(yol.name)
        es = AILE.search(yol.stem)
        if es:
            aile.setdefault(es.group(1).lower(), []).append(yol.name)
    egitim_video = []
    for ad in ("train", "val"):
        for yol in gruplar[ad]:
            if VIDEO.search(yol.stem) or yol.stem.startswith("extra") or yol.stem.startswith("r119"):
                egitim_video.append(ad + "/" + yol.name)

    bagimsiz_degil = {
        "hash_capraz": capraz_hash,
        "algisal_ayni": ayni_algisal,
        "algisal_yakin_hamming_5": yakin[:80],
        "algisal_yakin_sayisi": len(yakin),
        "test_video_kare": video,
        "egitim_video_veya_aktarma": egitim_video,
        "ayni_kaynak_ailesi": {ad: dosyalar for ad, dosyalar in aile.items() if len(dosyalar) > 1},
    }
    rapor = {
        "resmi_sonuc": False,
        "sayilar": {ad: len(yollar) for ad, yollar in gruplar.items()},
        "test_seti_hash_kopya": kopya_test_seti,
        "train_val_test_hash_cakisma": len(capraz_hash),
        "bagimsizligi_kanitlanamayan": bagimsiz_degil,
        "not": "Hash çakışması yoksa bile aynı video veya aynı kolaj ailesi bağımsız oturum sayılmaz.",
    }
    hedef = KOK / "cikti" / "sizinti-denetimi.json"
    hedef.write_text(json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return rapor


def main():
    rapor = denetle()
    ozet = {
        "sayilar": rapor["sayilar"],
        "test_seti_hash_kopya": rapor["test_seti_hash_kopya"],
        "train_val_test_hash_cakisma": rapor["train_val_test_hash_cakisma"],
        "algisal_ayni": len(rapor["bagimsizligi_kanitlanamayan"]["algisal_ayni"]),
        "algisal_yakin": rapor["bagimsizligi_kanitlanamayan"]["algisal_yakin_sayisi"],
        "test_video_kare": len(rapor["bagimsizligi_kanitlanamayan"]["test_video_kare"]),
        "egitim_video_veya_aktarma": len(rapor["bagimsizligi_kanitlanamayan"]["egitim_video_veya_aktarma"]),
        "aile": len(rapor["bagimsizligi_kanitlanamayan"]["ayni_kaynak_ailesi"]),
    }
    print(json.dumps(ozet, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
