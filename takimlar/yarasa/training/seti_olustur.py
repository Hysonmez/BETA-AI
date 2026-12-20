"""Test manifestinden jüriye verilecek WAV'ları üretir.

Her dosyadan 3 s'lik bir pencere alınır, en yüksek enerjili kanal seçilir, 16 kHz
mono 16-bit PCM yazılır. Seviye **değiştirilmez**; modelin log-mel normalizasyonu
zaten seviyeden bağımsızdır. Dosya adları küçük harf, rakam ve tireden oluşur.
"""

from __future__ import annotations

import argparse
import csv
import json
import wave
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

HEDEF_SR = 16000
SURE = 3.0

LISANSLAR = {
    "rw-dad": "CC BY 4.0 — RW-DAD, Fraunhofer IDMT, Zenodo 17525811",
    "ddt": "CC0 — DroneDetectionThesis, github.com/DroneDetectionThesis/Drone-detection-dataset",
    "esc50": "CC BY-NC 3.0 — ESC-50 (test setine giremez)",
}


def _oku(yol: Path) -> np.ndarray:
    veri, sr = sf.read(str(yol), dtype="float32", always_2d=True)
    kanal = int(np.argmax(np.mean(veri.astype(np.float64) ** 2, axis=0)))
    x = veri[:, kanal]
    if sr != HEDEF_SR:
        bolen = gcd(int(sr), HEDEF_SR)
        x = resample_poly(x, HEDEF_SR // bolen, int(sr) // bolen).astype(np.float32)
    return np.asarray(x, dtype=np.float32)


def _pencere(x: np.ndarray) -> np.ndarray:
    uzunluk = int(round(SURE * HEDEF_SR))
    if x.size <= uzunluk:
        return np.pad(x, (0, uzunluk - x.size))
    basla = (x.size - uzunluk) // 2
    return x[basla:basla + uzunluk]


def _yaz(yol: Path, x: np.ndarray) -> None:
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(yol), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(HEDEF_SR)
        f.writeframes(pcm.tobytes())


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="test seti WAV uretimi")
    ayristirici.add_argument("--veri-koku", type=Path, required=True)
    ayristirici.add_argument("--manifest", type=Path, required=True)
    ayristirici.add_argument("--cikti", type=Path, required=True)
    ayarlar = ayristirici.parse_args()

    with open(ayarlar.manifest, newline="", encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))
    ayarlar.cikti.mkdir(parents=True, exist_ok=True)

    sayac: dict[str, int] = {}
    etiketler, kaynaklar = [], []
    for satir in satirlar:
        sinif = satir["sinif"]
        sayac[sinif] = sayac.get(sinif, 0) + 1
        ad = f"{sinif}-{sayac[sinif]:03d}.wav"
        x = _pencere(_oku(ayarlar.veri_koku / satir["yol"]))
        _yaz(ayarlar.cikti / ad, x)
        etiketler.append({"dosya_adi": ad, "sinif": sinif, "azimut": ""})
        kaynaklar.append({
            "dosya_adi": ad,
            "kaynak": satir["kaynak"],
            "lisans": LISANSLAR.get(satir["kaynak"], "bilinmiyor"),
            "ozgun_dosya": satir["yol"],
        })

    with open(ayarlar.cikti / "etiketler.csv", "w", newline="", encoding="utf-8") as f:
        y = csv.DictWriter(f, fieldnames=("dosya_adi", "sinif", "azimut"))
        y.writeheader(); y.writerows(etiketler)
    with open(ayarlar.cikti / "kaynaklar.csv", "w", newline="", encoding="utf-8") as f:
        y = csv.DictWriter(f, fieldnames=("dosya_adi", "kaynak", "lisans", "ozgun_dosya"))
        y.writeheader(); y.writerows(kaynaklar)
    (ayarlar.cikti / "siniflar.txt").write_text(
        "\n".join(sorted(sayac)) + "\n", encoding="utf-8")

    ozet = {"dosya": len(etiketler), "siniflar": sayac, "sure_sn": SURE, "sr": HEDEF_SR}
    (ayarlar.cikti / "ozet.json").write_text(
        json.dumps(ozet, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(ozet, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
