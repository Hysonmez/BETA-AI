"""Manifestteki ses dosyalarından log-mel öznitelikleri çıkarır.

Ağır işi veri sunucusunda yapmak için yazıldı: 3 GB'lık sesi yerel makineye
indirmek yerine 64x128'lik float16 yamalar (klip başına ~16 KB) üretir. Eğitim
betiği bu `.npz` parçalarını okur.

Gereksinimler: numpy, soundfile, scipy. Sunucuda:

    uv run --with numpy --with soundfile --with scipy \
        python training/ozellik_cikar.py --veri-koku ... --manifest ... --cikti ...
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

_KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_KOK / "src"))

from ozellik import karele, log_mel  # noqa: E402

HEDEF_SR = 16000
PENCERE_SN = 1.5
HOP_SN = 0.75


def _oku(yol: Path, hedef_sr: int = HEDEF_SR) -> tuple[np.ndarray, int]:
    """Ses dosyasını (örnek, kanal) float32 ve hedef örnekleme oranında okur."""
    import soundfile as sf

    veri, sr = sf.read(str(yol), dtype="float32", always_2d=True)
    if sr != hedef_sr:
        from math import gcd

        from scipy.signal import resample_poly

        bolen = gcd(int(sr), hedef_sr)
        veri = resample_poly(veri, hedef_sr // bolen, int(sr) // bolen, axis=0)
    return np.asarray(veri, dtype=np.float32), hedef_sr


def _pencereler(x: np.ndarray, sr: int) -> list[np.ndarray]:
    uzunluk = int(round(PENCERE_SN * sr))
    adim = int(round(HOP_SN * sr))
    if x.shape[0] <= uzunluk:
        eksik = uzunluk - x.shape[0]
        doldur = [(0, eksik)] + ([(0, 0)] if x.ndim == 2 else [])
        return [np.pad(x, doldur)]
    return [x[basla:basla + uzunluk] for basla in range(0, x.shape[0] - uzunluk + 1, adim)]


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="log-mel ozellik cikarimi")
    ayristirici.add_argument("--veri-koku", type=Path, required=True)
    ayristirici.add_argument("--manifest", type=Path, required=True)
    ayristirici.add_argument("--cikti", type=Path, required=True)
    ayristirici.add_argument("--parca-boyu", type=int, default=2000)
    ayristirici.add_argument("--kanal", type=int, default=-1,
                             help="-1: pencere basina rastgele kanal, >=0: sabit kanal")
    ayristirici.add_argument("--tohum", type=int, default=7)
    ayristirici.add_argument("--siniflar", default=None,
                             help="virgulle ayrilmis sabit sinif sirasi; parcalar birlestirilecekse sart")
    ayarlar = ayristirici.parse_args()
    rng = np.random.default_rng(ayarlar.tohum)

    with open(ayarlar.manifest, newline="", encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))
    if ayarlar.siniflar:
        siniflar = [s.strip() for s in ayarlar.siniflar.split(",") if s.strip()]
        bilinmeyen = {s["sinif"] for s in satirlar} - set(siniflar)
        if bilinmeyen:
            raise SystemExit(f"manifestte tanimsiz sinif: {sorted(bilinmeyen)}")
    else:
        siniflar = sorted({s["sinif"] for s in satirlar})

    ayarlar.cikti.mkdir(parents=True, exist_ok=True)
    (ayarlar.cikti / "siniflar.txt").write_text("\n".join(siniflar) + "\n", encoding="utf-8")

    tampon_x: list[np.ndarray] = []
    tampon_y: list[int] = []
    tampon_grup: list[str] = []
    tampon_kaynak: list[str] = []
    parca = 0
    hatali = 0
    toplam = 0

    def bosalt() -> None:
        nonlocal parca, tampon_x, tampon_y, tampon_grup, tampon_kaynak
        if not tampon_x:
            return
        yol = ayarlar.cikti / f"ozellik_{parca:04d}.npz"
        np.savez_compressed(
            yol,
            x=np.stack(tampon_x).astype(np.float16),
            y=np.asarray(tampon_y, dtype=np.int8),
            grup=np.asarray(tampon_grup),
            kaynak=np.asarray(tampon_kaynak),
        )
        parca += 1
        tampon_x, tampon_y, tampon_grup, tampon_kaynak = [], [], [], []
        print(f"  parca {parca} yazildi ({toplam} yama)", flush=True)

    for sira, satir in enumerate(satirlar, 1):
        yol = ayarlar.veri_koku / satir["yol"]
        try:
            x, _ = _oku(yol)
        except Exception as hata:  # bozuk/kısa dosya eğitimi durdurmasın
            hatali += 1
            print(f"atlandi {yol}: {hata}", file=sys.stderr)
            continue
        for pencere in _pencereler(x, HEDEF_SR):
            kanal = ayarlar.kanal if ayarlar.kanal >= 0 else int(rng.integers(0, pencere.shape[1]))
            ozellik = karele(log_mel(pencere[:, kanal], sample_rate=HEDEF_SR,
                                     normalize=False))
            tampon_x.append(ozellik)
            tampon_y.append(siniflar.index(satir["sinif"]))
            tampon_grup.append(satir["grup"])
            tampon_kaynak.append(satir["kaynak"])
            toplam += 1
        if len(tampon_x) >= ayarlar.parca_boyu:
            bosalt()
        if sira % 200 == 0:
            print(f"{sira}/{len(satirlar)} dosya, {toplam} yama", flush=True)

    bosalt()
    ozet = {
        "dosya": len(satirlar) - hatali,
        "hatali": hatali,
        "yama": toplam,
        "siniflar": siniflar,
        "parca": parca,
        "pencere_sn": PENCERE_SN,
        "hop_sn": HOP_SN,
    }
    (ayarlar.cikti / "ozet.json").write_text(
        json.dumps(ozet, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(ozet, ensure_ascii=False))
    return 0 if toplam else 1


if __name__ == "__main__":
    raise SystemExit(main())
