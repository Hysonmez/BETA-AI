"""test-seti/ okuyucusu.

Biçim (test-seti/README.md):
  siniflar.txt      gurultu, p_dalgasi, s_dalgasi (modelin çıkış sırası)
  etiketler.csv     dosya_adi,sinif_no,p_varis_sn,s_varis_sn,pga_mg,kaynak,ornekleme_hz
                    sinif_no: 0 = yalnız gürültü penceresi, 1 = deprem içeren pencere
                    p_varis_sn / s_varis_sn: pencere başından saniye; yoksa -1
  ornekler/*.csv    başlık: t,ax,ay,az  (t saniye, ivme mg)
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import ayarlar, onislem


@dataclass
class Ornek:
    ad: str
    deprem: bool
    p_sn: float | None
    s_sn: float | None
    pga_mg: float
    kaynak: str
    ivme_mg: np.ndarray        # (3000, 3), 100 Hz


def _sayi_ya_da_yok(metin: str) -> float | None:
    deger = float(metin)
    return None if deger < 0 else deger


def ornek_dosyasi_oku(yol: Path, hz: float) -> np.ndarray:
    veri = np.loadtxt(yol, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    zaman, ivme = veri[:, 0], veri[:, 1:4]
    n = ayarlar.PENCERE_ORNEK
    if abs(hz - ayarlar.ORNEKLEME_HZ) > 1e-6 or len(ivme) != n:
        ivme = onislem.yeniden_ornekle(zaman, ivme, baslangic_sn=zaman[0], ornek_sayisi=n)
    return ivme


def test_setini_oku(dizin: str | Path) -> list[Ornek]:
    dizin = Path(dizin)
    siniflar = [s.strip() for s in (dizin / "siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    if tuple(siniflar) != ayarlar.SINIFLAR:
        raise ValueError(f"siniflar.txt beklenen sırada değil: {siniflar} != {list(ayarlar.SINIFLAR)}")
    ornekler = []
    with open(dizin / "etiketler.csv", encoding="utf-8", newline="") as dosya:
        for satir in csv.DictReader(dosya):
            hz = float(satir.get("ornekleme_hz") or ayarlar.ORNEKLEME_HZ)
            ornekler.append(Ornek(
                ad=satir["dosya_adi"],
                deprem=int(satir["sinif_no"]) == 1,
                p_sn=_sayi_ya_da_yok(satir["p_varis_sn"]),
                s_sn=_sayi_ya_da_yok(satir["s_varis_sn"]),
                pga_mg=float(satir["pga_mg"]),
                kaynak=satir.get("kaynak", ""),
                ivme_mg=ornek_dosyasi_oku(dizin / "ornekler" / satir["dosya_adi"], hz),
            ))
    return ornekler
