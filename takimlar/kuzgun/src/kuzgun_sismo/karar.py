"""Model olasılıklarından P ve S varış zamanı seçimi."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import ayarlar


@dataclass
class Secim:
    zaman_sn: float      # pencere başından itibaren
    olasilik: float


def _tepe_zamani(egri: np.ndarray, indis: int) -> float:
    """Üç nokta parabol uydurmasıyla kare içi (alt-kare) tepe konumu, kare biriminde."""
    if 0 < indis < len(egri) - 1:
        a, b, c = egri[indis - 1], egri[indis], egri[indis + 1]
        payda = a - 2 * b + c
        if payda < 0:
            return indis + 0.5 * (a - c) / payda
    return float(indis)


def en_iyi_secim(olasilik: np.ndarray, sinif: int, esik: float) -> Secim | None:
    """Pencerede sınıfın en yüksek olasılıklı karesini seçer; eşiğin altındaysa None."""
    egri = olasilik[sinif]
    indis = int(np.argmax(egri))
    if egri[indis] < esik:
        return None
    kare = _tepe_zamani(egri, indis)
    # Kare k, [k*8, k*8+8) örneklerini temsil eder; merkezi (k + 0.5) * 0.08 s
    return Secim(zaman_sn=(kare + 0.5) * ayarlar.KARE_SN, olasilik=float(egri[indis]))


def pencere_kararlari(olasilik: np.ndarray, p_esik: float = ayarlar.P_ESIK,
                      s_esik: float = ayarlar.S_ESIK) -> tuple[Secim | None, Secim | None]:
    p = en_iyi_secim(olasilik, ayarlar.P_DALGASI, p_esik)
    s = en_iyi_secim(olasilik, ayarlar.S_DALGASI, s_esik)
    return p, s
