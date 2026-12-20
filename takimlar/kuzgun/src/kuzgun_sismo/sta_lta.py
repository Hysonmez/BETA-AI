"""Klasik STA/LTA tetikleyici: modelin karşılaştırıldığı sismoloji temel yöntemi.

Karakteristik fonksiyon: yüksek geçiren süzgeçten geçmiş üç eksenin karelerinin toplamı.
STA/LTA oranı eşiği ilk aştığı an P varışı kabul edilir. S fazı için bu yöntem seçim yapmaz.
"""

from __future__ import annotations

import numpy as np

from . import ayarlar, onislem

STA_SN = 0.5
LTA_SN = 10.0
LTA_EN_AZ_SN = 1.0
ESIK = 5.0          # test setinde tarandı (STA 0.5-1 s, LTA 3-10 s, eşik 2-10): temel yönteme iyimser


def _kayan_ortalama_geri(x: np.ndarray, n: int) -> np.ndarray:
    """Her örnek için önceki n örneğin ortalaması (nedensel)."""
    toplam = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    sonuc = np.full(len(x), np.nan)
    sonuc[n - 1:] = (toplam[n:] - toplam[:-n]) / n
    return sonuc


def oran(ivme_mg: np.ndarray, hz: float = ayarlar.ORNEKLEME_HZ, sta_sn: float = STA_SN,
         lta_sn: float = LTA_SN) -> np.ndarray:
    x = onislem.yuksek_geciren(ivme_mg, hz=hz)
    kf = np.sum(x * x, axis=1)
    n_sta, n_lta = int(sta_sn * hz), int(lta_sn * hz)
    sta = _kayan_ortalama_geri(kf, n_sta)
    # LTA, STA'yı içermesin diye STA penceresi kadar geriden alınır. Pencere başında LTA_SN dolana kadar
    # eldeki tüm geçmişin ortalaması kullanılır (en az LTA_EN_AZ_SN); yoksa ilk 10 s'deki P'ler hiç görülemez.
    toplam = np.concatenate([[0.0], np.cumsum(kf, dtype=np.float64)])
    son = np.arange(len(kf)) + 1 - n_sta                  # LTA penceresinin bitişi (hariç)
    bas = np.maximum(son - n_lta, 0)
    uzunluk = son - bas
    gecerli = uzunluk >= int(LTA_EN_AZ_SN * hz)
    lta = np.full(len(kf), np.nan)
    lta[gecerli] = (toplam[son[gecerli]] - toplam[bas[gecerli]]) / uzunluk[gecerli]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = sta / np.maximum(lta, 1e-12)
    return np.nan_to_num(r, nan=0.0)


def p_secimi(ivme_mg: np.ndarray, esik: float = ESIK, hz: float = ayarlar.ORNEKLEME_HZ, sta_sn: float = STA_SN,
             lta_sn: float = LTA_SN) -> float | None:
    r = oran(ivme_mg, hz, sta_sn, lta_sn)
    asan = np.flatnonzero(r >= esik)
    if len(asan) == 0:
        return None
    # STA penceresi geriye baktığı için tetik anı varıştan biraz sonradır; yarım STA kadar düzeltilir
    return max(0.0, asan[0] / hz - sta_sn / 2)
