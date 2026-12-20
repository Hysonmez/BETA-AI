"""Ham ivme verisini model girdisine çeviren ön işleme. Yalnızca numpy kullanır.

Aynı fonksiyonlar eğitimde (training/) ve kartta kullanılır; eğitim ile çıkarım arasında
ön işleme farkı oluşmaz.
"""

from __future__ import annotations

import numpy as np

from . import ayarlar


def yeniden_ornekle(zaman_sn: np.ndarray, ivme: np.ndarray, hedef_hz: float = ayarlar.ORNEKLEME_HZ,
                    baslangic_sn: float | None = None, ornek_sayisi: int | None = None) -> np.ndarray:
    """Düzensiz ya da farklı hızdaki örnekleri doğrusal aradeğerlemeyle hedef hıza taşır.

    zaman_sn: (N,) artan zaman damgaları; ivme: (N, K). IMU 102.27 Hz ürettiği için canlı
    akışta kullanılır. Doğrusal aradeğerleme 0-20 Hz bandında yeterince kayıpsızdır; IMU'nun
    kendi alçak geçiren süzgeci (~24 Hz) örtüşmeyi önler.
    """
    zaman_sn = np.asarray(zaman_sn, dtype=np.float64)
    ivme = np.asarray(ivme, dtype=np.float64)
    t0 = zaman_sn[0] if baslangic_sn is None else baslangic_sn
    if ornek_sayisi is None:
        ornek_sayisi = int(np.floor((zaman_sn[-1] - t0) * hedef_hz)) + 1
    hedef = t0 + np.arange(ornek_sayisi) / hedef_hz
    return np.stack([np.interp(hedef, zaman_sn, ivme[:, k]) for k in range(ivme.shape[1])], axis=1)


def _hareketli_ortalama(x: np.ndarray, uzunluk: int) -> np.ndarray:
    """Kanal başına merkezli hareketli ortalama; kenarlarda yansıtmalı dolgu. x: (N, K)."""
    if uzunluk <= 1:
        return x.copy()
    sol = uzunluk // 2
    sag = uzunluk - 1 - sol
    dolgulu = np.pad(x, ((sol, sag), (0, 0)), mode="reflect")
    toplam = np.cumsum(dolgulu, axis=0, dtype=np.float64)
    toplam = np.vstack([np.zeros((1, x.shape[1])), toplam])
    return (toplam[uzunluk:] - toplam[:-uzunluk]) / uzunluk


def yuksek_geciren(ivme_mg: np.ndarray, pencere_sn: float = ayarlar.YUKSEK_GECIREN_SN,
                   hz: float = ayarlar.ORNEKLEME_HZ) -> np.ndarray:
    """Yerçekimini ve yavaş eğim kaymasını kaldırır (hareketli ortalama çıkarma)."""
    x = np.asarray(ivme_mg, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    return x - _hareketli_ortalama(x, max(1, int(round(pencere_sn * hz))))


def model_girdisi(ivme_mg: np.ndarray) -> np.ndarray:
    """(N, 3) mg cinsinden 100 Hz ivme -> (1, 3, 1, N) float32 model girdisi."""
    x = yuksek_geciren(ivme_mg)
    x = np.arcsinh(x / ayarlar.OLCEK_MG)
    return np.ascontiguousarray(x.T[None, :, None, :], dtype=np.float32)


def softmax_siniflar(logit: np.ndarray) -> np.ndarray:
    """(1, 3, 1, T) logit -> (3, T) olasılık. Softmax TIDL grafında değil, CPU'da yapılır."""
    z = np.asarray(logit, dtype=np.float32).reshape(logit.shape[1], -1)
    z = z - z.max(axis=0, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=0, keepdims=True)
