"""GNSS spoofing saldırılarının temiz uçuş verisine enjeksiyonu ve pencere örneklemesi.

Sınıflar (siniflar.txt sırasıyla):
  0 temiz        saldırı yok (GNSS gürültüsü, alıcı kalite dalgalanmaları dahil)
  1 sicrama      ani konum (ve isteğe bağlı hız) sıçraması: kaba spoofer / sinyal ele geçirme anı
  2 suruklenme   yavaş sürükleme (drag-off): konum ve hız kendi içinde TUTARLI biçimde, sabit
                 sahte ivmeyle kaydırılır; GNSS tek başına tutarlı görünür, yalnızca IMU ile çelişir
  3 gecikme      meaconing / kayıt-tekrar: GNSS gerçek hareketin d saniye gecikmiş kopyasıdır

Saldırı pencerenin içinde rastgele bir anda başlar (başlangıç ≥ 16. satır), böylece model
saldırının başlangıcını pencere içinde görmeyi öğrenir. Spoofer'lar genellikle güçlü sinyal
verdiği için saldırı sırasında uydu sayısı ve doğruluk değerleri de iyileştirilebilir (rastgele).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gnss_sim import sabit_gnss_dizisi  # noqa: E402
from ozellik import PENCERE, S  # noqa: E402

SINIFLAR = ["temiz", "sicrama", "suruklenme", "gecikme"]
POS = [S["gnss_n_m"], S["gnss_e_m"], S["gnss_d_m"]]
VEL = [S["gnss_vn"], S["gnss_ve"], S["gnss_vd"]]


def _yatay_yon(rng):
    a = rng.uniform(0, 2 * np.pi)
    return np.array([np.cos(a), np.sin(a), 0.0])


def _dikey_pay(rng) -> float:
    """3B saldırılar: yaklaşık üçte birinde saldırı yönünün belirgin bir dikey payı olur."""
    if rng.random() < 0.35:
        return float(rng.choice([-1, 1]) * rng.uniform(0.3, 0.85))
    return float(rng.uniform(-0.1, 0.1))


def _yon_3b(rng):
    d = _dikey_pay(rng)
    y = _yatay_yon(rng) * np.sqrt(1 - d * d)
    y[2] = d
    return y


def pencere_al(ucus: np.ndarray, sinif: int, rng: np.random.Generator, kart: bool = False):
    """Uçuştan bir pencere keser ve istenen saldırıyı uygular. (pencere, sinif) döner.

    kart=True: `ucus` T3-GEM-O1'in gerçek sensör kaydıdır (kart_servisi.py --kayit; araç masada
    sabit). Kartta GNSS alıcısı olmadığı için GNSS sütunları her pencerede `gnss_sim` ile yeniden
    üretilir; sabit bir araçta meaconing (gecikmeli kopya) temizden ayırt edilemez, bu alanda kullanılmaz.
    """
    gecikme_payi = 25  # meaconing için geçmiş
    bas = rng.integers(gecikme_payi, len(ucus) - PENCERE)
    if not kart and rng.random() < 0.5:
        # Dinamik bölge seçimi (kalkış, iniş, sert manevra): 8 aday başlangıçtan GNSS ivmesi en
        # büyük olanı. Sınıftan bağımsız uygulanır; model "hareket = temiz" diye öğrenmesin diye.
        adaylar = rng.integers(gecikme_payi, len(ucus) - PENCERE, 8)
        v = ucus[:, VEL]
        ivme = np.linalg.norm(np.diff(v, axis=0), axis=1)
        bas = int(max(adaylar, key=lambda b: ivme[b:b + PENCERE].sum()))
    p = ucus[bas:bas + PENCERE].astype(np.float64).copy()
    if kart:
        assert sinif != 3
        p[:, S["gnss_n_m"]:S["gnss_uydu"] + 1] = sabit_gnss_dizisi(PENCERE, rng)
    k = int(rng.integers(16, PENCERE - 8))      # saldırı başlangıcı
    tau = (np.arange(PENCERE) - k).clip(0) * 0.1  # saldırıdan beri geçen süre, s
    aktif = tau > 0
    aktif[k] = True

    if sinif == 1:  # sıçrama
        buyukluk = np.exp(rng.uniform(np.log(4.0), np.log(400.0)))
        yon = _yon_3b(rng)
        p[k:, POS] += buyukluk * yon
        if rng.random() < 0.4:
            p[k:, VEL] += rng.uniform(0.5, 4.0) * _yatay_yon(rng)
    elif sinif == 2:  # sürükleme: tutarlı konum+hız
        ivme = np.exp(rng.uniform(np.log(0.15), np.log(2.0)))
        yon = _yon_3b(rng)
        p[:, VEL] += (ivme * tau)[:, None] * yon
        p[:, POS] += (0.5 * ivme * tau ** 2)[:, None] * yon
    elif sinif == 3:  # meaconing: gecikmeli kopya
        d = int(rng.integers(5, 26))  # 0.5 - 2.5 s
        kaynak = ucus[bas - d:bas - d + PENCERE].astype(np.float64)
        for c in POS + VEL:
            p[k:, c] = kaynak[k:, c]

    if sinif != 0 and rng.random() < 0.5:  # spoofer'ın "fazla iyi" sinyali
        p[k:, S["gnss_uydu"]] = np.maximum(p[k:, S["gnss_uydu"]], rng.integers(14, 22))
        p[k:, S["gnss_hacc"]] *= rng.uniform(0.4, 1.0)

    # Gerçekçilik: alıcı gürültüsü, ara sıra çok yollu yansıma (temiz sınıfta zor negatif).
    p[:, POS] += rng.normal(0, rng.uniform(0.05, 0.6), (PENCERE, 3)).cumsum(0) * 0.15
    p[:, VEL] += rng.normal(0, rng.uniform(0.02, 0.15), (PENCERE, 3))
    if sinif == 0 and rng.random() < 0.3:
        j = rng.integers(0, PENCERE - 10)
        p[j:j + 10, POS] += rng.normal(0, 1.5, 3)
        p[j:j + 10, S["gnss_hacc"]] *= 3.0
    p[:, S["gnss_uydu"]] = np.clip(p[:, S["gnss_uydu"]] + rng.integers(-4, 2), 4, 30)
    # IMU gürültüsü ve sabit sapması (gerçek ICM-20948'e yakın)
    p[:, [S["imu_ax"], S["imu_ay"], S["imu_az"]]] += rng.normal(0, 0.06, 3) + rng.normal(0, 0.05, (PENCERE, 3))
    p[:, S["baro_irtifa_m"]] += rng.normal(0, 0.3) + rng.normal(0, 0.15, PENCERE)

    p[:, S["t_s"]] -= p[0, S["t_s"]]
    return p.astype(np.float32), sinif


def veri_seti(ucuslar: list[np.ndarray], adet: int, tohum: int,
              kart_kayitlari: list[np.ndarray] = (), kart_orani: float = 0.3):
    """Dengeli veri seti. kart_kayitlari verilirse örneklerin ~kart_orani kadarı (meaconing hariç)
    kartın gerçek sensör kayıtlarından gelir."""
    rng = np.random.default_rng(tohum)
    X, y = [], []
    for i in range(adet):
        sinif = i % len(SINIFLAR)
        kart = bool(kart_kayitlari) and sinif != 3 and rng.random() < kart_orani * 4 / 3
        kaynak = kart_kayitlari if kart else ucuslar
        ucus = kaynak[rng.integers(len(kaynak))]
        pencere, s = pencere_al(ucus, sinif, rng, kart=kart)
        X.append(pencere)
        y.append(s)
    return X, np.array(y)
