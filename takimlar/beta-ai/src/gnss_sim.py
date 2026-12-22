"""GNSS alıcı ve spoofer benzetimi.

T3-GEM-O1'de GNSS alıcısı yoktur; kart üstü sensörler (ICM-20948 IMU, LPS22DF barometre) R5F'teki
oxipilot tarafından okunur. Canlı demoda alıcının çıktısı bu modülle üretilir: gerçek konum
(kart masada durduğu için sabit) + gerçekçi alıcı hatası (Gauss-Markov konum hatası, beyaz hız
gürültüsü, dalgalanan uydu sayısı ve doğruluk). Spoofer sınıfı da saldırıları uygular.
Aynı kod eğitimde "kart alanı" pencerelerini üretmek için de kullanılır.
"""

from __future__ import annotations

import math

import numpy as np

# Herkese açık, kişisel olmayan bir referans noktası (eski Atatürk Havalimanı, İstanbul).
EV_LAT, EV_LON, EV_ALT_M = 40.97690, 28.81460, 50.0
DT = 0.1
R_DUNYA = 6378137.0


def ned_to_latlon(n: float, e: float) -> tuple[float, float]:
    lat = EV_LAT + math.degrees(n / R_DUNYA)
    lon = EV_LON + math.degrees(e / (R_DUNYA * math.cos(math.radians(EV_LAT))))
    return lat, lon


class GnssAlici:
    """10 Hz alıcı çıktısı: (konum NED m, hız NED m/s, hacc m, sacc m/s, uydu)."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.tau = rng.uniform(15.0, 60.0)
        self.sigma = np.array([0.5, 0.5, 0.9]) * rng.uniform(0.6, 1.6)
        self.hata = self.rng.normal(0, self.sigma)
        self.uydu = float(rng.integers(11, 18))
        self.hacc = rng.uniform(0.7, 1.3)

    def adim(self, gercek_pos=(0.0, 0.0, 0.0), gercek_vel=(0.0, 0.0, 0.0)):
        a = math.exp(-DT / self.tau)
        eski = self.hata.copy()
        self.hata = a * self.hata + math.sqrt(1 - a * a) * self.rng.normal(0, self.sigma)
        pos = np.asarray(gercek_pos, float) + self.hata
        vel = np.asarray(gercek_vel, float) + (self.hata - eski) / DT * 0.3 + self.rng.normal(0, 0.03, 3)
        if self.rng.random() < 0.01:
            self.uydu = float(np.clip(self.uydu + self.rng.choice([-1, 1]), 8, 22))
        self.hacc = float(np.clip(self.hacc + self.rng.normal(0, 0.01), 0.5, 2.5))
        sacc = 0.2 + 0.05 * self.rng.random()
        return pos, vel, self.hacc, sacc, self.uydu


class Spoofer:
    """Alıcı çıktısını saldırı türüne göre değiştirir.

    suruklenme: konum ve hız TUTARLI biçimde sabit sahte ivmeyle kaydırılır (yavaş drag-off).
    sicrama:    konum bir anda ofsetle kaydırılır ve öyle kalır.
    İkisi de yatay (2B) ya da dikey bileşenli (3B: sahte tırmanma/alçalma) olabilir.
    """

    def __init__(self):
        self.tur = "temiz"
        self.t = 0.0
        self.yon = np.array([1.0, 0.0, 0.0])
        self.ivme = 0.5
        self.ofset = 0.0

    def baslat(self, tur: str, ivme: float = 0.5, ofset: float = 60.0, aci_derece: float | None = None,
               dikey: float = 0.0):
        """dikey ∈ [-1, 1]: saldırı yönünün dikey payı (3B spoofing; − yukarı, NED'de D aşağı)."""
        aci = math.radians(aci_derece if aci_derece is not None else np.random.uniform(0, 360))
        self.tur, self.t, self.ivme, self.ofset = tur, 0.0, ivme, ofset
        yatay = math.sqrt(max(0.0, 1.0 - dikey * dikey))
        self.yon = np.array([yatay * math.cos(aci), yatay * math.sin(aci), dikey])

    def durdur(self):
        self.tur = "temiz"

    def uygula(self, pos, vel, uydu):
        if self.tur == "temiz":
            return pos, vel, uydu
        self.t += DT
        if self.tur == "suruklenme":
            pos = pos + 0.5 * self.ivme * self.t ** 2 * self.yon
            vel = vel + self.ivme * self.t * self.yon
        elif self.tur == "sicrama":
            pos = pos + self.ofset * self.yon
        return pos, vel, max(uydu, 18.0)  # spoofer'ın "fazla iyi" sinyali


def sabit_gnss_dizisi(n: int, rng: np.random.Generator) -> np.ndarray:
    """Duran bir araç için n satırlık temiz alıcı çıktısı: (n, 9) = pos3, vel3, hacc, sacc, uydu."""
    alici = GnssAlici(rng)
    out = np.empty((n, 9))
    for i in range(n):
        p, v, h, s, u = alici.adim()
        out[i, :3], out[i, 3:6], out[i, 6:] = p, v, (h, s, u)
    return out
