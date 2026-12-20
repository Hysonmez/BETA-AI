"""Kareler arası RGB-D görsel odometri (OpenCV, CPU).

Yöntem: ORB öznitelikleri -> önceki karenin derinliğinden 3B noktalar -> Hamming eşleştirme ->
PnP-RANSAC ile önceki kameradan şimdiki kameraya dönüşüm. A53 için hızlı olsun diye görüntü
`olcek` ile küçültülür; tüm adımlar vektörize numpy/OpenCV'dir (Python döngüsü yok).

Poz kuralı: T_dunya_kamera (kamera noktasını dünyaya taşır). Dünya = ilk kamera çerçevesi
(x sağ, y aşağı, z ileri).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .veri import IcParametreler

log = logging.getLogger(__name__)
_ALT_PIKSEL_DURDURMA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 10, 0.01)


@dataclass
class OdometriAyar:
    olcek: float = 0.5  # 640x480 -> 320x240
    oznitelik_sayisi: int = 600
    piramit_seviyesi: int = 4  # kareler arası hareket küçük; az seviye = daha hassas konum
    alt_piksel: bool = True  # anahtar noktaları cornerSubPix ile iyileştir
    en_az_derinlik: float = 0.15  # metre
    en_fazla_derinlik: float = 6.0
    ransac_hata_px: float = 2.0  # küçültülmüş görüntüde yeniden izdüşüm hatası
    ransac_yineleme: int = 100
    en_az_inlier: int = 15
    en_fazla_oteleme: float = 0.5  # kareler arası, metre; üstündeki sıçramalar reddedilir


@dataclass
class OdometriSonucu:
    poz: np.ndarray  # 4x4, T_dunya_kamera
    basarili: bool
    inlier: int
    sure_ms: float


class Odometri:
    def __init__(self, ic: IcParametreler, ayar: OdometriAyar | None = None) -> None:
        self.ayar = ayar or OdometriAyar()
        self.ic = ic.olcekle(self.ayar.olcek) if self.ayar.olcek != 1.0 else ic
        self.K = self.ic.matris()
        self.orb = cv2.ORB_create(nfeatures=self.ayar.oznitelik_sayisi, nlevels=self.ayar.piramit_seviyesi,
                                  fastThreshold=12)
        self.eslestirici = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.poz = np.eye(4)
        self.kayip_sayisi = 0
        self._onceki: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None  # (3B noktalar, tanımlayıcılar, geçerli)

    def _hazirla(self, renk: np.ndarray, derinlik_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Öznitelikleri çıkarır; (N,2) pikseller, (N,32) tanımlayıcılar, (N,3) kamera noktaları döndürür."""
        boyut = (self.ic.genislik, self.ic.yukseklik)
        gri = cv2.cvtColor(renk, cv2.COLOR_BGR2GRAY) if renk.ndim == 3 else renk
        if gri.shape[::-1] != boyut:
            gri = cv2.resize(gri, boyut, interpolation=cv2.INTER_AREA)
            derinlik_m = cv2.resize(derinlik_m, boyut, interpolation=cv2.INTER_NEAREST)
        noktalar, tanim = self.orb.detectAndCompute(gri, None)
        if tanim is None or len(noktalar) == 0:
            return np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8), np.zeros((0, 3))
        px = np.array([k.pt for k in noktalar], dtype=np.float32)
        if self.ayar.alt_piksel:
            # ORB konumları piramit seviyesine göre kaba; tam çözünürlükte alt piksele iyileştir.
            px = cv2.cornerSubPix(gri, px.reshape(-1, 1, 2), (3, 3), (-1, -1), _ALT_PIKSEL_DURDURMA).reshape(-1, 2)
        u = np.clip(np.round(px[:, 0]).astype(int), 0, boyut[0] - 1)
        v = np.clip(np.round(px[:, 1]).astype(int), 0, boyut[1] - 1)
        z = derinlik_m[v, u].astype(np.float64)
        x = (px[:, 0] - self.ic.cx) * z / self.ic.fx
        y = (px[:, 1] - self.ic.cy) * z / self.ic.fy
        return px, tanim, np.stack([x, y, z], 1)

    def isle(self, renk: np.ndarray, derinlik_m: np.ndarray) -> OdometriSonucu:
        """Yeni kareyi işler ve güncel dünya pozunu döndürür."""
        t0 = time.perf_counter()
        a = self.ayar
        px, tanim, nokta = self._hazirla(renk, derinlik_m)
        gecerli = (nokta[:, 2] > a.en_az_derinlik) & (nokta[:, 2] < a.en_fazla_derinlik)

        basarili, inlier = False, 0
        if self._onceki is None:
            basarili = True  # ilk kare: dünya çerçevesi
        elif len(tanim) >= a.en_az_inlier:
            onceki_nokta, onceki_tanim, onceki_gecerli = self._onceki
            eslesmeler = self.eslestirici.match(onceki_tanim, tanim) if len(onceki_tanim) else []
            if eslesmeler:
                q = np.array([m.queryIdx for m in eslesmeler])
                t = np.array([m.trainIdx for m in eslesmeler])
                q, t = q[onceki_gecerli[q]], t[onceki_gecerli[q]]
                if len(q) >= a.en_az_inlier:
                    tamam, rvec, tvec, inl = cv2.solvePnPRansac(
                        onceki_nokta[q].astype(np.float64), px[t].astype(np.float64), self.K, None,
                        iterationsCount=a.ransac_yineleme, reprojectionError=a.ransac_hata_px,
                        confidence=0.99, flags=cv2.SOLVEPNP_EPNP,
                    )
                    if tamam and inl is not None and len(inl) >= a.en_az_inlier:
                        inl = inl.ravel()
                        # Inlier'larla yinelemeli iyileştirme (Levenberg-Marquardt)
                        rvec, tvec = cv2.solvePnPRefineLM(
                            onceki_nokta[q[inl]].astype(np.float64), px[t[inl]].astype(np.float64), self.K, None, rvec, tvec
                        )
                        R, _ = cv2.Rodrigues(rvec)
                        T_simdi_onceki = np.eye(4)
                        T_simdi_onceki[:3, :3], T_simdi_onceki[:3, 3] = R, tvec.ravel()
                        if np.linalg.norm(tvec) <= a.en_fazla_oteleme:
                            self.poz = self.poz @ np.linalg.inv(T_simdi_onceki)
                            basarili, inlier = True, int(len(inl))
        if not basarili:
            self.kayip_sayisi += 1
            log.debug("Odometri bu karede başarısız; poz korunuyor")
        self._onceki = (nokta, tanim, gecerli)
        return OdometriSonucu(self.poz.copy(), basarili, inlier, (time.perf_counter() - t0) * 1000.0)
