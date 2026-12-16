"""Canlı kamera akışı için Bayesci Mekânsal-Zamansal Konum Filtresi (Ayrık Markov Konumlandırma).

Haritadaki tüm N karo üzerinde bir olasılık dağılımı (inanç vektörü) tutar:
  1) Öngörü adımı (Hareket Modeli): Önceden hesaplanan N×N Gaussian komşuluk geçiş
     matrisiyle olasılık kütlesi komşu karolara yayılır (< 0.1 ms).
  2) Gözlem güncellemesi (Görsel Olabilirlik): NPU'dan gelen anlık kosinüs benzerlikleri
     z-skorlanıp sıcaklık ölçekli softmax olabilirliğine dönüştürülerek inançla çarpılır.
  3) Yeniden kilitlenme (Kidnapping) koruması: Küçük bir düzgün taban olasılığı (eps)
     sayesinde ilk kare yanlış olsa veya kamera aniden başka bölgeye taşınsa bile filtre
     birkaç kare içinde doğru konuma kilitlenir; hiçbir zaman yanlış karoda takılı kalmaz.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.eslestirme import HaritaIndeksi


@dataclass
class FiltreliKonum:
    x: float
    y: float
    ham_x: float
    ham_y: float
    benzerlik: float
    bilesik_skor: float
    yeniden_kilitlendi: bool


class ZamansalKonumFiltresi:
    """Harita karoları üzerinde tam Bayesci (HMM / Grid) mekânsal-zamansal filtre."""

    def __init__(
        self,
        indeks: HaritaIndeksi,
        sigma_px: float = 220.0,
        olabilirlik_beta: float = 2.2,
        yeniden_kilit_eps: float = 0.03,
        komsu_yaricapi_carpani: float = 1.25,
    ) -> None:
        self.indeks = indeks
        self.sigma_px = float(sigma_px)
        self.olabilirlik_beta = float(olabilirlik_beta)
        self.yeniden_kilit_eps = float(yeniden_kilit_eps)
        self.komsu_yaricapi = float(indeks.adim) * float(komsu_yaricapi_carpani)

        # Önceden hesaplanan N×N Gaussian komşuluk geçiş matrisi (satır toplamı = 1)
        koord = indeks.koordinatlar  # (N, 2)
        fark = koord[:, None, :] - koord[None, :, :]
        mesafe2 = np.sum(fark * fark, axis=-1)
        gecis = np.exp(-0.5 * mesafe2 / (self.sigma_px ** 2)).astype(np.float32)
        gecis /= np.maximum(gecis.sum(axis=1, keepdims=True), 1e-12)
        self.gecis_matrisi = np.ascontiguousarray(gecis.T, dtype=np.float32)  # T^T: bel_pred = T^T @ bel

        self.inanc: np.ndarray | None = None
        self.son_indis: int | None = None

    def sifirla(self) -> None:
        self.inanc = None
        self.son_indis = None

    def _olabilirlik(self, benzerlikler: np.ndarray) -> np.ndarray:
        """Kosinüs benzerliklerinden ölçek-bağımsız z-skorlu görsel olabilirlik üretir."""
        ort = float(np.mean(benzerlikler))
        std = float(np.std(benzerlikler))
        z = (benzerlikler - ort) / max(std, 1e-4)
        logit = self.olabilirlik_beta * (z - float(np.max(z)))
        ol = np.exp(np.clip(logit, -40.0, 0.0)).astype(np.float32)
        return ol / max(float(np.sum(ol)), 1e-12)

    def _yerel_alt_piksel_konum(self, merkez_indis: int, agirliklar: np.ndarray) -> np.ndarray:
        """En olası karo ve hemen çevresindeki komşuların inanç-ağırlıklı koordinat ortalaması."""
        merkez = self.indeks.koordinatlar[merkez_indis]
        mesafe2 = np.sum((self.indeks.koordinatlar - merkez) ** 2, axis=1)
        maske = mesafe2 <= (self.komsu_yaricapi ** 2)
        w = agirliklar[maske]
        w_toplam = float(np.sum(w))
        if w_toplam <= 1e-12:
            return merkez.copy()
        return (w[:, None] * self.indeks.koordinatlar[maske]).sum(axis=0) / w_toplam

    def guncelle(self, sorgu_vektoru: np.ndarray) -> FiltreliKonum:
        benzerlikler = self.indeks.tum_benzerlikler(sorgu_vektoru)
        global_indis = int(np.argmax(benzerlikler))
        ham_xy = self.indeks.koordinatlar[global_indis]
        olabilirlik = self._olabilirlik(benzerlikler)
        n = self.indeks.karo_sayisi

        if self.inanc is None:
            self.inanc = olabilirlik
            en_iyi = int(np.argmax(self.inanc))
            konum = self._yerel_alt_piksel_konum(en_iyi, self.inanc)
            self.son_indis = en_iyi
            return FiltreliKonum(
                x=float(konum[0]),
                y=float(konum[1]),
                ham_x=float(ham_xy[0]),
                ham_y=float(ham_xy[1]),
                benzerlik=float(benzerlikler[en_iyi]),
                bilesik_skor=float(self.inanc[en_iyi]),
                yeniden_kilitlendi=True,
            )

        # 1) Hareket öngörüsü + yeniden kilitlenme taban olasılığı
        ongoru = self.gecis_matrisi @ self.inanc
        ongoru = (1.0 - self.yeniden_kilit_eps) * ongoru + (self.yeniden_kilit_eps / n)

        # 2) Bayesci gözlem güncellemesi
        arka = ongoru * olabilirlik
        toplam = float(np.sum(arka))
        if toplam <= 1e-12:
            self.inanc = olabilirlik
            yeniden = True
        else:
            self.inanc = arka / toplam
            yeniden = False

        en_iyi = int(np.argmax(self.inanc))
        if self.son_indis is not None:
            sicrama = float(np.linalg.norm(self.indeks.koordinatlar[en_iyi] - self.indeks.koordinatlar[self.son_indis]))
            if sicrama > self.sigma_px * 2.5:
                yeniden = True
        self.son_indis = en_iyi

        konum = self._yerel_alt_piksel_konum(en_iyi, self.inanc)
        return FiltreliKonum(
            x=float(konum[0]),
            y=float(konum[1]),
            ham_x=float(ham_xy[0]),
            ham_y=float(ham_xy[1]),
            benzerlik=float(benzerlikler[en_iyi]),
            bilesik_skor=float(self.inanc[en_iyi]),
            yeniden_kilitlendi=yeniden,
        )
