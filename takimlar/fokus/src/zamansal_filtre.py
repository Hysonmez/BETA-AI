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


@dataclass
class CiftHipotezDurumu:
    x: float
    y: float
    ham_x: float
    ham_y: float
    benzerlik: float
    aktif_agirlik: float
    golge_agirlik: float
    golge_xy: tuple[float, float] | None
    yeniden_kilitlendi: bool


class CiftHipotezliTakipci:
    """Canlı kamera için Çift Hipotezli Yerel Kilitli Takipçi (Dual-Hypothesis Tracker).

    1) Aktif Hipotez (Yerel Kilit): Mevcut konumun yalnızca fiziksel olarak ulaşılabilir
       yakın çevresinde (`yerel_yaricap`) arama yapar ve kare başına adımı sınırlar; böylece
       tek karelik bulanıklık, ağaç örtüsü veya baskı çizgisi nedeniyle harita ötesine
       fiziksel olarak imkânsız sıçramalar oluşmaz.
    2) Arka Plan Gölge Hipotezi (Ağırlık Birikimli Yeniden Kilitlenme): Global en iyi eşleşme
       uzak bir bölgede arka arkaya tutarlı bir küme oluşturursa gölge hipotezinin ağırlığı
       birikir; yalnızca `golge_agirlik >= aktif_agirlik` olduğunda yeni bölgeye geçiş yapılır.
    """

    def __init__(
        self,
        indeks: HaritaIndeksi,
        yerel_yaricap: float = 240.0,
        sigma_px: float = 115.0,
        maks_adim_px: float = 48.0,
        min_yerel_benzerlik: float = 0.45,
        min_golge_benzerlik: float = 0.52,
        golge_fark_esigi: float = 0.05,
    ) -> None:
        self.indeks = indeks
        self.yerel_yaricap = float(yerel_yaricap)
        self.sigma_px = float(sigma_px)
        self.maks_adim_px = float(maks_adim_px)
        self.min_yerel_benzerlik = float(min_yerel_benzerlik)
        self.min_golge_benzerlik = float(min_golge_benzerlik)
        self.golge_fark_esigi = float(golge_fark_esigi)
        self.sifirla()

    def sifirla(self) -> None:
        self.aktif_xy: np.ndarray | None = None
        self.aktif_agirlik: float = 8.0
        self.golge_xy: np.ndarray | None = None
        self.golge_agirlik: float = 0.0

    def guncelle(self, sorgu_vektoru: np.ndarray) -> CiftHipotezDurumu:
        sims = self.indeks.tum_benzerlikler(sorgu_vektoru)
        koord = self.indeks.koordinatlar
        g_idx = int(np.argmax(sims))
        g_xy = koord[g_idx].copy()
        g_sim = float(sims[g_idx])

        if self.aktif_xy is None:
            self.aktif_xy = g_xy.copy()
            self.aktif_agirlik = 10.0
            return CiftHipotezDurumu(
                x=float(self.aktif_xy[0]),
                y=float(self.aktif_xy[1]),
                ham_x=float(g_xy[0]),
                ham_y=float(g_xy[1]),
                benzerlik=g_sim,
                aktif_agirlik=self.aktif_agirlik,
                golge_agirlik=0.0,
                golge_xy=None,
                yeniden_kilitlendi=True,
            )

        # 1) Aktif konumun fiziksel yakın çevresinde yerel arama
        d_aktif = np.linalg.norm(koord - self.aktif_xy, axis=1)
        maske = d_aktif <= self.yerel_yaricap
        if not np.any(maske):
            maske = np.ones(len(koord), dtype=bool)
        idx_yerel = np.where(maske)[0]
        prior = np.exp(-0.5 * (d_aktif[idx_yerel] / self.sigma_px) ** 2)
        skor = sims[idx_yerel] + 0.06 * prior
        l_idx = int(idx_yerel[int(np.argmax(skor))])
        l_sim = float(sims[l_idx])

        # Alt-karo yumuşak yerel merkez
        l_merkez = koord[l_idx]
        d_lm = np.linalg.norm(koord[idx_yerel] - l_merkez, axis=1)
        komsu = idx_yerel[d_lm <= 145.0]
        ks = sims[komsu]
        w = np.exp(12.0 * (ks - float(np.max(ks))))
        l_xy = (w[:, None] * koord[komsu]).sum(axis=0) / max(float(w.sum()), 1e-9)

        if l_sim >= self.min_yerel_benzerlik:
            delta = 0.45 * (l_xy - self.aktif_xy)
            nrm = float(np.linalg.norm(delta))
            if nrm > self.maks_adim_px:
                delta = delta * (self.maks_adim_px / nrm)
            self.aktif_xy = self.aktif_xy + delta
            self.aktif_agirlik = min(20.0, self.aktif_agirlik + 0.5 + max(0.0, l_sim - 0.55) * 1.5)
        else:
            self.aktif_agirlik = max(5.0, self.aktif_agirlik - 0.35)

        # 2) Arka plan gölge hipotezi: uzak bölgede tutarlı küme birikimi
        yeniden = False
        g_uzaklik = float(np.linalg.norm(g_xy - self.aktif_xy))
        if g_uzaklik > self.yerel_yaricap and g_sim > l_sim + self.golge_fark_esigi and g_sim >= self.min_golge_benzerlik:
            if self.golge_xy is not None and float(np.linalg.norm(g_xy - self.golge_xy)) <= self.yerel_yaricap:
                self.golge_xy = 0.7 * self.golge_xy + 0.3 * g_xy
                self.golge_agirlik += 1.0 + max(0.0, g_sim - l_sim) * 3.5
                self.aktif_agirlik = max(5.0, self.aktif_agirlik - 0.45)
            else:
                if self.golge_agirlik > 2.0:
                    self.golge_agirlik *= 0.65
                else:
                    self.golge_xy = g_xy.copy()
                    self.golge_agirlik = 1.0

            if self.golge_xy is not None and self.golge_agirlik >= self.aktif_agirlik:
                self.aktif_xy = self.golge_xy.copy()
                self.aktif_agirlik = 10.0
                self.golge_xy = None
                self.golge_agirlik = 0.0
                yeniden = True
        else:
            self.golge_agirlik *= 0.85
            if self.golge_agirlik < 0.5:
                self.golge_xy = None
                self.golge_agirlik = 0.0

        return CiftHipotezDurumu(
            x=float(self.aktif_xy[0]),
            y=float(self.aktif_xy[1]),
            ham_x=float(g_xy[0]),
            ham_y=float(g_xy[1]),
            benzerlik=l_sim,
            aktif_agirlik=self.aktif_agirlik,
            golge_agirlik=self.golge_agirlik,
            golge_xy=(float(self.golge_xy[0]), float(self.golge_xy[1])) if self.golge_xy is not None else None,
            yeniden_kilitlendi=yeniden,
        )
