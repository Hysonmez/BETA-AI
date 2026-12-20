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
import math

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
    z_skor: float = 0.0
    kilitli: bool = True
    aci_derece: float | None = None


class CiftHipotezliTakipci:
    """Canlı kamera için Z-Skorlu, Optik Akış Destekli Çift Hipotezli Yerel Kilitli Takipçi.

    1) Z-Skoru ve Boş Kare Reddi: Gallery Whitening sonrası benzerlik dağılımının z-skorunu
       kullanır; boş duvar/masa veya aşırı bulanık karelerde (`z < min_global_z`) yanlış
       kilit oluşturmaz ve mevcut konumu bozmaz.
    2) Optik Akış Hareket Kapısı: `hareket_px` (faz korelasyon) küçükken adım ve sönümlemeyi
       daraltarak kamera sabitken oluşan harita titremesini yok eder.
    3) Düzeltilmiş Çift Hipotez Kilit Ağırlığı: Uzak bir aday yerel eşleşmeyi belirgin
       biçimde geçerken (`g_z > l_z + golge_z_farki`) aktif kilidi kesinlikle artırmaz;
       yalnızca tutarlı gölge kümesi biriktiğinde temiz yeniden kilitlenme yapar.
    """

    def __init__(
        self,
        indeks: HaritaIndeksi,
        yerel_yaricap: float = 260.0,
        sigma_px: float = 125.0,
        maks_adim_px: float = 48.0,
        min_global_z: float = 2.65,
        min_ilk_kilit_z: float = 3.05,
        min_yerel_z: float = 2.25,
        min_golge_z: float = 3.60,
        golge_z_farki: float = 0.75,
    ) -> None:
        self.indeks = indeks
        self.yerel_yaricap = float(yerel_yaricap)
        self.sigma_px = float(sigma_px)
        self.maks_adim_px = float(maks_adim_px)
        self.min_global_z = float(min_global_z)
        self.min_ilk_kilit_z = float(min_ilk_kilit_z)
        self.min_yerel_z = float(min_yerel_z)
        self.min_golge_z = float(min_golge_z)
        self.golge_z_farki = float(golge_z_farki)
        self.sifirla()

    def sifirla(self) -> None:
        self.aktif_xy: np.ndarray | None = None
        self.aktif_agirlik: float = 0.0
        self.aktif_aci: float | None = None
        self.golge_xy: np.ndarray | None = None
        self.golge_agirlik: float = 0.0

    def _harita_sinirla(self, xy: np.ndarray) -> np.ndarray:
        r = float(self.indeks.karo_boyutu) * 0.5
        x = float(np.clip(xy[0], r, max(r, self.indeks.harita_genislik - r)))
        y = float(np.clip(xy[1], r, max(r, self.indeks.harita_yukseklik - r)))
        return np.array([x, y], dtype=np.float32)

    def _optik_harita_kaymasi(
        self,
        optik_delta_xy: tuple[float, float] | None,
        maks_px: float = 32.0,
    ) -> np.ndarray | None:
        """Kamera koordinatındaki faz korelasyonu kaymasını (224px ölçeğinde) aktif açı ile harita (dX, dY)'ye çevirir."""
        if optik_delta_xy is None or self.aktif_aci is None:
            return None
        dx, dy = float(optik_delta_xy[0]), float(optik_delta_xy[1])
        mag = math.hypot(dx, dy)
        if mag < 1.0:
            return np.zeros(2, dtype=np.float32)
        rad = math.radians(self.aktif_aci)
        dX = -(math.cos(rad) * dx - math.sin(rad) * dy)
        dY = -(math.sin(rad) * dx + math.cos(rad) * dy)
        if mag > maks_px:
            olcek = maks_px / mag
            dX *= olcek
            dY *= olcek
        return np.array([dX, dY], dtype=np.float32)

    def _aci_guncelle(self, yeni_aci: float, alpha: float = 0.28) -> None:
        if self.aktif_aci is None:
            self.aktif_aci = float(yeni_aci) % 360.0
            return
        r0 = math.radians(self.aktif_aci)
        r1 = math.radians(float(yeni_aci))
        s = (1.0 - alpha) * math.sin(r0) + alpha * math.sin(r1)
        c = (1.0 - alpha) * math.cos(r0) + alpha * math.cos(r1)
        self.aktif_aci = math.degrees(math.atan2(s, c)) % 360.0

    def optik_akis_ile_ilerlet(self, optik_delta_xy: tuple[float, float] | None) -> tuple[float, float] | None:
        """Bulanık veya A4 birleşim çizgisi karelerinde konumu yönlü optik akış öngörüsüyle sürdürür (HOP)."""
        if self.aktif_xy is None:
            return None
        d_map = self._optik_harita_kaymasi(optik_delta_xy, maks_px=26.0)
        if d_map is not None:
            self.aktif_xy = self._harita_sinirla(self.aktif_xy + 0.70 * d_map)
        return float(self.aktif_xy[0]), float(self.aktif_xy[1])

    def guncelle(
        self,
        sorgu_vektoru: np.ndarray,
        hareket_px: float | None = None,
        optik_delta_xy: tuple[float, float] | None = None,
    ) -> CiftHipotezDurumu:
        sims = self.indeks.tum_benzerlikler(sorgu_vektoru)
        koord = self.indeks.koordinatlar
        acilar = self.indeks.acilar
        ort = float(np.mean(sims))
        std = max(float(np.std(sims)), 1e-4)
        zs = (sims - ort) / std

        g_idx = int(np.argmax(zs))
        g_xy = koord[g_idx].copy()
        g_sim = float(sims[g_idx])
        g_z = float(zs[g_idx])

        # Boş duvar / aşırı bulanık karede yanlış kilit üretme; mevcut kilit varsa optik akışla akıcı sürdür
        if g_z < self.min_global_z:
            if self.aktif_xy is None:
                return CiftHipotezDurumu(
                    x=float(self.indeks.harita_genislik * 0.5),
                    y=float(self.indeks.harita_yukseklik * 0.5),
                    ham_x=float(g_xy[0]),
                    ham_y=float(g_xy[1]),
                    benzerlik=g_sim,
                    aktif_agirlik=0.0,
                    golge_agirlik=0.0,
                    golge_xy=None,
                    yeniden_kilitlendi=False,
                    z_skor=g_z,
                    kilitli=False,
                    aci_derece=None,
                )
            d_hold = self._optik_harita_kaymasi(optik_delta_xy, maks_px=26.0)
            if d_hold is not None:
                self.aktif_xy = self._harita_sinirla(self.aktif_xy + 0.65 * d_hold)
            return CiftHipotezDurumu(
                x=float(self.aktif_xy[0]),
                y=float(self.aktif_xy[1]),
                ham_x=float(g_xy[0]),
                ham_y=float(g_xy[1]),
                benzerlik=g_sim,
                aktif_agirlik=self.aktif_agirlik,
                golge_agirlik=self.golge_agirlik,
                golge_xy=(float(self.golge_xy[0]), float(self.golge_xy[1])) if self.golge_xy is not None else None,
                yeniden_kilitlendi=False,
                z_skor=g_z,
                kilitli=True,
                aci_derece=self.aktif_aci,
            )

        if self.aktif_xy is None:
            if g_z < self.min_ilk_kilit_z:
                return CiftHipotezDurumu(
                    x=float(self.indeks.harita_genislik * 0.5),
                    y=float(self.indeks.harita_yukseklik * 0.5),
                    ham_x=float(g_xy[0]),
                    ham_y=float(g_xy[1]),
                    benzerlik=g_sim,
                    aktif_agirlik=0.0,
                    golge_agirlik=0.0,
                    golge_xy=None,
                    yeniden_kilitlendi=False,
                    z_skor=g_z,
                    kilitli=False,
                    aci_derece=None,
                )
            self.aktif_xy = g_xy.copy()
            self.aktif_agirlik = 9.0
            self.aktif_aci = float(acilar[g_idx]) % 360.0 if acilar is not None else None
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
                z_skor=g_z,
                kilitli=True,
                aci_derece=self.aktif_aci,
            )

        # 1) Optik akış öngörüsü + aktif konumun fiziksel yakın çevresinde yerel arama
        sabit_kare = hareket_px is not None and hareket_px < 1.2
        d_map = None if sabit_kare else self._optik_harita_kaymasi(optik_delta_xy, maks_px=34.0)
        ongoru_xy = self._harita_sinirla(self.aktif_xy + 0.75 * d_map) if d_map is not None else self.aktif_xy

        d_aktif = np.linalg.norm(koord - ongoru_xy, axis=1)
        maske = d_aktif <= self.yerel_yaricap
        if not np.any(maske):
            maske = np.ones(len(koord), dtype=bool)
        idx_yerel = np.where(maske)[0]
        prior = np.exp(-0.5 * (d_aktif[idx_yerel] / self.sigma_px) ** 2)
        skor = zs[idx_yerel] + 0.35 * prior
        l_idx = int(idx_yerel[int(np.argmax(skor))])
        l_sim = float(sims[l_idx])
        l_z = float(zs[l_idx])

        # Alt-karo yumuşak yerel merkez (stride=64'te daha keskin komşuluk yarıçapı)
        l_merkez = koord[l_idx]
        komsu_r = min(145.0, max(95.0, float(self.indeks.adim) * 1.65))
        d_lm = np.linalg.norm(koord[idx_yerel] - l_merkez, axis=1)
        komsu = idx_yerel[d_lm <= komsu_r]
        kz = zs[komsu]
        w = np.exp(2.2 * (kz - float(np.max(kz))))
        l_xy = (w[:, None] * koord[komsu]).sum(axis=0) / max(float(w.sum()), 1e-9)

        # Uzak bir aday yerel eşleşmeyi belirgin şekilde yeniyor mu?
        g_uzaklik = float(np.linalg.norm(g_xy - ongoru_xy))
        uzak_kazaniyor = (
            g_uzaklik > self.yerel_yaricap
            and g_z > l_z + self.golge_z_farki
            and g_z >= self.min_golge_z
        )

        if l_z >= self.min_yerel_z and not uzak_kazaniyor:
            # Optik akış hareket büyüklüğüne göre dinamik yumuşatma ve adım sınırı
            if hareket_px is not None:
                if hareket_px < 1.2:
                    alpha, maks_adim = 0.10, 12.0
                elif hareket_px < 4.5:
                    alpha, maks_adim = 0.35, 34.0
                else:
                    alpha, maks_adim = 0.55, 56.0
            else:
                alpha, maks_adim = 0.45, self.maks_adim_px

            baz_xy = ongoru_xy
            delta = alpha * (l_xy - baz_xy)
            nrm = float(np.linalg.norm(delta))
            if nrm > maks_adim:
                delta = delta * (maks_adim / nrm)
            self.aktif_xy = self._harita_sinirla(baz_xy + delta)
            self.aktif_agirlik = min(18.0, self.aktif_agirlik + 0.55)
            if acilar is not None:
                self._aci_guncelle(float(acilar[l_idx]), alpha=0.28)
        else:
            # Uzak aday kazanıyorsa veya yerel eşleşme zayıfsa aktif kilidi ASLA artırma; zayıflat
            azalis = 0.55 if uzak_kazaniyor else 0.30
            self.aktif_agirlik = max(4.5, self.aktif_agirlik - azalis)
            if (not uzak_kazaniyor) and d_map is not None:
                self.aktif_xy = self._harita_sinirla(self.aktif_xy + 0.65 * d_map)

        # 2) Arka plan gölge hipotezi: uzak bölgede tutarlı küme birikimi
        yeniden = False
        if uzak_kazaniyor:
            if self.golge_xy is not None and float(np.linalg.norm(g_xy - self.golge_xy)) <= self.yerel_yaricap:
                self.golge_xy = 0.72 * self.golge_xy + 0.28 * g_xy
                self.golge_agirlik += 1.0 + min(2.0, max(0.0, g_z - l_z)) * 0.9
            else:
                if self.golge_agirlik > 2.5:
                    self.golge_agirlik *= 0.65
                else:
                    self.golge_xy = g_xy.copy()
                    self.golge_agirlik = 1.0

            if self.golge_xy is not None and self.golge_agirlik >= max(self.aktif_agirlik, 15.0):
                self.aktif_xy = self.golge_xy.copy()
                self.aktif_agirlik = 9.0
                self.aktif_aci = float(acilar[g_idx]) % 360.0 if acilar is not None else None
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
            z_skor=l_z if not yeniden else g_z,
            kilitli=True,
            aci_derece=self.aktif_aci,
        )
