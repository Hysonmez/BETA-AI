"""Faz seçimi metrikleri: ±tolerans içinde eşleşen P/S varışları üzerinden kesinlik, duyarlılık, F1."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import ayarlar


@dataclass
class FazSayaci:
    tolerans_sn: float = ayarlar.TOLERANS_SN
    dp: int = 0      # doğru pozitif
    yp: int = 0      # yanlış pozitif
    yn: int = 0      # yanlış negatif
    hatalar: list[float] = field(default_factory=list)   # eşleşen seçimlerin mutlak zaman hatası

    def ekle(self, gercek_sn: float | None, tahmin_sn: float | None) -> bool:
        """Bir pencereyi sayar; eşleşme olduysa True döner.

        Gerçek varış var, tahmin tolerans dışında: hem YP hem YN (yanlış yerde alarm + kaçırılan faz).
        """
        if gercek_sn is None:
            if tahmin_sn is not None:
                self.yp += 1
            return False
        if tahmin_sn is None:
            self.yn += 1
            return False
        hata = abs(tahmin_sn - gercek_sn)
        if hata <= self.tolerans_sn:
            self.dp += 1
            self.hatalar.append(hata)
            return True
        self.yp += 1
        self.yn += 1
        return False

    @property
    def kesinlik(self) -> float:
        return self.dp / (self.dp + self.yp) if self.dp + self.yp else 0.0

    @property
    def duyarlilik(self) -> float:
        return self.dp / (self.dp + self.yn) if self.dp + self.yn else 0.0

    @property
    def f1(self) -> float:
        k, d = self.kesinlik, self.duyarlilik
        return 2 * k * d / (k + d) if k + d else 0.0

    @property
    def ortalama_hata_sn(self) -> float:
        return float(np.mean(self.hatalar)) if self.hatalar else 0.0


def pga_duyarliliklari(pga_mg: list[float], eslesti: list[bool]) -> dict[str, float]:
    """PGA aralıklarına göre P duyarlılığı (yalnızca deprem içeren pencereler)."""
    sonuc = {}
    pga = np.asarray(pga_mg, dtype=float)
    es = np.asarray(eslesti, dtype=bool)
    for alt, ust in ayarlar.PGA_ARALIKLARI_MG:
        maske = (pga >= alt) & (pga < ust)
        ad = f"duyarlilik_pga_{int(alt)}_{int(ust)}mg" if np.isfinite(ust) else f"duyarlilik_pga_{int(alt)}mg_ustu"
        sonuc[ad] = float(es[maske].mean()) if maske.any() else 0.0
        sonuc[ad.replace("duyarlilik", "ornek")] = float(maske.sum())
    return sonuc


def mmi_duyarliliklari(pga_mg: list[float], eslesti: list[bool]) -> dict[str, float]:
    """Şiddet (MMI) bandına göre P duyarlılığı; bantlar ayarlar.MMI_BANTLARI_MG (Wald vd. 1999)."""
    sonuc = {}
    pga = np.asarray(pga_mg, dtype=float)
    es = np.asarray(eslesti, dtype=bool)
    for ad, alt, ust in ayarlar.MMI_BANTLARI_MG:
        maske = (pga >= alt) & (pga < ust)
        sonuc[f"duyarlilik_mmi_{ad}"] = float(es[maske].mean()) if maske.any() else 0.0
        sonuc[f"ornek_mmi_{ad}"] = float(maske.sum())
    return sonuc


def _f1(sayilar: np.ndarray) -> np.ndarray:
    """sayilar [..., 3] = (dp, yp, yn) -> F1 (2dp / (2dp + yp + yn))."""
    dp, yp, yn = sayilar[..., 0], sayilar[..., 1], sayilar[..., 2]
    payda = 2 * dp + yp + yn
    return np.where(payda > 0, 2 * dp / np.maximum(payda, 1), 0.0)


def bootstrap_f1(a: list[tuple[int, int, int]], b: list[tuple[int, int, int]] | None = None,
                 tekrar: int = ayarlar.BOOTSTRAP_TEKRAR, tohum: int = 0) -> dict[str, float]:
    """Pencere başına (dp, yp, yn) sayılarından F1 için %95 güven aralığı (yüzdelik bootstrap).

    b verilirse aynı pencereler üzerinde eşli yeniden örnekleme ile F1(a) - F1(b) farkının aralığı da döner.
    """
    a = np.asarray(a, dtype=float)
    rng = np.random.default_rng(tohum)
    idx = rng.integers(0, len(a), size=(tekrar, len(a)))
    fa = _f1(a[idx].sum(axis=1))
    sonuc = {"alt": float(np.percentile(fa, 2.5)), "ust": float(np.percentile(fa, 97.5))}
    if b is not None:
        fark = fa - _f1(np.asarray(b, dtype=float)[idx].sum(axis=1))
        sonuc.update({"fark_alt": float(np.percentile(fark, 2.5)), "fark_ust": float(np.percentile(fark, 97.5))})
    return sonuc


def yanlis_alarm_saatlik(alarm_sayisi: int, gurultu_pencere_sayisi: int,
                         pencere_sn: float = ayarlar.PENCERE_SN) -> float:
    saat = gurultu_pencere_sayisi * pencere_sn / 3600.0
    return alarm_sayisi / saat if saat > 0 else 0.0
