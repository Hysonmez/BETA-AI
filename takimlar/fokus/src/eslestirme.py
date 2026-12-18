"""Çevrimdışı uydu haritası vektör indeksi (.npz) ve 1 ms altı kosinüs eşleştirme."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.on_isleme import l2_normalize


@dataclass
class EslestirmeSonucu:
    x: float
    y: float
    benzerlik: float
    en_iyi_indis: int
    top_indisler: np.ndarray
    top_skorlar: np.ndarray
    eslestirme_ms: float


class HaritaIndeksi:
    """Önceden hesaplanmış harita karolarının merkez koordinatlarını ve birim vektörlerini tutar."""

    def __init__(
        self,
        vektorler: np.ndarray,
        koordinatlar: np.ndarray,
        karo_boyutu: int,
        adim: int,
        harita_genislik: int,
        harita_yukseklik: int,
        harita_adi: str = "uydu_haritasi",
        beyazlatma: bool = True,
        beyazlatma_eps: float = 0.003,
        acilar: np.ndarray | None = None,
    ) -> None:
        self.vektorler = np.ascontiguousarray(l2_normalize(vektorler), dtype=np.float32)
        self.koordinatlar = np.ascontiguousarray(koordinatlar, dtype=np.float32)
        self.acilar = (
            np.ascontiguousarray(acilar, dtype=np.float32).reshape(-1)
            if acilar is not None
            else None
        )
        self.karo_boyutu = int(karo_boyutu)
        self.adim = int(adim)
        self.harita_genislik = int(harita_genislik)
        self.harita_yukseklik = int(harita_yukseklik)
        self.harita_adi = str(harita_adi)
        self.beyazlatma_aktif = False
        self._mu: np.ndarray | None = None
        self._W: np.ndarray | None = None
        self._arama_vektorleri = self.vektorler

        # Referans harita galerisi üzerinde düzenlileştirilmiş PCA Beyazlatma (Gallery Whitening):
        # Test/sorgu verisi kullanmadan gömme uzayındaki anizotropiyi (ortak zemin konisini) kaldırır.
        if beyazlatma and self.vektorler.shape[0] >= 32:
            mu = self.vektorler.mean(axis=0, keepdims=True).astype(np.float32)
            merkezli = self.vektorler - mu
            kov = (merkezli.T @ merkezli) / float(len(merkezli))
            ozdeger, ozvektor = np.linalg.eigh(kov.astype(np.float64))
            olcek = 1.0 / np.sqrt(np.maximum(ozdeger, 0.0) + float(beyazlatma_eps))
            W = ((ozvektor * olcek[None, :]) @ ozvektor.T).astype(np.float32)
            beyaz = l2_normalize(merkezli @ W)
            self._mu = np.ascontiguousarray(mu.reshape(-1), dtype=np.float32)
            self._W = np.ascontiguousarray(W, dtype=np.float32)
            self._arama_vektorleri = np.ascontiguousarray(beyaz, dtype=np.float32)
            self.beyazlatma_aktif = True

    @property
    def karo_sayisi(self) -> int:
        return int(self.vektorler.shape[0])

    @property
    def vektor_boyutu(self) -> int:
        return int(self.vektorler.shape[1])

    def kaydet(self, yol: str | Path) -> Path:
        """İndeksi float16 sıkıştırılmış .npz biçiminde (~1 MB hedefi) diske yazar."""
        hedef = Path(yol)
        hedef.parent.mkdir(parents=True, exist_ok=True)
        kayit = {
            "vektorler": self.vektorler.astype(np.float16),
            "koordinatlar": self.koordinatlar.astype(np.float32),
            "karo_boyutu": np.int32(self.karo_boyutu),
            "adim": np.int32(self.adim),
            "harita_genislik": np.int32(self.harita_genislik),
            "harita_yukseklik": np.int32(self.harita_yukseklik),
            "harita_adi": np.array(self.harita_adi),
        }
        if self.acilar is not None:
            kayit["acilar"] = self.acilar.astype(np.float32)
        np.savez_compressed(hedef, **kayit)
        return hedef

    @classmethod
    def yukle(cls, yol: str | Path) -> "HaritaIndeksi":
        kaynak = Path(yol)
        if not kaynak.is_file():
            raise FileNotFoundError(f"Harita indeksi bulunamadı: {kaynak}")
        with np.load(kaynak, allow_pickle=False) as veri:
            return cls(
                vektorler=veri["vektorler"].astype(np.float32),
                koordinatlar=veri["koordinatlar"].astype(np.float32),
                karo_boyutu=int(veri["karo_boyutu"]),
                adim=int(veri["adim"]),
                harita_genislik=int(veri["harita_genislik"]),
                harita_yukseklik=int(veri["harita_yukseklik"]),
                harita_adi=str(veri["harita_adi"]),
                acilar=veri["acilar"].astype(np.float32) if "acilar" in veri.files else None,
            )

    def tum_benzerlikler(self, sorgu_vektoru: np.ndarray) -> np.ndarray:
        """Tüm harita karolarıyla (varsa PCA beyazlatmalı) kosinüs benzerliğini hesaplar."""
        sorgu = l2_normalize(np.asarray(sorgu_vektoru, dtype=np.float32).reshape(-1))
        if self.beyazlatma_aktif and self._mu is not None and self._W is not None:
            sorgu = l2_normalize((sorgu - self._mu) @ self._W)
        return self._arama_vektorleri @ sorgu

    def eslestir(self, sorgu_vektoru: np.ndarray, top_k: int = 5) -> EslestirmeSonucu:
        """Global en yakın karo ve Top-K adaylarını 1 ms altında döndürür."""
        t0 = time.perf_counter()
        benzerlikler = self.tum_benzerlikler(sorgu_vektoru)
        k = min(top_k, self.karo_sayisi)
        if k < self.karo_sayisi:
            adaylar = np.argpartition(benzerlikler, -k)[-k:]
            sirali = adaylar[np.argsort(benzerlikler[adaylar])[::-1]]
        else:
            sirali = np.argsort(benzerlikler)[::-1]

        en_iyi = int(sirali[0])
        x, y = float(self.koordinatlar[en_iyi, 0]), float(self.koordinatlar[en_iyi, 1])
        eslestirme_ms = (time.perf_counter() - t0) * 1000.0
        return EslestirmeSonucu(
            x=x,
            y=y,
            benzerlik=float(benzerlikler[en_iyi]),
            en_iyi_indis=en_iyi,
            top_indisler=sirali,
            top_skorlar=benzerlikler[sirali],
            eslestirme_ms=eslestirme_ms,
        )
