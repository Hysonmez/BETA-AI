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
    ) -> None:
        self.vektorler = np.ascontiguousarray(l2_normalize(vektorler), dtype=np.float32)
        self.koordinatlar = np.ascontiguousarray(koordinatlar, dtype=np.float32)
        self.karo_boyutu = int(karo_boyutu)
        self.adim = int(adim)
        self.harita_genislik = int(harita_genislik)
        self.harita_yukseklik = int(harita_yukseklik)
        self.harita_adi = str(harita_adi)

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
        np.savez_compressed(
            hedef,
            vektorler=self.vektorler.astype(np.float16),
            koordinatlar=self.koordinatlar.astype(np.float32),
            karo_boyutu=np.int32(self.karo_boyutu),
            adim=np.int32(self.adim),
            harita_genislik=np.int32(self.harita_genislik),
            harita_yukseklik=np.int32(self.harita_yukseklik),
            harita_adi=np.array(self.harita_adi),
        )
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
            )

    def tum_benzerlikler(self, sorgu_vektoru: np.ndarray) -> np.ndarray:
        """Tüm harita karolarıyla kosinüs benzerliğini tek bir matris çarpımıyla hesaplar."""
        sorgu = l2_normalize(np.asarray(sorgu_vektoru, dtype=np.float32).reshape(-1))
        return self.vektorler @ sorgu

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
