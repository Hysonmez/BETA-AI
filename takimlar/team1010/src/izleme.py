"""1 Hz okuyucu sözleşmesi ve zaman damgası sabit kontrollü karşılaştırma."""

from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
from typing import Protocol

from src.tahmin import gecerli, ozellik, tahmin

MODEL = Path(__file__).resolve().parents[1] / "model" / "nem.json"


def paket_oku(yol=MODEL):
    paket = json.loads(yol.read_text(encoding="utf-8"))
    if (paket["surum"] != 1 or len(paket["modeller"]) != 30 or len(paket["yari_genislik"]) != 30
            or not all(isfinite(v) and v >= 0 for v in paket["yari_genislik"])):
        raise ValueError("Beklenen: 30 ufuklu Kayıp Pencere v1 modeli.")
    return paket


@dataclass(frozen=True)
class Olcum:
    saniye: int
    temp: float
    rh: float

    def __post_init__(self):
        if not isinstance(self.saniye, int) or not gecerli((self.temp, self.rh)):
            raise ValueError("Saniye, sıcaklık veya nem geçersiz.")


class Okuyucu(Protocol):
    kaynak: str  # CANLI / DOSYA / YAPAY TEST

    def oku(self) -> Olcum:
        """Bir sonraki saniye; hata durumunda ölçüm uydurulmaz."""
        ...


@dataclass(frozen=True)
class Sabit:
    t: int
    son: float
    egri: tuple[float, ...]
    araliklar: tuple[tuple[float, float], ...]
    uyarilar: tuple[str, ...]

    @property
    def rh30(self):
        return self.egri[29]

    def deger(self, saniye):
        h = saniye - self.t
        return self.egri[h - 1] if 1 <= h <= 30 else None

    def karsilastir(self, gercek):
        if gercek.saniye != self.t + 30:
            raise ValueError("Gerçek ölçüm t+30 anına ait olmalı.")
        return abs(self.rh30 - gercek.rh), abs(self.son - gercek.rh)


def uyarilar(g, x, paket):
    if any(t <= 0 or t >= 60 or rh <= 20 or rh >= 80 for t, rh in g):
        yield "HDC2010 tipik doğruluk bölgesi sınırında/dışında"
    if any(v < alt or v > ust for v, alt, ust in zip(x, paket["min"], paket["max"], strict=True)):
        yield "Eğitim aralığı dışında"
    if x[9] > paket["yayilim99"][0] or x[19] > paket["yayilim99"][1]:
        yield "Aşırı değişim (eğitim P99 üstü)"


def sabitle(gecmis, paket):
    """Canlı, dosya ve jüri için tek giriş; 60 ölçümden sonra değişmez."""
    if len(gecmis) != 60 or any(b.saniye != a.saniye + 1 for a, b in zip(gecmis, gecmis[1:])):
        raise ValueError("Aralıksız 60 örnek gerekli.")
    son = gecmis[-1]
    g = [(o.temp, o.rh) for o in gecmis]
    x = ozellik(g)
    egri = tahmin(g, paket["modeller"])
    if len(egri) != 30 or not all(isfinite(v) for v in egri):
        raise ValueError("30 sonlu tahmin gerekli.")
    mesaj = list(uyarilar(g, x, paket))
    if not all(0 <= v <= 100 for v in egri):
        mesaj.append("Fiziksel sınırı aşan tahmin 0–100 ile sınırlandı")
        egri = tuple(max(0.0, min(v, 100.0)) for v in egri)
    aralik = tuple((max(0.0, v - r), min(100.0, v + r))
                   for v, r in zip(egri, paket["yari_genislik"], strict=True))
    return Sabit(son.saniye, son.rh, egri, aralik, tuple(mesaj))
