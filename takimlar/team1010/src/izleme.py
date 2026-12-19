"""1 Hz okuyucu sözleşmesi ve zaman damgası sabit kontrollü karşılaştırma."""

from dataclasses import dataclass
from typing import Protocol

from src.tahmin import gecerli, tahmin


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
    rh30: float

    def karsilastir(self, gercek):
        if gercek.saniye != self.t + 30:
            raise ValueError("Gerçek ölçüm t+30 anına ait olmalı.")
        return abs(self.rh30 - gercek.rh), abs(self.son - gercek.rh)


def sabitle(gecmis, model):
    if len(gecmis) != 60 or any(b.saniye != a.saniye + 1 for a, b in zip(gecmis, gecmis[1:])):
        raise ValueError("Aralıksız 60 örnek gerekli.")
    son = gecmis[-1]
    rh30, = tahmin([(o.temp, o.rh) for o in gecmis], [model])
    return Sabit(son.saniye, son.rh, rh30)
