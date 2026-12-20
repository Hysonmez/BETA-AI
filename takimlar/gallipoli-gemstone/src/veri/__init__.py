"""RGB-D sekans okuyucularının ortak veri yapıları.

Her okuyucu (OpenLORIS, kendi D435i kayıtlarımız) aynı arayüzü sunar:
  - `ic`: kamera iç parametreleri (renk kamerasına hizalanmış derinlik varsayılır)
  - `kareler()`: Kare üreteci (renk BGR uint8, derinlik metre float32)
  - `gercek_yorunge()`: varsa (zamanlar, TUM pozları), yoksa None
Okuyucular diske hiçbir şey yazmaz.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Protocol

import numpy as np


@dataclass(frozen=True)
class IcParametreler:
    fx: float
    fy: float
    cx: float
    cy: float
    genislik: int
    yukseklik: int
    derinlik_olcegi: float = 0.001  # ham uint16 değeri * ölçek = metre

    def olcekle(self, oran: float) -> "IcParametreler":
        """Görüntü `oran` ile küçültüldüğünde geçerli iç parametreler."""
        return IcParametreler(
            self.fx * oran, self.fy * oran, (self.cx + 0.5) * oran - 0.5, (self.cy + 0.5) * oran - 0.5,
            round(self.genislik * oran), round(self.yukseklik * oran), self.derinlik_olcegi,
        )

    def matris(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=np.float64)


@dataclass
class Kare:
    zaman: float
    renk: np.ndarray  # HxWx3 BGR uint8
    derinlik: np.ndarray  # HxW float32, metre; 0 = geçersiz
    ad: str = ""


class Sekans(Protocol):
    ic: IcParametreler

    def __len__(self) -> int: ...

    def kareler(self) -> Iterator[Kare]: ...

    def gercek_yorunge(self) -> tuple[np.ndarray, np.ndarray] | None: ...
