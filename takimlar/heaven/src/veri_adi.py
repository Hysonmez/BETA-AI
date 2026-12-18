"""DeepSolarEye dosya adlarını çözümler.

Örnek: solar_Wed_Jun_21_10__10__29_2017_L_0.0418221767397_I_0.260580392157.jpg
  zaman   : 21 Haziran 2017, 10:10:29
  L       : referans panele göre güç kaybı oranı (0-1)
  I       : normalize ışınım (0-1)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

DESEN = re.compile(
    r"solar_\w{3}_(?P<ay>\w{3})_(?P<gun>\d{1,2})_(?P<sa>\d{1,2})__(?P<dk>\d{1,2})__(?P<sn>\d{1,2})_"
    r"(?P<yil>\d{4})_L_(?P<L>[-+0-9.eE]+)_I_(?P<I>[-+0-9.eE]+)\.(?:jpg|jpeg|png)$",
    re.IGNORECASE,
)
AYLAR = {a: i for i, a in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}


@dataclass(frozen=True)
class Kayit:
    zaman: datetime
    kayip_yuzde: float  # 0-100
    isinim: float  # 0-1

    @property
    def gun(self) -> str:
        return self.zaman.strftime("%Y-%m-%d")


def coz(dosya_adi: str) -> Kayit | None:
    """Dosya adı biçime uymuyorsa None döndürür."""
    m = DESEN.search(dosya_adi)
    if not m or m["ay"].title() not in AYLAR:
        return None
    zaman = datetime(int(m["yil"]), AYLAR[m["ay"].title()], int(m["gun"]),
                     int(m["sa"]), int(m["dk"]), int(m["sn"]))
    kayip = min(max(float(m["L"]), 0.0), 1.0) * 100.0
    return Kayit(zaman, kayip, float(m["I"]))
