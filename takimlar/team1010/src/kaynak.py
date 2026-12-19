"""Kartta salt okunur Linux IIO ve çevrimdışı dosya oynatma."""

import csv
from math import ceil, isfinite
from pathlib import Path
import time

from src.izleme import Olcum

BASLIK = ["saniye", "temp", "rh"]


class Dosya:
    kaynak = "DOSYA OYNATMA"
    kart = "yerel tekrar"

    def __init__(self, akis):
        self.satir = csv.reader(akis, strict=True)
        if next(self.satir, None) != BASLIK:
            raise ValueError("Girdi başlığı saniye,temp,rh olmalı.")

    def oku(self):
        satir = next(self.satir, None)
        if satir is None:
            raise EOFError("Sensör dosyası sona erdi.")
        if len(satir) != 3:
            raise ValueError("Yalnız saniye, sıcaklık ve RH bekleniyor.")
        sn, temp, rh = satir
        return Olcum(int(sn), float(temp), float(rh))


def kart_adi():
    yol = Path("/proc/device-tree/model")
    if not yol.is_file():
        raise OSError("O1 kartı tanınamadı. Canlı mod yalnız O1 üzerinde kullanılabilir.")
    ad = yol.read_text(encoding="ascii").strip("\x00\n")
    if "T3 Gemstone O1" not in ad and "T3-GEM-O1" not in ad:
        raise OSError("O1 kartı doğrulanamadı. Canlı okuma durdu.")
    return ad


def aygit_bul(kok):
    adaylar = []
    for yol in kok.glob("iio:device*"):
        ad = yol / "name"
        if ad.is_file() and ad.read_text(encoding="ascii").strip() == "hdc2010":
            adaylar.append(yol)
    if len(adaylar) != 1:
        raise OSError(f"Tek HDC2010 gerekli; Linux IIO üzerinde {len(adaylar)} bulundu.")
    return adaylar[0]


def kanal(yol, ad):
    deger = float((yol / ad).read_text(encoding="ascii"))
    if not isfinite(deger):
        raise ValueError("HDC2010 sonlu bir değer döndürmedi.")
    return deger


def cevir(yol):
    """IIO ABI: (ham + ofset) × ölçek. Çıktı mili-°C ve mili-% biriminde."""
    t = kanal(yol, "in_temp_raw")
    rh = kanal(yol, "in_humidityrelative_raw")
    ts = kanal(yol, "in_temp_scale")
    rs = kanal(yol, "in_humidityrelative_scale")
    if not (0 <= t <= 65535 and 0 <= rh <= 65535 and ts > 0 and rs > 0):
        raise ValueError("HDC2010 ham değer/ölçek hatası.")
    return (t + kanal(yol, "in_temp_offset")) * ts / 1000, rh * rs / 1000


class Hdc2010:
    kaynak = "CANLI • HDC2010 / IIO"

    def __init__(self):
        self.kart = kart_adi()
        self.yol = aygit_bul(Path("/sys/bus/iio/devices"))
        simdi = time.time()
        self.saniye = ceil(simdi) + 1
        self.hedef = time.monotonic() + self.saniye - simdi
        self.en_buyuk_sapma = 0.0
        self.onceki = None
        self.en_kisa = self.en_uzun = None

    def oku(self):
        time.sleep(max(0.0, self.hedef - time.monotonic()))
        sicaklik, rh = cevir(self.yol)
        an = time.monotonic()
        sapma = max(abs(an - self.hedef), abs(time.time() - self.saniye))
        self.en_buyuk_sapma = max(self.en_buyuk_sapma, sapma)
        if sapma > 0.25:
            raise OSError(f"1 Hz zamanlaması bozuldu ({sapma:.3f} s). Ölçüm geçersiz.")
        if self.onceki is not None:
            ara = an - self.onceki
            self.en_kisa = min(self.en_kisa or ara, ara)
            self.en_uzun = max(self.en_uzun or ara, ara)
        self.onceki = an
        olcum = Olcum(self.saniye, sicaklik, rh)
        self.hedef += 1
        self.saniye += 1
        return olcum
