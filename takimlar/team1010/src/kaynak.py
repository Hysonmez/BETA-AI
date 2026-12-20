"""Kartta salt okunur Linux IIO ve çevrimdışı dosya oynatma."""

import csv
from math import ceil, isclose, isfinite
from pathlib import Path
import time

from src.izleme import Olcum

BASLIK = ["saniye", "temp", "rh"]
SAPMA_SINIRI = 0.25


class SaatHatasi(OSError):
    """Geçerli bir okuma saniyesi belirlenemedi."""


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
    if not any(ad == s or ad.startswith(s + " ") for s in ("T3 Gemstone O1", "T3-GEM-O1")):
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
    # Sürücü HDC2080'e de aynı adı verir. IIO ya da üst I²C aygıtını denetle.
    yol = adaylar[0]
    for aygit in (yol, yol / "device", yol.resolve().parent):
        try:
            kimlik = (aygit / "of_node/compatible").read_bytes().split(b"\0")
        except FileNotFoundError:
            continue
        if b"ti,hdc2010" not in kimlik:
            raise OSError("IIO adı eşleşti ancak cihaz ağacındaki sensör HDC2010 değil.")
        return yol
    raise OSError("Cihaz ağacında HDC2010 kimliği okunamadı (of_node/compatible).")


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
    ofset = kanal(yol, "in_temp_offset")
    if not (0 <= t <= 65535 and 0 <= rh <= 65535 and t == int(t) and rh == int(rh)):
        raise ValueError("HDC2010 ham değer/ölçek hatası.")
    # sysfs kesirleri ondalık metin olarak yuvarlar. Hesapta okunan değerleri kullan.
    if not (isclose(ts, 165000 / 65536, abs_tol=1e-6)
            and isclose(rs, 100000 / 65536, abs_tol=1e-6)
            and isclose(ofset, -15887.515151, abs_tol=1e-6)):
        raise ValueError("Ölçek veya ofset Linux HDC2010 sürücüsüyle uyuşmuyor.")
    return (t + ofset) * ts / 1000, rh * rs / 1000


class Hdc2010:
    kaynak = "CANLI • HDC2010 / IIO"

    def __init__(self):
        self.kart = kart_adi()
        self.yol = aygit_bul(Path("/sys/bus/iio/devices"))
        simdi = time.time()
        self.saniye = ceil(simdi) + 1
        self.hedef = time.monotonic() + (self.saniye - simdi)
        self.en_buyuk_sapma = 0.0
        self.son_an = self.son_saat = self.son_sapma = None
        self.onceki = None
        self.en_kisa = self.en_uzun = None

    def oku(self):
        sn, hedef = self.saniye, self.hedef
        kalan = hedef - time.monotonic()
        time.sleep(max(0.0, kalan))
        try:
            if kalan < -SAPMA_SINIRI:
                raise SaatHatasi("1 Hz hedefi geçti; geçmiş saniye için yeni okuma yapılmadı.")
            sicaklik, rh = cevir(self.yol)
        finally:
            # Hatalı saniyeyi yeniden kullanma, sonraki hedefi okuma süresiyle kaydırma.
            self.son_an = time.monotonic()
            self.son_saat = time.time()
            self.son_sapma = max(abs(self.son_an - hedef), abs(self.son_saat - sn))
            self.en_buyuk_sapma = max(self.en_buyuk_sapma, self.son_sapma)
            self.hedef += 1
            self.saniye += 1
        if self.son_sapma > SAPMA_SINIRI:
            raise SaatHatasi(f"1 Hz zamanlaması bozuldu ({self.son_sapma:.3f} s). Ölçüm geçersiz.")
        olcum = Olcum(sn, sicaklik, rh)
        if self.onceki is not None:
            ara = self.son_an - self.onceki
            self.en_kisa = min(self.en_kisa or ara, ara)
            self.en_uzun = max(self.en_uzun or ara, ara)
        self.onceki = self.son_an
        return olcum
