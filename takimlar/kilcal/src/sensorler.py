"""Kart üstü ortam sensörleri (T3-GEM-O1): HDC2010 (sıcaklık/nem), LPS22DF (basınç), ICM-20948 (ivme/titreşim).

Önce Linux IIO (/sys/bus/iio/devices) okunur; IIO'da olmayan sensör için isteğe bağlı doğrudan I2C (/dev/i2c-N,
kimlik yazmacı doğrulanarak). Hiçbiri yoksa ya da izin yoksa sessizce boş sözlük döner; çıkarımı asla durdurmaz.

    s = Sensorler(i2c=True); s.oku() -> {"sicaklik_c": 24.1, "nem_yuzde": 41.2, "basinc_hpa": 1012.3,
                                         "ivme_g": 1.001, "titresim_g": 0.0021}
"""
from __future__ import annotations

import fcntl
import glob
import math
import os
import time
from pathlib import Path

IIO = Path(os.environ.get("SENSOR_IIO_KOKU", "/sys/bus/iio/devices"))  # test için değiştirilebilir
I2C_SLAVE = 0x0703


def _sayi(yol: Path):
    try:
        return float(yol.read_text().strip())
    except (OSError, ValueError):
        return None


class _IioKanal:
    """IIO kanal değeri: *_input varsa o, yoksa (raw + offset) * scale."""

    def __init__(self, cihaz: Path, onek: str):
        self.giris = cihaz / f"{onek}_input"
        self.ham = cihaz / f"{onek}_raw"
        tip = onek.rsplit("_", 1)[0] if onek.endswith(("_x", "_y", "_z")) else onek
        self.olcek = _sayi(cihaz / f"{onek}_scale") or _sayi(cihaz / f"{tip}_scale") or 1.0
        self.kayma = _sayi(cihaz / f"{onek}_offset") or _sayi(cihaz / f"{tip}_offset") or 0.0

    def var(self):
        return self.giris.exists() or self.ham.exists()

    def oku(self):
        if self.giris.exists():
            return _sayi(self.giris)
        h = _sayi(self.ham)
        return None if h is None else (h + self.kayma) * self.olcek


class _I2c:
    def __init__(self, yol: str, adres: int):
        self.fd = os.open(yol, os.O_RDWR)
        fcntl.ioctl(self.fd, I2C_SLAVE, adres)  # sürücü bağlıysa EBUSY -> çağıran atlar

    def yaz(self, *b):
        os.write(self.fd, bytes(b))

    def oku(self, yazmac: int, n: int) -> bytes:
        os.write(self.fd, bytes([yazmac]))
        return os.read(self.fd, n)

    def kapat(self):
        os.close(self.fd)


def _i2c_bul(adresler, kimlik):
    """kimlik(bag) True dönen ilk (bus, adres) bağlantısı ya da None."""
    for yol in sorted(glob.glob("/dev/i2c-*")):
        for a in adresler:
            try:
                b = _I2c(yol, a)
            except OSError:
                continue
            try:
                if kimlik(b):
                    return b
            except OSError:
                pass
            b.kapat()
    return None


class Sensorler:
    def __init__(self, i2c: bool = True, ornek: int = 8):
        self.ornek = ornek
        self.k: dict[str, object] = {}
        self.ivme = None
        self.i2c_hdc = self.i2c_lps = self.i2c_icm = None
        self.kaynaklar: list[str] = []
        try:
            self._iio_tara()
            if i2c:
                self._i2c_tara()
        except Exception:  # sensör hiçbir koşulda çıkarımı durdurmaz
            pass

    # ---- IIO ----
    def _iio_tara(self):
        for c in sorted(IIO.glob("iio:device*")):
            ad = (c / "name").read_text().strip() if (c / "name").exists() else c.name
            for anahtar, onek in (("sicaklik_c", "in_temp"), ("nem_yuzde", "in_humidityrelative"),
                                  ("basinc_hpa", "in_pressure")):
                k = _IioKanal(c, onek)
                if anahtar not in self.k and k.var():
                    self.k[anahtar] = k
                    self.kaynaklar.append(f"{ad}:{anahtar}")
            if self.ivme is None and _IioKanal(c, "in_accel_x").var():
                self.ivme = [_IioKanal(c, f"in_accel_{e}") for e in "xyz"]
                self.kaynaklar.append(f"{ad}:ivme")

    # ---- doğrudan I2C (IIO'da yoksa) ----
    def _i2c_tara(self):
        if "sicaklik_c" not in self.k:  # HDC2010: üretici 0x5449, cihaz 0x07D0
            self.i2c_hdc = _i2c_bul((0x40, 0x41), lambda b: b.oku(0xFC, 4) == bytes([0x49, 0x54, 0xD0, 0x07]))
            if self.i2c_hdc:
                self.kaynaklar.append("hdc2010(i2c)")
        if "basinc_hpa" not in self.k:  # LPS22DF: WHO_AM_I 0x0F = 0xB4
            self.i2c_lps = _i2c_bul((0x5C, 0x5D), lambda b: b.oku(0x0F, 1) == b"\xb4")
            if self.i2c_lps:
                self.i2c_lps.yaz(0x10, 0x18)  # CTRL_REG1: sürekli ölçüm (ODR 10 Hz)
                self.kaynaklar.append("lps22df(i2c)")
        if self.ivme is None:  # ICM-20948: WHO_AM_I 0x00 = 0xEA (yazmaç bankası 0)
            self.i2c_icm = _i2c_bul((0x68, 0x69), lambda b: b.yaz(0x7F, 0x00) or b.oku(0x00, 1) == b"\xea")
            if self.i2c_icm:
                self.i2c_icm.yaz(0x06, 0x01)  # PWR_MGMT_1: uykudan çık, otomatik saat
                time.sleep(0.02)
                self.kaynaklar.append("icm20948(i2c)")

    def _ivme_oku(self):
        """g cinsinden |a| (IIO m/s² -> g)."""
        if self.ivme:
            v = [k.oku() for k in self.ivme]
            if None in v:
                return None
            return math.sqrt(sum(x * x for x in v)) / 9.80665
        if self.i2c_icm:
            d = self.i2c_icm.oku(0x2D, 6)  # ACCEL_XOUT_H..ZOUT_L, ±2 g varsayılan: 16384 LSB/g
            v = [int.from_bytes(d[i:i + 2], "big", signed=True) / 16384.0 for i in (0, 2, 4)]
            return math.sqrt(sum(x * x for x in v))
        return None

    def oku(self) -> dict:
        s = {}
        try:
            for anahtar, k in self.k.items():
                d = k.oku()
                if d is not None:
                    if anahtar in ("sicaklik_c", "nem_yuzde"):
                        d /= 1000.0  # IIO: milli °C, milli %
                    elif anahtar == "basinc_hpa":
                        d *= 10.0  # IIO: kPa
                    s[anahtar] = round(d, 2)
            if self.i2c_hdc:
                self.i2c_hdc.yaz(0x0F, 0x01)  # MEAS_CONF: tek ölçüm başlat
                time.sleep(0.002)
                d = self.i2c_hdc.oku(0x00, 4)
                s["sicaklik_c"] = round(int.from_bytes(d[0:2], "little") / 65536 * 165 - 40, 2)
                s["nem_yuzde"] = round(int.from_bytes(d[2:4], "little") / 65536 * 100, 2)
            if self.i2c_lps:
                d = self.i2c_lps.oku(0x28, 5)
                s["basinc_hpa"] = round(int.from_bytes(d[0:3], "little", signed=True) / 4096.0, 2)
                s.setdefault("sicaklik_c", round(int.from_bytes(d[3:5], "little", signed=True) / 100.0, 2))
            if self.ivme or self.i2c_icm:
                m = [x for x in (self._ivme_oku() for _ in range(self.ornek)) if x is not None]
                if m:
                    ort = sum(m) / len(m)
                    s["ivme_g"] = round(ort, 4)
                    s["titresim_g"] = round(math.sqrt(sum((x - ort) ** 2 for x in m) / len(m)), 5)
        except Exception:
            pass
        return s


if __name__ == "__main__":
    t = Sensorler()
    print("kaynaklar:", ", ".join(t.kaynaklar) or "yok")
    print(t.oku())
