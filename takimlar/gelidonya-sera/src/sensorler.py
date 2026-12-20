"""Deneyap I2C modüllerinin Linux (smbus2) sürücüleri ve simülasyon.

Protokoller Deneyap'ın kendi Arduino kütüphanelerinden alındı:
- Sıcaklık-nem (SHT4x): 0xFD komutu, 10 ms bekle, 6 bayt oku
- Toprak nemi: 0x00 komutunu yaz, 2 bayt (küçük uçlu) ham değer oku
- Röle: [komut=0x00, veri_boyu=0x01, deger] yaz (1 = açık, 0 = kapalı)
"""
from __future__ import annotations

import math
import random
import subprocess
import time
from dataclasses import dataclass


@dataclass
class Olcum:
    sicaklik_c: float | None
    nem_yuzde: float | None
    toprak_yuzde: float | None
    toprak_ham: int | None


def _crc8(veri: bytes) -> int:
    crc = 0xFF
    for b in veri:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ 0x31) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


class Donanim:
    """Gerçek kart: /dev/i2c-N üzerinden Deneyap modülleri."""

    def __init__(self, ayar: dict):
        from smbus2 import SMBus, i2c_msg  # yalnızca kartta gerekir
        self._msg = i2c_msg
        self.a = ayar["i2c"]
        self.kal = ayar["toprak_kalibrasyon"]
        self.bus = SMBus(int(self.a["bus"]))
        self.role_var = self._var(self.a["role"])

    def _var(self, adres: int) -> bool:
        # Deneyap modülleri (içinde mikrodenetleyici var) çıplak okumada hattı kilitleyebilir;
        # bu yüzden yalnızca komut baytı yazarak yokla.
        try:
            self._yaz(adres, [0x00])
            return True
        except OSError:
            return False

    def _yaz(self, adres: int, baytlar: list[int]):
        self.bus.i2c_rdwr(self._msg.write(adres, baytlar))

    def _oku(self, adres: int, n: int) -> bytes:
        m = self._msg.read(adres, n)
        self.bus.i2c_rdwr(m)
        return bytes(list(m))

    def sicaklik_nem(self) -> tuple[float | None, float | None]:
        try:
            self._yaz(self.a["sicaklik_nem"], [0xFD])
            time.sleep(0.012)
            v = self._oku(self.a["sicaklik_nem"], 6)
            if _crc8(v[0:2]) != v[2] or _crc8(v[3:5]) != v[5]:
                return None, None
            t = -45 + 175 * ((v[0] << 8) | v[1]) / 65535
            h = -6 + 125 * ((v[3] << 8) | v[4]) / 65535
            return round(t, 2), round(min(100.0, max(0.0, h)), 1)
        except OSError:
            return None, None

    def toprak(self) -> tuple[float | None, int | None]:
        try:
            self._yaz(self.a["toprak"], [0x00])
            v = self._oku(self.a["toprak"], 2)
            ham = v[0] | (v[1] << 8)
        except OSError:
            return None, None
        kuru, islak = self.kal["kuru_ham"], self.kal["islak_ham"]
        yuzde = 100 * (kuru - ham) / (kuru - islak)
        return round(min(100.0, max(0.0, yuzde)), 1), ham

    def olc(self) -> Olcum:
        t, h = self.sicaklik_nem()
        ty, ham = self.toprak()
        return Olcum(t, h, ty, ham)

    def role(self, acik: bool) -> bool:
        try:
            self._yaz(self.a["role"], [0x00, 0x01, 1 if acik else 0])
            return True
        except OSError:
            return False

    def i2c_bus(self):
        return self.bus


class Simulasyon:
    """Sensör yokken deneme: gece soğuyan, ısıtıcı açılınca ısınan bir sera."""

    def __init__(self, ayar: dict, baslangic_c: float = 6.0):
        self.t = baslangic_c
        self.isitici = False
        self.toprak_y = 45.0
        self.role_var = True
        self._son = time.time()

    def olc(self) -> Olcum:
        simdi = time.time()
        dt = max(1.0, simdi - self._son) / 60.0   # dakika
        self._son = simdi
        saat = time.localtime().tm_hour + time.localtime().tm_min / 60
        hedef = 8 + 7 * math.cos(2 * math.pi * (saat - 14) / 24)   # 14:00 sıcak, 02:00 soğuk
        self.t += (hedef - self.t) * 0.02 * dt + (0.6 * dt if self.isitici else 0.0) + random.uniform(-0.05, 0.05)
        self.toprak_y = max(5.0, self.toprak_y - 0.01 * dt)
        return Olcum(round(self.t, 2), round(70 + random.uniform(-3, 3), 1), round(self.toprak_y, 1), None)

    def role(self, acik: bool) -> bool:
        self.isitici = acik
        return True

    def i2c_bus(self):
        return None


def acil_dugme_basili(hat: str | None) -> bool:
    """Acil durdurma düğmesi (pull-up, basılıyken 0). Tanımlı değilse ya da okunamazsa False."""
    if not hat:
        return False
    try:
        bul = subprocess.run(["gpiofind", hat], capture_output=True, text=True, timeout=2).stdout.split()
        deger = subprocess.run(["gpioget", "--bias=pull-up", *bul], capture_output=True, text=True, timeout=2).stdout.strip()
        return deger == "0"
    except (OSError, subprocess.SubprocessError):
        return False


def olustur(ayar: dict):
    return Simulasyon(ayar) if ayar.get("simulasyon") else Donanim(ayar)
