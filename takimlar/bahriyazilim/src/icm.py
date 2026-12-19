"""Adapted from bahrirota ICM driver, MIT 2026. See docs/ICM-LICENSE.txt."""
import time,struct
from contextlib import contextmanager
class Icm20948:
    def __init__(self, spi):
        self.spi = spi

    def oku(self, adres, uzunluk=1):
        cevap = self.spi.transfer([adres | 0x80] + [0] * uzunluk)
        if len(cevap) != uzunluk + 1:
            raise IOError("SPI eksik yanıt verdi.")
        return bytes(cevap[1:])

    def yaz(self, adres, deger):
        self.spi.transfer([adres, deger])

    def kimlik_kontrol(self):
        kimlik = self.oku(0x00)[0]
        if kimlik != 0xEA:
            raise RuntimeError(f"ICM-20948 kimlik kontrolü başarısız (0x{kimlik:02X}).")

    @contextmanager
    def aktif(self):
        # DS-000189, banka 0 ve 2. Mevcut ölçüm aralıklarını kullan.
        banka = self.oku(0x7F)[0]
        if banka != 0:
            raise RuntimeError("IMU başlangıç bankası 0 değil. SPI bağlantısını ve diğer kullanıcıları kontrol edin.")
        self.kimlik_kontrol()
        guc = self.oku(0x06)[0]
        eksen = self.oku(0x07)[0]
        if eksen not in (0, 7) or guc & 0x20 or (guc & 7) == 7:
            raise RuntimeError("IMU eksenleri veya sürekli örnekleme etkin değil.")
        try:
            if guc & 0x40:
                self.yaz(0x06, guc & ~0x40)
                time.sleep(0.12)
            if self.oku(0x06)[0] & 0x40:
                raise RuntimeError("IMU uyku modundan çıkmadı.")
            # DS-000189 §8.5. Only handle all gyro axes off, accelerometer active.
            if eksen == 7:
                self.yaz(0x07, 0)
                time.sleep(0.12)
                if self.oku(0x07)[0] != 0:
                    raise RuntimeError("Jiroskop etkinleştirilemedi.")
            try:
                self.yaz(0x7F, 0x20)
                if self.oku(0x7F)[0] != 0x20:
                    raise RuntimeError("IMU ölçüm aralığı okunamıyor.")
                self.ivme = (16384, 8192, 4096, 2048)[(self.oku(0x14)[0] >> 1) & 3]
                self.donus = (131, 65.5, 32.8, 16.4)[(self.oku(0x01)[0] >> 1) & 3]
            finally:
                self.yaz(0x7F, 0)
            self.kimlik_kontrol()
            yield self
        finally:
            if eksen == 7 or guc & 0x40:
                if self.oku(0x7F)[0] != 0:
                    raise RuntimeError("Güç durumu geri yüklenemedi, banka değişti.")
                try:
                    if eksen == 7:
                        self.yaz(0x07, eksen)
                        if self.oku(0x07)[0] != eksen:
                            raise RuntimeError("Jiroskop güç durumu geri yüklenemedi.")
                finally:
                    if guc & 0x40:
                        self.yaz(0x06, guc)

    def olcum(self):
        self.kimlik_kontrol()
        veri = self.oku(0x2D, 12)
        if veri in (bytes(12), b"\xff" * 12):
            raise RuntimeError("IMU geçerli bir örnek döndürmedi.")
        ham = struct.unpack(">6h", veri)
        return tuple(v * 9.80665 / self.ivme for v in ham[:3]) + tuple(
            v / self.donus for v in ham[3:])


