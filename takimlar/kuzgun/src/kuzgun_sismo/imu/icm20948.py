"""ICM-20948 ivmeölçer sürücüsü (yalnızca ivme; jiroskop ve manyetometre kapalı).

Yapılandırma sırası T3'ün resmî C örneğini izler (github.com/t3gemstone/examples, imu/icm20948.c,
Apache-2.0): sıfırla -> uyandır -> SPI'ye sabitle (I2C_IF_DIS) -> WHO_AM_I -> DLPF -> ölçek -> ODR.
Bu dosya o kodun Python'a yeniden yazımıdır; FIFO kısmı TDK ICM-20948 veri sayfasının (DS-000189)
kayıt haritasına dayanır.

Örnekler FIFO'dan okunur: sensörün kendi saatiyle eşit aralıklı örnek verir, Python'un zamanlama
oynamasından etkilenmez.
"""

from __future__ import annotations

import time

import numpy as np

from .. import ayarlar
from .spi import SpiAygiti

# Banka 0
WHO_AM_I = 0x00
USER_CTRL = 0x03
PWR_MGMT_1 = 0x06
PWR_MGMT_2 = 0x07
ACCEL_XOUT_H = 0x2D
FIFO_EN_1 = 0x66
FIFO_EN_2 = 0x67
FIFO_RST = 0x68
FIFO_MODE = 0x69
FIFO_COUNTH = 0x70
FIFO_R_W = 0x72
REG_BANK_SEL = 0x7F
# Banka 2
ACCEL_SMPLRT_DIV_1 = 0x10
ACCEL_SMPLRT_DIV_2 = 0x11
ACCEL_CONFIG = 0x14
ODR_ALIGN_EN = 0x09

WHO_AM_I_DEGERI = 0xEA
# USER_CTRL bitleri
FIFO_EN_BIT = 0x40
I2C_IF_DIS = 0x10
# PWR_MGMT_1
RESET = 0x80
SLEEP = 0x40
CLKSEL_OTOMATIK = 0x01
# FIFO_EN_2
ACCEL_FIFO_EN = 0x10

OLCEK_LSB_G = {0: 16384.0, 1: 8192.0, 2: 4096.0, 3: 2048.0}   # ±2/4/8/16 g
FIFO_BOYUTU = 512        # bayt (veri sayfası §4.16)
ORNEK_BAYT = 6           # ax, ay, az; her biri big-endian int16
SPI_EN_FAZLA = 240       # tek SPI okumada en fazla bayt (40 örnek)

# Veri sayfası ACCEL_DLPFCFG 3 dB bant genişlikleri (Hz): 0:246, 1:246, 2:111.4, 3:50.4, 4:23.9, 5:11.5, 6:5.7
VARSAYILAN_DLPF = 4      # 23.9 Hz: deprem bandı (<20 Hz) korunur, 51 Hz Nyquist altında örtüşme bastırılır


class IMUHatasi(RuntimeError):
    pass


class ICM20948:
    def __init__(self, yol: str = ayarlar.IMU_SPI, smplrt_div: int = ayarlar.IMU_SMPLRT_DIV,
                 dlpf: int = VARSAYILAN_DLPF, olcek: int = 0):
        # Mode 3: T3'ün resmî örneğiyle aynı. 7 MHz: veri sayfasındaki en yüksek SPI saati (Tablo 8)
        self.spi = SpiAygiti(yol, mod=3, hiz_hz=7_000_000)
        self.smplrt_div = smplrt_div
        self.dlpf = dlpf
        self.olcek = olcek
        self.lsb_g = OLCEK_LSB_G[olcek]
        self.odr_hz = 1125.0 / (1 + smplrt_div)
        self._banka = -1
        self.tasma_sayisi = 0

    # ------------------------------------------------------------------ düşük seviye
    def _yaz(self, kayit: int, deger: int) -> None:
        self.spi.aktar(bytes([kayit & 0x7F, deger & 0xFF]))

    def _oku(self, kayit: int, n: int = 1) -> bytes:
        return self.spi.aktar(bytes([kayit | 0x80]) + bytes(n))[1:]

    def banka(self, no: int) -> None:
        if no != self._banka:
            self._yaz(REG_BANK_SEL, (no << 4) & 0x30)
            self._banka = no

    def kimlik(self) -> int:
        self.banka(0)
        return self._oku(WHO_AM_I)[0]

    # ------------------------------------------------------------------ yapılandırma
    def yapilandir(self, fifo: bool = True) -> None:
        self.banka(0)
        self._yaz(PWR_MGMT_1, self._oku(PWR_MGMT_1)[0] | RESET)
        self._banka = -1
        time.sleep(0.1)
        self.banka(0)
        self._yaz(PWR_MGMT_1, CLKSEL_OTOMATIK)            # uyku kapalı, en iyi saat
        time.sleep(0.02)
        self._yaz(USER_CTRL, self._oku(USER_CTRL)[0] | I2C_IF_DIS)
        kimlik = self.kimlik()
        if kimlik != WHO_AM_I_DEGERI:
            raise IMUHatasi(f"WHO_AM_I 0x{kimlik:02X}, beklenen 0x{WHO_AM_I_DEGERI:02X} ({self.spi.yol})")
        self._yaz(PWR_MGMT_2, 0x07)                       # ivme açık, jiroskop kapalı

        self.banka(2)
        self._yaz(ACCEL_CONFIG, ((self.dlpf & 0x07) << 3) | ((self.olcek & 0x03) << 1) | 0x01)
        self._yaz(ACCEL_SMPLRT_DIV_1, (self.smplrt_div >> 8) & 0x0F)
        self._yaz(ACCEL_SMPLRT_DIV_2, self.smplrt_div & 0xFF)
        self._yaz(ODR_ALIGN_EN, 0x01)
        self.banka(0)
        time.sleep(0.05)
        if fifo:
            self.fifo_baslat()

    def fifo_baslat(self) -> None:
        self.banka(0)
        self._yaz(FIFO_EN_1, 0x00)
        self._yaz(FIFO_EN_2, 0x00)
        self._yaz(USER_CTRL, (self._oku(USER_CTRL)[0] | I2C_IF_DIS) & ~FIFO_EN_BIT & 0xFF)
        # Veri sayfası §8.59: 0 = stream, 1 = snapshot. Snapshot dolunca yazmayı durdurur; eski örneklerin
        # üzerine yazılmadığı için 6 baytlık hizalama bozulmaz. Taşma fifo_oku() içinde yakalanır.
        self._yaz(FIFO_MODE, 0x01)
        self.fifo_sifirla()
        self._yaz(USER_CTRL, self._oku(USER_CTRL)[0] | FIFO_EN_BIT | I2C_IF_DIS)
        self._yaz(FIFO_EN_2, ACCEL_FIFO_EN)

    def fifo_sifirla(self) -> None:
        self.banka(0)
        self._yaz(FIFO_RST, 0x1F)
        self._yaz(FIFO_RST, 0x00)

    # ------------------------------------------------------------------ okuma
    def _mg(self, ham: bytes) -> np.ndarray:
        sayilar = np.frombuffer(ham, dtype=">i2").astype(np.float64).reshape(-1, 3)
        return sayilar * (1000.0 / self.lsb_g)

    def anlik_oku(self) -> np.ndarray:
        """Veri kayıtlarından tek örnek (mg). FIFO çalışmazsa yoklama yedeği."""
        self.banka(0)
        return self._mg(self._oku(ACCEL_XOUT_H, 6))[0]

    def fifo_sayisi(self) -> int:
        self.banka(0)
        h, l = self._oku(FIFO_COUNTH, 2)
        return ((h & 0x1F) << 8) | l

    def fifo_oku(self) -> np.ndarray:
        """FIFO'daki tüm tam örnekleri (k, 3) mg olarak döndürür. Taşma olursa FIFO sıfırlanır."""
        sayi = self.fifo_sayisi()
        if sayi >= FIFO_BOYUTU - ORNEK_BAYT:
            self.tasma_sayisi += 1
            self.fifo_sifirla()
            return np.empty((0, 3))
        istenen = (sayi // ORNEK_BAYT) * ORNEK_BAYT
        parcalar = []
        while istenen > 0:
            n = min(istenen, SPI_EN_FAZLA)
            parcalar.append(self._oku(FIFO_R_W, n))
            istenen -= n
        return self._mg(b"".join(parcalar)) if parcalar else np.empty((0, 3))

    def kapat(self) -> None:
        try:
            self.banka(0)
            self._yaz(FIFO_EN_2, 0x00)
        except OSError:
            pass
        self.spi.kapat()


class AkisOkuyucu:
    """FIFO'dan sürekli örnek akışı; her örneğe sensör saatine göre zaman damgası verir.

    Zaman = başlangıç + örnek_no / ölçülen_ODR. Ölçülen ODR, alınan örnek sayısının sistem saatine
    oranıyla sürekli güncellenir (sensörün iç osilatörü nominal 102.27 Hz'den biraz sapabilir).
    """

    def __init__(self, imu: ICM20948, okuma_araligi_sn: float = 0.05):
        self.imu = imu
        self.aralik = okuma_araligi_sn
        self.baslangic: float | None = None
        self.ornek_no = 0

    def __iter__(self):
        self.imu.fifo_sifirla()
        self.baslangic = time.monotonic()
        self.ornek_no = 0
        while True:
            time.sleep(self.aralik)
            blok = self.imu.fifo_oku()
            if len(blok) == 0:
                continue
            simdi = time.monotonic()
            gecen = simdi - self.baslangic
            odr = (self.ornek_no + len(blok)) / gecen if gecen > 5.0 else self.imu.odr_hz
            zaman = self.baslangic + (self.ornek_no + np.arange(len(blok))) / odr
            self.ornek_no += len(blok)
            yield zaman, blok, odr
