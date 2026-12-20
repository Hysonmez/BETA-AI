"""Linux spidev için ioctl tabanlı, ek paket gerektirmeyen SPI erişimi.

Kart imajına paket kurmak yasak olduğundan `spidev` Python paketi yerine çekirdeğin spidev arayüzü
(linux/spi/spidev.h) doğrudan ioctl ile kullanılır. SPI mode 3 ve 8 bit, T3'ün resmî ICM-20948 örneğiyle aynı
(github.com/t3gemstone/examples, imu/icm20948.c, Apache-2.0). Saat: o örnek 10 MHz kullanır; bu sürücü
veri sayfasındaki üst sınır olan 7 MHz'i kullanır (icm20948.py).
"""

from __future__ import annotations

import ctypes
import fcntl
import os
import struct

_SPI_IOC_MAGIC = ord("k")
_IOC_WRITE = 1


def _iow(nr: int, boyut: int) -> int:
    # asm-generic/ioctl.h: dir(2 bit) << 30 | size(14 bit) << 16 | type << 8 | nr  (arm64 bu düzeni kullanır)
    return (_IOC_WRITE << 30) | (boyut << 16) | (_SPI_IOC_MAGIC << 8) | nr


SPI_IOC_WR_MODE = _iow(1, 1)
SPI_IOC_WR_BITS_PER_WORD = _iow(3, 1)
SPI_IOC_WR_MAX_SPEED_HZ = _iow(4, 4)
# struct spi_ioc_transfer: tx_buf u64, rx_buf u64, len u32, speed_hz u32, delay_usecs u16,
# bits_per_word u8, cs_change u8, tx_nbits u8, rx_nbits u8, word_delay_usecs u8, pad u8 -> 32 bayt
_AKTARIM = struct.Struct("=QQIIHBBBBBB")
assert _AKTARIM.size == 32
SPI_IOC_MESSAGE_1 = _iow(0, _AKTARIM.size)


class SpiAygiti:
    def __init__(self, yol: str, mod: int = 3, hiz_hz: int = 10_000_000, bit: int = 8):
        self.yol = yol
        self.hiz_hz = hiz_hz
        self.bit = bit
        self.fd = os.open(yol, os.O_RDWR)
        try:
            fcntl.ioctl(self.fd, SPI_IOC_WR_MODE, struct.pack("=B", mod))
            fcntl.ioctl(self.fd, SPI_IOC_WR_BITS_PER_WORD, struct.pack("=B", bit))
            fcntl.ioctl(self.fd, SPI_IOC_WR_MAX_SPEED_HZ, struct.pack("=I", hiz_hz))
        except OSError:
            os.close(self.fd)
            raise

    def aktar(self, gonderilen: bytes) -> bytes:
        """Tam çift yönlü tek aktarım; gönderilen kadar bayt okunur."""
        n = len(gonderilen)
        tx = ctypes.create_string_buffer(bytes(gonderilen), n)
        rx = ctypes.create_string_buffer(n)
        paket = _AKTARIM.pack(ctypes.addressof(tx), ctypes.addressof(rx), n, self.hiz_hz, 0, self.bit,
                              0, 0, 0, 0, 0)
        tampon = bytearray(paket)
        fcntl.ioctl(self.fd, SPI_IOC_MESSAGE_1, tampon)
        return rx.raw[:n]

    def kapat(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.kapat()
