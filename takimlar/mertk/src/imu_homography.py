#!/usr/bin/env python3
"""
SigmaFOD-TileNPU — T3 Gemstone O1 Yerlesik ICM-20948 9-Eksen SPI IMU (/dev/spidev0.3),
Egilim-Kompanzasyonlu Yer Homografisi (X_cm, Y_cm) ve Kart Ustu GREEN/RED LED Kontrolu.
"""

from __future__ import annotations

import array
import ctypes
import math
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple


class _LinuxSpiDev:
    """Harici spidev pip paketi gerektirmeyen saf Python Linux /dev/spidev ioctl surucusu."""

    SPI_IOC_WR_MODE = 0x40016B01
    SPI_IOC_WR_BITS_PER_WORD = 0x40016B03
    SPI_IOC_WR_MAX_SPEED_HZ = 0x40046B04
    SPI_IOC_MESSAGE_1 = 0x40206B00  # sizeof(spi_ioc_transfer) == 32 on 64-bit Linux

    def __init__(self, dev_path: str, speed_hz: int = 1_000_000, mode: int = 0) -> None:
        import fcntl

        self._fcntl = fcntl
        self._fd = os.open(dev_path, os.O_RDWR)
        self._speed_hz = speed_hz
        fcntl.ioctl(self._fd, self.SPI_IOC_WR_MODE, struct.pack("B", mode))
        fcntl.ioctl(self._fd, self.SPI_IOC_WR_BITS_PER_WORD, struct.pack("B", 8))
        fcntl.ioctl(self._fd, self.SPI_IOC_WR_MAX_SPEED_HZ, struct.pack("I", speed_hz))

    def xfer2(self, tx_bytes: List[int]) -> List[int]:
        tx_buf = array.array("B", tx_bytes)
        rx_buf = array.array("B", [0] * len(tx_bytes))
        tx_ptr, _ = tx_buf.buffer_info()
        rx_ptr, _ = rx_buf.buffer_info()
        # struct spi_ioc_transfer (32 bytes): tx_buf(Q), rx_buf(Q), len(I), speed_hz(I),
        # delay_usecs(H), bits_per_word(B), cs_change(B), tx_nbits(B), rx_nbits(B), word_delay(B), pad(B)
        tr = struct.pack(
            "QQIIHBBBBBB",
            tx_ptr, rx_ptr, len(tx_bytes), self._speed_hz, 0, 8, 0, 0, 0, 0, 0
        )
        self._fcntl.ioctl(self._fd, self.SPI_IOC_MESSAGE_1, tr)
        return list(rx_buf)

    def close(self) -> None:
        try:
            os.close(self._fd)
        except OSError:
            pass


@dataclass
class ImuState:
    pitch_deg: float = 45.0   # Kameranin asagi egim acisi (derece)
    roll_deg: float = 0.0
    gyro_norm_dps: float = 0.0
    motion_blur_risk: bool = False
    hardware_active: bool = False


class BoardLedController:
    """T3 Gemstone O1 uzerindeki /sys/class/leds/{GREEN,RED} durum LED'leri."""

    def __init__(self) -> None:
        self.green_path = self._find_led("GREEN")
        self.red_path = self._find_led("RED")

    @staticmethod
    def _find_led(keyword: str) -> Optional[Path]:
        base = Path("/sys/class/leds")
        if not base.exists():
            return None
        for entry in base.iterdir():
            if keyword.lower() in entry.name.lower():
                bright = entry / "brightness"
                if bright.exists():
                    return bright
        return None

    def set_fod_alarm(self, fod_detected: bool) -> None:
        try:
            if self.red_path:
                self.red_path.write_text("1" if fod_detected else "0")
            if self.green_path:
                self.green_path.write_text("0" if fod_detected else "1")
        except OSError:
            pass


class ICM20948Reader:
    """
    T3 Gemstone O1 yerlesik ICM-20948 SPI IMU okuyucu (/dev/spidev0.3).
    spidev paketi veya cihaz yoksa masaustu testleri icin guvenli yedek (mock) moda gecer.
    """

    REG_BANK_SEL = 0x7F
    REG_PWR_MGMT_1 = 0x06
    REG_ACCEL_XOUT_H = 0x2D

    def __init__(
        self,
        bus: int = 0,
        device: int = 3,
        mount_pitch_offset_deg: float = 45.0,
        gyro_blur_thresh_dps: float = 45.0,
    ) -> None:
        self.mount_pitch_offset_deg = float(mount_pitch_offset_deg)
        self.gyro_blur_thresh_dps = float(gyro_blur_thresh_dps)
        self._spi = None
        self._pitch = mount_pitch_offset_deg
        self._roll = 0.0
        self._last_t = time.monotonic()

        dev_path = f"/dev/spidev{bus}.{device}"
        if os.path.exists(dev_path):
            try:
                try:
                    import spidev  # type: ignore

                    spi = spidev.SpiDev()
                    spi.open(bus, device)
                    spi.max_speed_hz = 1_000_000
                    spi.mode = 0
                except ImportError:
                    spi = _LinuxSpiDev(dev_path, speed_hz=1_000_000, mode=0)

                # Bank 0 sec ve uyku modundan cikar (PWR_MGMT_1 = 0x01)
                spi.xfer2([self.REG_BANK_SEL & 0x7F, 0x00])
                spi.xfer2([self.REG_PWR_MGMT_1 & 0x7F, 0x01])
                time.sleep(0.02)
                self._spi = spi
            except Exception:
                self._spi = None

    def read(self) -> ImuState:
        now = time.monotonic()
        dt = max(1e-3, min(0.2, now - self._last_t))
        self._last_t = now

        if self._spi is None:
            return ImuState(
                pitch_deg=self.mount_pitch_offset_deg,
                roll_deg=0.0,
                gyro_norm_dps=0.0,
                motion_blur_risk=False,
                hardware_active=False,
            )

        try:
            # 12 byte burst read: Accel XYZ (6B) + Gyro XYZ (6B)
            tx = [self.REG_ACCEL_XOUT_H | 0x80] + [0x00] * 12
            rx = self._spi.xfer2(tx)[1:]
            ax_raw, ay_raw, az_raw, gx_raw, gy_raw, gz_raw = struct.unpack(">hhhhhh", bytes(rx))

            # +-2g (16384 LSB/g) ve +-250 dps (131 LSB/dps)
            ax, ay, az = ax_raw / 16384.0, ay_raw / 16384.0, az_raw / 16384.0
            gx, gy, gz = gx_raw / 131.0, gy_raw / 131.0, gz_raw / 131.0

            acc_pitch = math.degrees(math.atan2(-ax, math.sqrt(ay * ay + az * az) + 1e-6))
            # Kart duz/ters durusunda ±180 sarilmasini onlemek icin |az| kullan
            acc_roll = math.degrees(math.atan2(ay, abs(az) + 1e-6))

            # Tamamlayici filtre (Complementary Filter)
            alpha = 0.92
            self._pitch = alpha * (self._pitch + gy * dt) + (1.0 - alpha) * acc_pitch
            self._roll = alpha * (self._roll + gx * dt) + (1.0 - alpha) * acc_roll
            gyro_norm = math.sqrt(gx * gx + gy * gy + gz * gz)

            return ImuState(
                pitch_deg=self._pitch + self.mount_pitch_offset_deg,
                roll_deg=self._roll,
                gyro_norm_dps=gyro_norm,
                motion_blur_risk=gyro_norm > self.gyro_blur_thresh_dps,
                hardware_active=True,
            )
        except Exception:
            return ImuState(pitch_deg=self.mount_pitch_offset_deg, hardware_active=False)

    def close(self) -> None:
        if self._spi is not None:
            try:
                self._spi.close()
            except Exception:
                pass


def project_pixel_to_ground_cm(
    u: float,
    v: float,
    img_w: int,
    img_h: int,
    cam_height_cm: float,
    pitch_deg: float,
    roll_deg: float,
    hfov_deg: float = 68.0,
) -> Optional[Tuple[float, float]]:
    """
    Igneli kamera modeli + IMU pitch/roll egim kompanzasyonu ile pikselin (u, v)
    pist duzlemindeki (X_yanal_cm, Y_ileri_cm) koordinatini hesaplar.
    """
    fx = (img_w * 0.5) / math.tan(math.radians(hfov_deg * 0.5))
    fy = fx
    cx = img_w * 0.5
    cy = img_h * 0.5

    # Kamera cercevesinde birim isin (x: sag, y: asagi, z: ileri)
    xc = (u - cx) / fx
    yc = (v - cy) / fy
    zc = 1.0

    # Roll duzeltmesi (z ekseni etrafinda)
    cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    xr = cr * xc - sr * yc
    yr = sr * xc + cr * yc
    zr = zc

    # Pitch donusumu (kamera asagi pitch_deg kadar egik -> zemin y_world = cam_height_cm)
    cp, sp = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    y_down = cp * yr + sp * zr
    z_fwd = -sp * yr + cp * zr

    if y_down <= 0.05:
        return None  # Ufuk cizgisinin ustunde

    scale = cam_height_cm / y_down
    x_cm = xr * scale
    y_cm = z_fwd * scale
    return round(x_cm, 1), round(y_cm, 1)
