#!/usr/bin/env python3
"""ICM-20948 sensöründen zaman damgalı altı eksen kaydı."""

import argparse
import csv
import ctypes
import math
import signal
import struct
import sys
import time
from pathlib import Path

from imu_kalibrasyon import corrected, load_calibration

BANK_SELECT = 0x7F
WHO_AM_I = 0x00
PWR_MGMT_1 = 0x06
PWR_MGMT_2 = 0x07
INT_STATUS_1 = 0x1A
ACCEL_XOUT_H = 0x2D
SPI_MESSAGE = 0x40206B00  # Linux AArch64 SPI_IOC_MESSAGE(1)
SPI_SPEED_HZ = 1_000_000
GRAVITY = 9.80665


class ICM20948:
    def __init__(self, fd, ioctl):
        self.fd = fd
        self.ioctl = ioctl

    def transfer(self, payload):
        tx = ctypes.create_string_buffer(payload, len(payload))
        rx = ctypes.create_string_buffer(len(payload))
        request = struct.pack(
            "=QQIIHBBBBBB", ctypes.addressof(tx), ctypes.addressof(rx),
            len(payload), SPI_SPEED_HZ, 0, 8, 0, 0, 0, 0, 0,
        )
        self.ioctl(self.fd, SPI_MESSAGE, request)
        return rx.raw[1:]

    def read(self, register, length=1):
        return self.transfer(bytes([register | 0x80]) + bytes(length))

    def write(self, register, value):
        self.transfer(bytes([register, value]))

    def setup(self):
        self.write(BANK_SELECT, 0)
        chip_id = self.read(WHO_AM_I)[0]
        if chip_id != 0xEA:
            raise OSError(f"WHO_AM_I=0x{chip_id:02X}, beklenen 0xEA")
        self.write(PWR_MGMT_1, 0x01)
        self.write(PWR_MGMT_2, 0x00)
        time.sleep(0.05)
        self.write(BANK_SELECT, 0x20)
        try:
            # Her iki eksen grubu için 1125 / (1 + 10) ≈ 102,27 Hz.
            for register, value in (
                (0x00, 10), (0x01, 0x1B),  # ±500 °/s, DLPF 3
                (0x10, 0), (0x11, 10), (0x14, 0x1B),  # ±4 g, DLPF 3
            ):
                self.write(register, value)
                if self.read(register)[0] != value:
                    raise OSError(f"Yazma doğrulanamadı, bank 2 kayıt 0x{register:02X}")
        finally:
            self.write(BANK_SELECT, 0)
        time.sleep(0.05)

    def sample(self, deadline_ns):
        while time.monotonic_ns() < deadline_ns:
            if self.read(INT_STATUS_1)[0] & 1:
                values = struct.unpack(">6h", self.read(ACCEL_XOUT_H, 12))
                return time.monotonic_ns(), values
            time.sleep(0.001)
        return None


def convert(raw):
    return (
        *(value * GRAVITY / 8192 for value in raw[:3]),
        *(value / 65.5 for value in raw[3:]),
    )


def record(sensor, output, seconds, live, calibration=None):
    writer = csv.writer(output)
    writer.writerow((
        "t_ns", "ax_m_s2", "ay_m_s2", "az_m_s2", "gx_deg_s", "gy_deg_s",
        "gz_deg_s", "ax_raw", "ay_raw", "az_raw", "gx_raw", "gy_raw", "gz_raw",
    ))
    start = time.monotonic_ns()
    deadline = start + round(seconds * 1e9)
    first = last = largest_gap = count = 0
    clipped = 0
    norm_sum = gyro_norm_sum = 0.0
    next_live = start
    try:
        while time.monotonic_ns() < deadline:
            sample = sensor.sample(min(deadline, time.monotonic_ns() + 500_000_000))
            if sample is None:
                if time.monotonic_ns() >= deadline:
                    break
                raise OSError("500 ms boyunca veri hazır biti görülmedi.")
            stamp, raw = sample
            values = convert(raw)
            if calibration is not None:
                values = corrected(values, calibration)
            writer.writerow((stamp - start, *(f"{value:.6f}" for value in values), *raw))
            if count == 0:
                first = stamp
            else:
                largest_gap = max(largest_gap, stamp - last)
            last = stamp
            count += 1
            clipped += any(value in (-32768, 32767) for value in raw)
            norm_sum += math.hypot(*values[:3])
            gyro_norm_sum += math.hypot(*values[3:])
            if stamp >= next_live:
                output.flush()
                if live:
                    formatted = " ".join(f"{value:+.3f}" for value in values)
                    print(f"[{(stamp-start)/1e9:.1f} s] {formatted}", file=sys.stderr)
                next_live = stamp + 1_000_000_000
    except KeyboardInterrupt:
        pass
    if count < 2:
        raise OSError("Örnekleme hızını hesaplamak için yeterli veri yok.")
    print(
        f"{count} örnek, {(count - 1) * 1e9 / (last - first):.2f} Hz, "
        f"en uzun aralık {largest_gap / 1e6:.2f} ms, "
        f"ortalama |a| {norm_sum / count:.3f} m/s², "
        f"ortalama |g| {gyro_norm_sum / count:.3f} °/s, "
        f"doyum sınırına ulaşan satır {clipped}",
        file=sys.stderr,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Yeni CSV dosyası")
    parser.add_argument("--device", default="/dev/spidev0.3")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--live", action="store_true", help="Altı ekseni saniyede bir göster")
    parser.add_argument("--calibration", type=Path, help="Bu karta ait kalibrasyon JSON dosyası")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds sonlu ve pozitif olmalı")
    import fcntl

    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        calibration = load_calibration(args.calibration) if args.calibration else None
        with open(args.device, "r+b", buffering=0) as device:
            fcntl.flock(device, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with args.output.open("x", encoding="utf-8", newline="") as output:
                sensor = ICM20948(device.fileno(), fcntl.ioctl)
                sensor.setup()
                record(sensor, output, args.seconds, args.live, calibration)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"IMU kayıt hatası: {error}\n")


if __name__ == "__main__":
    main()
