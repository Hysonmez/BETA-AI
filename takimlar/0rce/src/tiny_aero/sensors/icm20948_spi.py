"""ICM-20948 6-axis provider over Linux userspace spidev, in pure Python.

STATUS: the polled read mode (``read_mode="poll"``, still this class's default) has been run on a real O1 board
(benchmarks/o1_2026-12-11/README.md): 375 Hz in short runs, but over long rest runs the timer-driven polling missed
samples (2026-12-11 15 min: 2.4 % of windows flagged ``timestamp_gap``; 2026-12-17 45.9 min: 4.0 %,
benchmarks/o1_2026-12-17/). The hardware FIFO read mode (``read_mode="fifo"``) addresses that: O1 rest runs
2026-12-14..17 had 0 invalid windows (benchmarks/o1_2026-12-14/dayaniklilik_fifo/, o1_2026-12-17/rt_yuk/), with
occasional mid-run FIFO resets (docs/LIMITATIONS.md); the 2026-12-18 30 min rest run had 0 invalid windows in
21,093. ADR-0034 made "fifo" the CLI / service default on 2026-12-18, but its board acceptance protocol gave KALDI
the same day (one FIFO buffer reset in the ADR-0029 K3 "after" phase), so the default (``tiny_aero.cli.imu_read_mode``)
is "poll" again and "fifo" is opt-in. The ``selftest`` subcommand keeps this class's default (polled) configuration.

Self-test stimulus (ADR-0013) in FIFO mode: the self-test bits are written between FIFO drains (never inside one) and
every frame is labelled with the self-test state in force at its own timestamp (see ``_fifo_stimulus_step``). Run on
the O1 once (2026-12-14 demo take, 0/609 invalid windows).

Hardware context: on the T3 Gemstone O1 (TI AM67A / J722S) the ICM-20948 is exposed to
userspace as ``/dev/spidev0.3`` (compatible "invensense,icm20948-spidev" in the base
device tree, ``spi-max-frequency = 7000000``). There is no IIO driver, so the chip is
driven directly with ``SPI_IOC_MESSAGE`` ioctls. Only the accelerometer, gyroscope and
die temperature are used; the AK09916 magnetometer (behind the auxiliary I2C master) is
not touched.

The register init sequence follows the IMU example of the t3gemstone/examples repository
(Apache-2.0). The code below is an independent re-implementation, not a copy.

Dependencies: Python standard library only (``os``, ``fcntl``, ``ctypes``, ``struct``).
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import struct
import sys
import time
from dataclasses import dataclass
from collections import deque
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

from ..contracts import DEG2RAD, G0, VALID_ACCEL, VALID_ALL, VALID_GYRO, SensorSample
from .base import Clock, SensorError, SensorProvider, Sleeper

# --------------------------------------------------------------------------- spidev ioctl
# Linux asm-generic ioctl encoding: dir(2) | size(14) | type(8) | nr(8)
_IOC_NRBITS = 8
_IOC_TYPEBITS = 8
_IOC_SIZEBITS = 14
_IOC_NRSHIFT = 0
_IOC_TYPESHIFT = _IOC_NRSHIFT + _IOC_NRBITS
_IOC_SIZESHIFT = _IOC_TYPESHIFT + _IOC_TYPEBITS
_IOC_DIRSHIFT = _IOC_SIZESHIFT + _IOC_SIZEBITS
_IOC_WRITE = 1
_IOC_READ = 2

SPI_IOC_MAGIC = ord("k")  # 0x6B


def _IOC(direction: int, type_: int, nr: int, size: int) -> int:
    return (direction << _IOC_DIRSHIFT) | (size << _IOC_SIZESHIFT) | (type_ << _IOC_TYPESHIFT) | (nr << _IOC_NRSHIFT)


def _IOW(type_: int, nr: int, size: int) -> int:
    return _IOC(_IOC_WRITE, type_, nr, size)


def _IOR(type_: int, nr: int, size: int) -> int:
    return _IOC(_IOC_READ, type_, nr, size)


class SpiIocTransfer(ctypes.Structure):
    """``struct spi_ioc_transfer`` from <linux/spi/spidev.h> (32 bytes)."""

    _fields_ = [
        ("tx_buf", ctypes.c_uint64),
        ("rx_buf", ctypes.c_uint64),
        ("len", ctypes.c_uint32),
        ("speed_hz", ctypes.c_uint32),
        ("delay_usecs", ctypes.c_uint16),
        ("bits_per_word", ctypes.c_uint8),
        ("cs_change", ctypes.c_uint8),
        ("tx_nbits", ctypes.c_uint8),
        ("rx_nbits", ctypes.c_uint8),
        ("word_delay_usecs", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
    ]


SPI_IOC_TRANSFER_SIZE = ctypes.sizeof(SpiIocTransfer)


def SPI_IOC_MESSAGE(n: int) -> int:
    """ioctl request for ``n`` chained transfers."""
    size = n * SPI_IOC_TRANSFER_SIZE
    if n < 1 or size >= (1 << _IOC_SIZEBITS):
        raise ValueError("invalid number of SPI transfers")
    return _IOW(SPI_IOC_MAGIC, 0, size)


SPI_IOC_WR_MODE = _IOW(SPI_IOC_MAGIC, 1, 1)
SPI_IOC_RD_MODE = _IOR(SPI_IOC_MAGIC, 1, 1)
SPI_IOC_WR_BITS_PER_WORD = _IOW(SPI_IOC_MAGIC, 3, 1)
SPI_IOC_RD_BITS_PER_WORD = _IOR(SPI_IOC_MAGIC, 3, 1)
SPI_IOC_WR_MAX_SPEED_HZ = _IOW(SPI_IOC_MAGIC, 4, 4)
SPI_IOC_RD_MAX_SPEED_HZ = _IOR(SPI_IOC_MAGIC, 4, 4)

SPI_MODE_3 = 0x03  # CPOL=1, CPHA=1
SPI_MAX_SPEED_HZ = 7_000_000  # device-tree spi-max-frequency and chip limit
DEFAULT_SPI_DEVICE = "/dev/spidev0.3"


class SpiTransport:
    """Minimal full-duplex SPI transport: one chip-select assertion per ``xfer`` call."""

    def xfer(self, tx: bytes) -> bytes:
        """Clock out ``tx`` and return the same number of bytes clocked in."""
        raise NotImplementedError

    def xfer_multi(self, txs: Sequence[bytes]) -> List[bytes]:
        """Several transfers, each with its own chip-select assertion, in ONE kernel call where the transport
        supports it (spidev: ``SPI_IOC_MESSAGE(n)``). Default: one :meth:`xfer` per transfer (simulators)."""
        return [self.xfer(tx) for tx in txs]

    def close(self) -> None:
        """Release the bus. Must be idempotent."""


class SpidevTransport(SpiTransport):
    """Real transport on a Linux ``/dev/spidevB.C`` character device."""

    _mcache: Optional[tuple] = None  # xfer_multi buffers (capacity, tx, rx, tx address, rx address, arrays by n)

    def __init__(
        self,
        device: str = DEFAULT_SPI_DEVICE,
        speed_hz: int = 1_000_000,
        mode: int = SPI_MODE_3,
        bits_per_word: int = 8,
    ) -> None:
        if not 0 < speed_hz <= SPI_MAX_SPEED_HZ:
            raise ValueError(f"speed_hz must be in (0, {SPI_MAX_SPEED_HZ}]")
        if bits_per_word != 8:
            raise ValueError("only 8 bits per word is supported")
        import fcntl  # Linux/Unix only; imported lazily so the module imports anywhere

        self._ioctl = fcntl.ioctl
        self.device = device
        self.speed_hz = int(speed_hz)
        self.bits_per_word = bits_per_word
        self._fd: Optional[int] = os.open(device, os.O_RDWR)
        try:
            self._ioctl(self._fd, SPI_IOC_WR_MODE, struct.pack("=B", mode))
            self._ioctl(self._fd, SPI_IOC_WR_BITS_PER_WORD, struct.pack("=B", bits_per_word))
            self._ioctl(self._fd, SPI_IOC_WR_MAX_SPEED_HZ, struct.pack("=I", self.speed_hz))
        except Exception:
            self.close()
            raise

    def xfer(self, tx: bytes) -> bytes:
        if self._fd is None:
            raise OSError("SPI transport is closed")
        n = len(tx)
        if n == 0:
            return b""
        tx_buf = ctypes.create_string_buffer(bytes(tx), n)
        rx_buf = ctypes.create_string_buffer(n)
        tr = SpiIocTransfer(
            tx_buf=ctypes.addressof(tx_buf),
            rx_buf=ctypes.addressof(rx_buf),
            len=n,
            speed_hz=self.speed_hz,
            delay_usecs=0,
            bits_per_word=self.bits_per_word,
            cs_change=0,
        )
        self._ioctl(self._fd, SPI_IOC_MESSAGE(1), tr)
        return rx_buf.raw

    def xfer_multi(self, txs: Sequence[bytes]) -> List[bytes]:
        """``len(txs)`` transfers in one ``SPI_IOC_MESSAGE(n)`` ioctl; chip select is released between them
        (``cs_change=1`` on every transfer but the last, spidev semantics). The tx/rx buffers and the transfer
        array are allocated once and reused (ADR-0027 fast drain; the plain :meth:`xfer` is unchanged)."""
        if self._fd is None:
            raise OSError("SPI transport is closed")
        n = len(txs)
        if n == 0:
            return []
        total = sum(len(t) for t in txs)
        if total == 0:
            return [b"" for _ in txs]
        cache = self._mcache
        if cache is None or cache[0] < total:
            cap = max(total, 1024)
            tx_buf, rx_buf = ctypes.create_string_buffer(cap), ctypes.create_string_buffer(cap)
            cache = self._mcache = (cap, tx_buf, rx_buf, ctypes.addressof(tx_buf), ctypes.addressof(rx_buf), {})
        _, tx_buf, rx_buf, tx_addr, rx_addr, arrays = cache
        arr = arrays.get(n)
        if arr is None:
            arr = arrays[n] = (SpiIocTransfer * n)()
        off = 0
        for k, tx in enumerate(txs):
            ln = len(tx)
            ctypes.memmove(tx_addr + off, bytes(tx), ln)
            tr = arr[k]
            tr.tx_buf, tr.rx_buf, tr.len = tx_addr + off, rx_addr + off, ln
            tr.speed_hz, tr.delay_usecs, tr.bits_per_word = self.speed_hz, 0, self.bits_per_word
            tr.cs_change = 1 if k < n - 1 else 0
            off += ln
        self._ioctl(self._fd, SPI_IOC_MESSAGE(n), arr)
        raw = ctypes.string_at(rx_addr, total)
        out, off = [], 0
        for tx in txs:
            out.append(raw[off:off + len(tx)])
            off += len(tx)
        return out

    def close(self) -> None:
        fd, self._fd = self._fd, None
        if fd is not None:
            os.close(fd)


# --------------------------------------------------------------------------- registers
READ_FLAG = 0x80
REG_BANK_SEL = 0x7F  # same address in every bank

# user bank 0
REG_WHO_AM_I = 0x00
REG_USER_CTRL = 0x03
REG_PWR_MGMT_1 = 0x06
REG_PWR_MGMT_2 = 0x07
REG_INT_ENABLE_1 = 0x11  # bit 0 RAW_DATA_0_RDY_EN
REG_INT_STATUS_1 = 0x1A  # bit 0 RAW_DATA_0_RDY_INT: new sensor data since the last read of this register
REG_INT_ENABLE_2 = 0x12  # bits 4:0 FIFO_OVERFLOW_EN
REG_INT_STATUS_2 = 0x1B  # bits 4:0 FIFO_OVERFLOW_INT (cleared by reading the register)
REG_ACCEL_XOUT_H = 0x2D  # 0x2D..0x32 accel, 0x33..0x38 gyro, 0x39..0x3A temperature
REG_TEMP_OUT_H = 0x39
REG_FIFO_EN_1 = 0x66  # SLV_x_FIFO_EN (auxiliary I2C slaves): kept 0
REG_FIFO_EN_2 = 0x67  # bit 4 ACCEL_FIFO_EN, bits 3:1 GYRO_Z/Y/X_FIFO_EN, bit 0 TEMP_FIFO_EN
REG_FIFO_RST = 0x68  # bits 4:0 FIFO_RESET (assert, then de-assert)
REG_FIFO_MODE = 0x69  # bits 4:0: 0 = stream (overwrite oldest), 1 = snapshot (stop writing when full)
REG_FIFO_COUNTH = 0x70  # bits 4:0 = FIFO_CNT[12:8]; FIFO_COUNTL (0x71) = FIFO_CNT[7:0]; read both in one burst
REG_FIFO_R_W = 0x72  # FIFO data port: a burst read keeps popping bytes (the address does not auto-increment)

# user bank 2
REG_B2_GYRO_SMPLRT_DIV = 0x00
REG_B2_GYRO_CONFIG_1 = 0x01
REG_B2_ODR_ALIGN_EN = 0x09
REG_B2_ACCEL_SMPLRT_DIV_1 = 0x10
REG_B2_ACCEL_SMPLRT_DIV_2 = 0x11
REG_B2_ACCEL_CONFIG = 0x14
# Self-test enable bits (DS-000189 rev 1.3, §10.3 GYRO_CONFIG_2 and §10.16 ACCEL_CONFIG_2, user bank 2)
REG_B2_GYRO_CONFIG_2 = 0x02  # bits 5:3 XGYRO_CTEN, YGYRO_CTEN, ZGYRO_CTEN; bits 2:0 GYRO_AVGCFG
REG_B2_ACCEL_CONFIG_2 = 0x15  # bits 4:2 AX/AY/AZ_ST_EN_REG; bits 1:0 DEC3_CFG
GYRO_ST_BITS = 0x38
ACCEL_ST_BITS = 0x1C
SELFTEST_AXES = {"both": (ACCEL_ST_BITS, GYRO_ST_BITS), "accel": (ACCEL_ST_BITS, 0), "gyro": (0, GYRO_ST_BITS)}

WHO_AM_I_VALUE = 0xEA
PWR_MGMT_1_DEVICE_RESET = 0x80
PWR_MGMT_1_SLEEP = 0x40
USER_CTRL_I2C_IF_DIS = 0x10
RAW_DATA_0_RDY = 0x01
USER_CTRL_FIFO_EN = 0x40
FIFO_EN_2_ACCEL = 0x10
FIFO_EN_2_GYRO_XYZ = 0x0E
FIFO_RST_ALL = 0x1F
FIFO_MODE_SNAPSHOT = 0x1F
FIFO_OVERFLOW_BITS = 0x1F

# FIFO geometry (DS-000189: 512-byte FIFO). Frame = the enabled data registers in address order:
# ACCEL_X/Y/Z then GYRO_X/Y/Z, big-endian int16 -> 12 bytes. 512 is not a multiple of 12, so a full FIFO
# may end in a partial frame; an overflow therefore always leads to a FIFO reset.
FIFO_SIZE = 512
FIFO_FRAME_LEN = 12
FIFO_MAX_FRAMES = FIFO_SIZE // FIFO_FRAME_LEN  # 42 complete frames = 112 ms at 375 Hz
READ_MODES = ("poll", "fifo")
FIFO_EVENT_LOG_ENV = "TINY_AERO_FIFO_EVENT_LOG"
# FIFO-mode timing (see Icm20948Provider._drain_fifo)
FIFO_SLEW_GAIN = 0.1  # fraction of the clock error corrected per drain
FIFO_MAX_RATE_ERROR = 0.02  # slew bound per drain: 2 % of the burst length (tracks ODR offsets up to 2 %)
FIFO_REANCHOR_PERIODS = 8.0  # timeline behind the clock by more than this -> re-anchor (visible gap)
FIFO_REANCHOR_STEP = 0.5  # timeline ahead by more than FIFO_REANCHOR_PERIODS -> pull back this many periods
FIFO_PARTIAL_LIMIT = 2  # consecutive non-frame-multiple counts -> treat as lost alignment, reset
FIFO_STALL_S = 0.25  # no frame for this long (or 4 drain periods if longer) -> read error
# Frame-rate plausibility (2026-12-16 O1 finding: the FIFO delivered ~2x the nominal frame count for a whole cell and
# the bounded pull-back let the timeline run ~56 s ahead of the clock). Never triggers at the nominal rate.
FIFO_RATE_WINDOW_S = 2.0  # delivered frames are counted over at least this much host time (or 64 periods if longer)
FIFO_RATE_FAULT_RATIO = 1.25  # delivered rate above this multiple of the nominal ODR -> rate fault
FIFO_RATE_FAULT_LEAD_S = 0.5  # timeline ahead of the clock by more than this (or 24 + drain periods) -> rate fault
FIFO_RATE_FAULT_LIMIT = 3  # rate faults in a row without a clean rate window in between -> SensorError
# The rate windows count across FIFO resets: every drain adds its frames and the host time since the previous drain
# (after a FIFO reset: since just before the reset; the first drain after open() / a start-up flush is not counted),
# so frequent overflow resets (a loaded host and a 2x FIFO) no longer keep the window from filling.
FIFO_RATE_FAST_WINDOW_S = 0.75  # short window (or 24 periods if longer), only for the first detection outside a
FIFO_RATE_FAST_RATIO = 1.75  # quarantine: a rate above this multiple of the ODR over it is a fault at once
# A quarantine without a clean rate window ends only after this much host time without a fault / backwards step:
FIFO_RATE_QUARANTINE_MAX_S = 4.0
# The lead trigger is the tighter one for a steady excess: the pull-back absorbs at most FIFO_REANCHOR_STEP periods
# per drain (about +6 % at drain 8, +4 % at drain 12, less with larger drains under host load); above that the lead
# grows until it trips. Such a chip passes the clean rate window between faults, so lead faults escalate on their own:
FIFO_LEAD_FAULT_LIMIT = 3  # lead faults within FIFO_LEAD_FAULT_HORIZON_S -> SensorError
FIFO_LEAD_FAULT_HORIZON_S = 600.0

RAW_BLOCK_LEN = 14
BASE_ODR_HZ = 1125.0  # ODR = 1125 / (1 + divider) when the DLPF is enabled

ACCEL_LSB_PER_G: Dict[int, float] = {2: 16384.0, 4: 8192.0, 8: 4096.0, 16: 2048.0}
GYRO_LSB_PER_DPS: Dict[int, float] = {250: 131.0, 500: 65.5, 1000: 32.8, 2000: 16.4}
_ACCEL_FS_SEL: Dict[int, int] = {2: 0, 4: 1, 8: 2, 16: 3}
_GYRO_FS_SEL: Dict[int, int] = {250: 0, 500: 1, 1000: 2, 2000: 3}

# Datasheet: TEMP_degC = (TEMP_OUT - RoomTemp_Offset) / Temp_Sensitivity + 21
TEMP_SENSITIVITY_LSB_PER_C = 333.87
TEMP_OFFSET_C = 21.0

_RAW_STRUCT = struct.Struct(">7h")
_FIFO_FRAME_STRUCT = struct.Struct(">6h")


class _RateWindow:
    """Frames per host time over the most recent drains that cover at least ``span_min`` seconds. Each drain adds
    (host time since the previous drain or FIFO reset, frames read); a FIFO reset does not empty it, so the window
    also fills when overflow resets come every few hundred ms. ``push`` returns the rate once the window is full."""

    __slots__ = ("span_min", "hist", "span", "frames")

    def __init__(self, span_min: float) -> None:
        self.span_min = span_min
        self.hist: Deque[Tuple[float, int]] = deque()
        self.span = 0.0
        self.frames = 0

    def clear(self) -> None:
        self.hist.clear()
        self.span = 0.0
        self.frames = 0

    def push(self, dt: float, n: int) -> Optional[float]:
        hist = self.hist
        hist.append((dt, n))
        self.span += dt
        self.frames += n
        while len(hist) >= 2 and self.span - hist[0][0] >= self.span_min:
            old_dt, old_n = hist.popleft()
            self.span -= old_dt
            self.frames -= old_n
        if self.span >= self.span_min:
            return self.frames / self.span
        return None


class RawBurst:
    """One FIFO drain handed out raw (ADR-0027 v2 chain): ``n`` frames of 12 bytes in ``data``. Frame ``k`` has
    the timestamp ``t_anchor + (i_first + k - i_anchor) * period`` (the same expression as the per-sample path),
    meta ``{"temp_c": temp_c}`` plus ``meta_all`` on every frame (rate fault / quarantine / backstep overlap
    markers, empty normally) plus ``meta0`` on frame 0, and - with a stimulus - the label ``labels[k]``."""

    __slots__ = ("data", "n", "t_anchor", "i_anchor", "i_first", "period", "meta0", "temp_c", "labels", "meta_all")

    def __init__(self, data: bytes, n: int, t_anchor: float, i_anchor: int, i_first: int, period: float,
                 meta0: Dict[str, object], temp_c: Optional[float], labels=None,
                 meta_all: Optional[Dict[str, object]] = None) -> None:
        self.data, self.n, self.t_anchor, self.i_anchor, self.i_first = data, n, t_anchor, i_anchor, i_first
        self.period, self.meta0, self.temp_c, self.labels = period, meta0, temp_c, labels
        self.meta_all: Dict[str, object] = meta_all or {}

    def t(self, k: int) -> float:
        return self.t_anchor + (self.i_first + k - self.i_anchor) * self.period


def odr_hz(divider: int) -> float:
    """Output data rate for a sample-rate divider (10 -> 102.27 Hz)."""
    if not 0 <= divider <= 255:
        raise ValueError("divider must be 0..255")
    return BASE_ODR_HZ / (1.0 + divider)


def divider_for_rate(rate_hz: float) -> int:
    """Divider whose ODR is closest to ``rate_hz`` (100 Hz -> 10, i.e. 102.27 Hz).

    The chip cannot produce exactly 100 Hz: the neighbours are 102.27 Hz (div 10) and
    93.75 Hz (div 11).
    """
    if not rate_hz > 0:
        raise ValueError("rate_hz must be > 0")
    ideal = BASE_ODR_HZ / rate_hz - 1.0
    candidates = {min(255, max(0, int(math.floor(ideal)))), min(255, max(0, int(math.ceil(ideal))))}
    return min(sorted(candidates), key=lambda d: abs(odr_hz(d) - rate_hz))


def parse_raw_block(block: bytes) -> Tuple[int, int, int, int, int, int, int]:
    """Decode 14 data bytes into signed (ax, ay, az, gx, gy, gz, temp), big-endian int16."""
    if len(block) != RAW_BLOCK_LEN:
        raise ValueError(f"raw block must be {RAW_BLOCK_LEN} bytes, got {len(block)}")
    return _RAW_STRUCT.unpack(bytes(block))  # type: ignore[return-value]


def parse_fifo_frame(frame: bytes) -> Tuple[int, int, int, int, int, int]:
    """Decode one 12-byte FIFO frame into signed (ax, ay, az, gx, gy, gz), big-endian int16.

    Same axis order, byte order and sign as the data registers, so the scaling of the polled path applies
    unchanged."""
    if len(frame) != FIFO_FRAME_LEN:
        raise ValueError(f"FIFO frame must be {FIFO_FRAME_LEN} bytes, got {len(frame)}")
    return _FIFO_FRAME_STRUCT.unpack(bytes(frame))  # type: ignore[return-value]


def fifo_count_from_bytes(hi: int, lo: int) -> int:
    """FIFO_CNT from FIFO_COUNTH (only bits 4:0 are the count) and FIFO_COUNTL."""
    return ((hi & 0x1F) << 8) | (lo & 0xFF)


def raw_temp_to_celsius(raw: int) -> float:
    return raw / TEMP_SENSITIVITY_LSB_PER_C + TEMP_OFFSET_C


@dataclass(frozen=True)
class Icm20948Config:
    """Chip configuration. Defaults: accel +-8 g, gyro +-2000 dps, 375 Hz.

    Defaults match the training data domain (UAV-FD, ArduPilot INS_ACCEL_FILTER=20 Hz,
    INS_GYRO_FILTER=46 Hz, ~387 Hz logging resampled to 375 Hz): ACCEL_DLPFCFG=4 (23.9 Hz),
    GYRO_DLPFCFG=3 (51.2 Hz), divider 2 -> 1125/3 = 375 Hz. See docs/SENSOR_INTEGRATION.md.

    The software chains of ADR-0023 (``tiny_aero.sensors.chain.CHAIN_SPECS``) use a wide on-chip DLPF instead:
    DLPFCFG 7 at divider 0 (1125 Hz) or DLPFCFG 2 at divider 2 (375 Hz), FIFO read mode only
    (``ChainSpec.chip_config``). Simulator only; not yet run on the board.
    """

    accel_fs_g: int = 8
    gyro_fs_dps: int = 2000
    accel_dlpf: int = 4  # ACCEL_DLPFCFG 0..7 (4: 23.9 Hz 3 dB bandwidth)
    gyro_dlpf: int = 3  # GYRO_DLPFCFG 0..7 (3: 51.2 Hz 3 dB bandwidth)
    sample_rate_div: int = 2  # ODR = 1125 / (1 + div) = 375 Hz
    max_consecutive_errors: int = 10
    # Read INT_STATUS_1 before each data block: a read without RAW_DATA_0_RDY (or a block identical to the
    # previous one) is a stale/duplicate sample and is counted in stats.duplicates (CQ-05).
    data_ready_check: bool = True
    # "poll": one register-block read per sample on a host timer (default; run on the O1, see module doc).
    # "fifo": the chip queues accel+gyro frames in its 512-byte FIFO and the host drains every complete frame
    #         every ``fifo_drain_samples`` periods, so a host stall shorter than the FIFO depth (42 frames,
    #         112 ms at 375 Hz) loses nothing. Verified on the O1 2026-12-14 (240 s soak); opt-in, not the default.
    read_mode: str = "poll"
    fifo_drain_samples: int = 8  # drain cadence in sample periods (8 -> 21.3 ms at 375 Hz)
    fifo_max_burst_frames: int = FIFO_MAX_FRAMES  # frames per SPI transfer (42 -> 505-byte transfer)
    # ADR-0027 fast drain (FIFO mode only; off by default, enabled by the v2 sensor chain): INT_STATUS_2 + FIFO
    # count (+ temperature when due) in one SPI_IOC_MESSAGE, the frames in a second one -> 2 ioctls per drain
    # instead of 4; the die temperature is read at most every ``temp_interval_s`` (the last value is reused).
    fifo_fast: bool = False
    temp_interval_s: float = 1.0

    def __post_init__(self) -> None:
        if self.accel_fs_g not in ACCEL_LSB_PER_G:
            raise ValueError(f"accel_fs_g must be one of {sorted(ACCEL_LSB_PER_G)}")
        if self.gyro_fs_dps not in GYRO_LSB_PER_DPS:
            raise ValueError(f"gyro_fs_dps must be one of {sorted(GYRO_LSB_PER_DPS)}")
        if not 0 <= self.accel_dlpf <= 7 or not 0 <= self.gyro_dlpf <= 7:
            raise ValueError("DLPF settings must be 0..7")
        if not 0 <= self.sample_rate_div <= 255:
            raise ValueError("sample_rate_div must be 0..255")
        if self.max_consecutive_errors < 1:
            raise ValueError("max_consecutive_errors must be >= 1")
        if self.read_mode not in READ_MODES:
            raise ValueError(f"read_mode must be one of {READ_MODES}")
        # A cycle may be deferred once (partial frame, see _drain_fifo): 3 drain periods must still fit in the
        # FIFO with margin, hence <= 12 samples (3 * 12 = 36 < 42 frames).
        if not 1 <= self.fifo_drain_samples <= 12:
            raise ValueError("fifo_drain_samples must be 1..12")
        if not 1 <= self.fifo_max_burst_frames <= FIFO_MAX_FRAMES:
            raise ValueError(f"fifo_max_burst_frames must be 1..{FIFO_MAX_FRAMES}")
        if not self.temp_interval_s > 0:
            raise ValueError("temp_interval_s must be > 0")

    @property
    def odr_hz(self) -> float:
        return odr_hz(self.sample_rate_div)

    @property
    def accel_scale(self) -> float:
        """m/s^2 per LSB."""
        return G0 / ACCEL_LSB_PER_G[self.accel_fs_g]

    @property
    def gyro_scale(self) -> float:
        """rad/s per LSB."""
        return DEG2RAD / GYRO_LSB_PER_DPS[self.gyro_fs_dps]


class Icm20948Provider(SensorProvider):
    """Live ICM-20948 provider (``is_live=True``). Both read modes were run on the O1 (FIFO: 2026-12-14 soak).

    Parameters
    ----------
    config : chip configuration
    transport : an already constructed :class:`SpiTransport` (tests inject a simulator).
        When None, ``transport_factory`` (default: ``SpidevTransport(device, speed_hz)``)
        is called in :meth:`open`.
    device, speed_hz : used only by the default transport factory
    clock, sleep : injectable for tests; defaults are ``time.monotonic`` and a stop-aware
        wait. ``settle_sleep`` is used for the fixed delays of the init sequence.
    stimulus : self-test stimulus control (ADR-0013). Poll mode applies and labels it per read. FIFO mode applies
        it between drains (plus one extra wake-up per scheduled edge) and labels each frame by its timestamp;
        FIFO + stimulus is simulator-tested only, not yet run on the board.
    """

    SOURCE_ID = "icm20948-spi"

    def __init__(
        self,
        config: Optional[Icm20948Config] = None,
        transport: Optional[SpiTransport] = None,
        device: str = DEFAULT_SPI_DEVICE,
        speed_hz: int = 1_000_000,
        transport_factory: Optional[Callable[[], SpiTransport]] = None,
        clock: Optional[Clock] = None,
        sleep: Optional[Sleeper] = None,
        settle_sleep: Optional[Sleeper] = None,
        stimulus=None,
        selftest_axes: str = "both",
        event_log: Optional[bool] = None,
    ) -> None:
        self.config = config if config is not None else Icm20948Config()
        if selftest_axes not in SELFTEST_AXES:
            raise ValueError(f"selftest_axes must be one of {sorted(SELFTEST_AXES)}")
        # A stimulus-capable run is labelled in the source id itself (ADR-0013), so a log or the dashboard
        # can never present self-test actuation as ordinary live motion.
        source = self.SOURCE_ID + ("+selftest" if stimulus is not None else "")
        super().__init__(source, self.config.odr_hz, is_live=True, clock=clock, sleep=sleep)
        self.stimulus = stimulus  # tiny_aero.stimulus.StimulusControl or None
        self._st_masks = SELFTEST_AXES[selftest_axes]
        self._st_applied = False  # True whenever self-test bits may be set (see set_self_test)
        if not 0 < speed_hz <= SPI_MAX_SPEED_HZ:
            raise ValueError(f"speed_hz must be in (0, {SPI_MAX_SPEED_HZ}]")
        self._transport = transport
        self._owns_transport = transport is None
        if transport_factory is None:
            def transport_factory() -> SpiTransport:
                return SpidevTransport(device, speed_hz)
        self._transport_factory = transport_factory
        self._settle = settle_sleep if settle_sleep is not None else time.sleep
        self._period = 1.0 / self.config.odr_hz
        self._deadline = 0.0
        self._bank: Optional[int] = None
        self._consecutive_errors = 0
        self._prev_block: Optional[bytes] = None
        # FIFO mode state (see _drain_fifo)
        self._pending: Deque[SensorSample] = deque()
        self._fifo_index = 0  # running index of the next frame taken from the FIFO
        self._t_anchor: Optional[float] = None  # timestamp of frame _i_anchor; None -> anchor at the next drain
        self._i_anchor = 0
        self._last_t: Optional[float] = None  # timestamp of the last frame turned into a sample
        self._last_frame_clock = 0.0  # host clock when the last frame was drained (stall detection)
        self._partial_cycles = 0  # consecutive drains that saw a count that is not a whole number of frames
        self._gap_reason: Optional[str] = None  # set by a FIFO reset; labels the next sample
        self.startup_flushes = 0  # FIFO full before the first sample was delivered (see _drain_fifo)
        self._startup_flag = False
        # frame-rate plausibility (see _drain_fifo): frames per host time over sliding windows
        self._rate_win = _RateWindow(max(FIFO_RATE_WINDOW_S, 64 * self._period))
        self._rate_fast = _RateWindow(max(FIFO_RATE_FAST_WINDOW_S, 24 * self._period))
        self._rate_window_s = self._rate_win.span_min
        self._rate_seg_t: Optional[float] = None  # host time of the previous drain (or reset); None -> not counted
        self._rate_lead_limit = max(FIFO_RATE_FAULT_LEAD_S,
                                    (2 * FIFO_REANCHOR_PERIODS + self.config.fifo_drain_samples) * self._period)
        self._rate_streak = 0  # rate faults since the last clean rate window
        self._rate_quarantine = False  # after a rate fault, until a clean rate window: bursts flagged invalid
        self._rate_evidence_t = -math.inf  # host time of the last rate fault / backstep in quarantine
        self._lead_fault_ts: Deque[float] = deque()  # host times of recent lead faults (FIFO_LEAD_FAULT_LIMIT)
        self._backstep_until: Optional[float] = None  # newest timestamp before a backwards step (overlap marker)
        self._drain_since: Optional[float] = None  # ms between the previous and the current count read
        self._last_target: Optional[float] = None  # host-clock estimate of the newest delivered frame
        # FIFO mode + self-test stimulus: (host time the bits took their state, bits possibly on, command label),
        # oldest first; a frame is labelled with the last entry at or before its timestamp
        self._st_marks: Deque[Tuple[float, bool, str]] = deque()
        self._st_eval_t = -math.inf  # host time of the last stimulus evaluation (FIFO mode)
        self._st_retry = False  # a self-test write failed half-way (FIFO mode): redo it at the next step
        # ADR-0027: raw-burst hand-off for the v2 sensor chain (read_raw_burst) instead of one SensorSample per frame
        self.raw_bursts = False
        self._raw_pending: Deque[RawBurst] = deque()
        self._temp_c: Optional[float] = None  # fast drain: last die temperature and when it was read
        self._temp_t = -math.inf
        # ADR-0027 per-event diagnostics (FIFO resets, read errors): one stderr line each, off unless asked for
        # ($TINY_AERO_FIFO_EVENT_LOG=1 or event_log=True); never changes the samples
        if event_log is None:
            event_log = os.environ.get(FIFO_EVENT_LOG_ENV) == "1"
        self.event_log = bool(event_log)
        self.fifo_events: Deque[Dict[str, object]] = deque(maxlen=1000)
        self._last_count: Optional[int] = None  # FIFO count / status of the last drain (event context)
        self._last_status: Optional[int] = None
        self._prev_drain_t: Optional[float] = None  # host time of the last count read
        self._evt_since: Optional[float] = None  # event log: ms since the previous drain, set by the current drain
        self._tx_frames: Dict[int, bytes] = {}  # fast drain: cached FIFO read requests by burst size (frames)
        self.speed_hz = int(speed_hz)

    # ------------------------------------------------------------------ register access
    def _bus(self) -> SpiTransport:
        if self._transport is None:
            raise SensorError("ICM-20948 transport is not open")
        return self._transport

    def read_registers(self, reg: int, count: int) -> bytes:
        """Burst-read ``count`` bytes starting at ``reg`` in the current bank."""
        rx = self._bus().xfer(bytes([(reg & 0x7F) | READ_FLAG]) + bytes(count))
        if len(rx) != count + 1:
            raise OSError(f"short SPI transfer: expected {count + 1} bytes, got {len(rx)}")
        return bytes(rx[1:])

    def read_register(self, reg: int) -> int:
        return self.read_registers(reg, 1)[0]

    def write_register(self, reg: int, value: int) -> None:
        self._bus().xfer(bytes([reg & 0x7F, value & 0xFF]))

    def select_bank(self, bank: int) -> None:
        if not 0 <= bank <= 3:
            raise ValueError("bank must be 0..3")
        self.write_register(REG_BANK_SEL, bank << 4)
        self._bank = bank

    def set_self_test(self, accel_mask: int, gyro_mask: int) -> None:
        """Write the self-test enable bits (read-modify-write, other bits kept) and return to bank 0.

        ``_st_applied`` is set BEFORE turning anything on and cleared only after a successful clear, so a
        partial write or an exception always leaves close() responsible for clearing the bits."""
        if accel_mask or gyro_mask:
            self._st_applied = True
        self.select_bank(2)
        v = self.read_register(REG_B2_GYRO_CONFIG_2)
        self.write_register(REG_B2_GYRO_CONFIG_2, (v & ~GYRO_ST_BITS & 0xFF) | (gyro_mask & GYRO_ST_BITS))
        v = self.read_register(REG_B2_ACCEL_CONFIG_2)
        self.write_register(REG_B2_ACCEL_CONFIG_2, (v & ~ACCEL_ST_BITS & 0xFF) | (accel_mask & ACCEL_ST_BITS))
        self.select_bank(0)
        if not (accel_mask or gyro_mask):
            self._st_applied = False

    def read_raw_block(self) -> bytes:
        """Burst-read the 14 data bytes (accel, gyro, temperature) from user bank 0."""
        if self._bank != 0:
            self.select_bank(0)
        return self.read_registers(REG_ACCEL_XOUT_H, RAW_BLOCK_LEN)

    def read_data_ready(self) -> bool:
        """RAW_DATA_0_RDY of INT_STATUS_1 (bank 0); reading the register clears the flag."""
        if self._bank != 0:
            self.select_bank(0)
        return bool(self.read_register(REG_INT_STATUS_1) & RAW_DATA_0_RDY)

    # ------------------------------------------------------------------ conversion
    def convert(self, raw: Tuple[int, int, int, int, int, int, int]) -> Tuple[List[float], float]:
        """Raw counts -> ([ax, ay, az] m/s^2 + [gx, gy, gz] rad/s, temperature in degC)."""
        a, g = self.config.accel_scale, self.config.gyro_scale
        si = [raw[0] * a, raw[1] * a, raw[2] * a, raw[3] * g, raw[4] * g, raw[5] * g]
        return si, raw_temp_to_celsius(raw[6])

    # ------------------------------------------------------------------ lifecycle
    def _open(self) -> None:
        if self._transport is None:
            self._transport = self._transport_factory()
            self._owns_transport = True
        try:
            self._init_chip()
        except Exception:
            self._release_transport()
            raise
        self._consecutive_errors = 0
        self._prev_block = None
        self._st_applied = False  # the soft reset in _init_chip clears the self-test bits
        self._pending.clear()
        self._fifo_index = 0
        self._t_anchor = None
        self._last_t = None
        self._partial_cycles = 0
        self._gap_reason = None
        self.startup_flushes = 0
        self._startup_flag = False
        self._rate_clear()
        self._rate_streak = 0
        self._rate_quarantine = False
        self._rate_evidence_t = -math.inf
        self._lead_fault_ts.clear()
        self._backstep_until = None
        self._drain_since = None
        self._last_target = None
        self._last_frame_clock = self._clock()
        self._st_marks.clear()
        self._st_eval_t = -math.inf
        self._st_retry = False
        self._raw_pending.clear()
        self._temp_c, self._temp_t = None, -math.inf
        self._last_count = self._last_status = self._prev_drain_t = None
        if self.stimulus is not None:
            self._st_marks.append((-math.inf, False, self.stimulus.spec.label()))
        if self.config.read_mode == "fifo":
            self._deadline = self._clock() + self._drain_period
        else:
            self._deadline = self._clock() + self._period

    def _release_transport(self) -> None:
        tr = self._transport
        if tr is not None and self._owns_transport:
            self._transport = None
            tr.close()
        self._bank = None

    def _close(self) -> None:
        if self._st_applied and self._transport is not None:
            try:  # never leave the sensor in self-test mode
                self.set_self_test(0, 0)
            except OSError:
                pass
            self._st_applied = False
        self._release_transport()

    def _init_chip(self) -> None:
        cfg = self.config
        # Start from a known bank, then soft-reset the chip.
        self.select_bank(0)
        v = self.read_register(REG_PWR_MGMT_1)
        self.write_register(REG_PWR_MGMT_1, v | PWR_MGMT_1_DEVICE_RESET)
        self._settle(0.100)
        # Wake up (reset leaves the chip asleep).
        v = self.read_register(REG_PWR_MGMT_1)
        self.write_register(REG_PWR_MGMT_1, v & ~PWR_MGMT_1_SLEEP & 0xFF)
        self._settle(0.020)
        # SPI only: disable the I2C slave interface.
        self.select_bank(0)
        v = self.read_register(REG_USER_CTRL)
        self.write_register(REG_USER_CTRL, v | USER_CTRL_I2C_IF_DIS)
        who = self.read_register(REG_WHO_AM_I)
        if who != WHO_AM_I_VALUE:
            raise SensorError(f"ICM-20948 WHO_AM_I mismatch: expected 0x{WHO_AM_I_VALUE:02X}, got 0x{who:02X}")

        self.select_bank(2)
        # Gyro: DLPF config + FCHOICE (enable DLPF) first, then full-scale.
        v = self.read_register(REG_B2_GYRO_CONFIG_1)
        self.write_register(REG_B2_GYRO_CONFIG_1, (v & 0xC6) | (cfg.gyro_dlpf << 3) | 0x01)
        v = self.read_register(REG_B2_GYRO_CONFIG_1)
        self.write_register(REG_B2_GYRO_CONFIG_1, (v & ~0x06 & 0xFF) | (_GYRO_FS_SEL[cfg.gyro_fs_dps] << 1))
        # Accel: same bit layout.
        v = self.read_register(REG_B2_ACCEL_CONFIG)
        self.write_register(REG_B2_ACCEL_CONFIG, (v & 0xC6) | (cfg.accel_dlpf << 3) | 0x01)
        v = self.read_register(REG_B2_ACCEL_CONFIG)
        self.write_register(REG_B2_ACCEL_CONFIG, (v & ~0x06 & 0xFF) | (_ACCEL_FS_SEL[cfg.accel_fs_g] << 1))
        # Same divider for both sensors, with aligned output data rates.
        self.write_register(REG_B2_GYRO_SMPLRT_DIV, cfg.sample_rate_div)
        self.write_register(REG_B2_ACCEL_SMPLRT_DIV_1, 0x00)
        self.write_register(REG_B2_ACCEL_SMPLRT_DIV_2, cfg.sample_rate_div)
        self.write_register(REG_B2_ODR_ALIGN_EN, 0x01)
        self.select_bank(0)
        if cfg.data_ready_check:
            # route raw-data-ready into INT_STATUS_1 (the INT pin itself is not used by this driver)
            v = self.read_register(REG_INT_ENABLE_1)
            self.write_register(REG_INT_ENABLE_1, v | RAW_DATA_0_RDY)
            self.read_data_ready()  # clear a flag left over from the configuration phase
        if cfg.read_mode == "fifo":
            self._init_fifo()

    def _init_fifo(self) -> None:
        """Route accel + gyro (no temperature, no auxiliary slaves) into FIFO 0, snapshot mode, then reset it.

        Snapshot mode stops writing when the FIFO is full instead of overwriting the oldest bytes, so the frames
        already queued stay aligned; the driver resets the FIFO on any overflow anyway (_drain_fifo)."""
        self.select_bank(0)
        v = self.read_register(REG_USER_CTRL)
        self.write_register(REG_USER_CTRL, v & ~USER_CTRL_FIFO_EN & 0xFF)
        self.write_register(REG_FIFO_EN_1, 0x00)
        self.write_register(REG_FIFO_EN_2, 0x00)
        self.write_register(REG_FIFO_MODE, FIFO_MODE_SNAPSHOT)
        v = self.read_register(REG_INT_ENABLE_2)
        self.write_register(REG_INT_ENABLE_2, v | FIFO_OVERFLOW_BITS)  # status bit only; the INT pin is unused
        self.reset_fifo()
        self.write_register(REG_FIFO_EN_2, FIFO_EN_2_ACCEL | FIFO_EN_2_GYRO_XYZ)
        v = self.read_register(REG_USER_CTRL)
        self.write_register(REG_USER_CTRL, v | USER_CTRL_FIFO_EN)

    def reset_fifo(self) -> None:
        """Empty the FIFO (FIFO_RST assert/de-assert) and clear a pending overflow flag. Bank 0."""
        if self._bank != 0:
            self.select_bank(0)
        self.write_register(REG_FIFO_RST, FIFO_RST_ALL)
        # Not re-checked against DS-000189 / on the O1: InvenSense's reference driver reportedly releases the
        # reset with 0x1E (keeps FIFOs 1-4 in reset). 0x00 is expected to be harmless; it is on the S6 board
        # checklist (docs/SENSOR_INTEGRATION.md section 3b) together with the 12-byte frame assumption.
        self.write_register(REG_FIFO_RST, 0x00)
        self.read_register(REG_INT_STATUS_2)  # read-to-clear

    def read_fifo_count(self) -> int:
        """Bytes currently in the FIFO (FIFO_COUNTH/L read in one burst). Bank 0."""
        if self._bank != 0:
            self.select_bank(0)
        hi, lo = self.read_registers(REG_FIFO_COUNTH, 2)
        return fifo_count_from_bytes(hi, lo)

    def read_fifo_frames(self, n_frames: int) -> List[bytes]:
        """Pop ``n_frames`` complete frames, in SPI transfers of at most ``fifo_max_burst_frames`` frames."""
        if self._bank != 0:
            self.select_bank(0)
        out: List[bytes] = []
        left = n_frames
        while left > 0:
            k = min(left, self.config.fifo_max_burst_frames)
            data = self.read_registers(REG_FIFO_R_W, k * FIFO_FRAME_LEN)
            out.extend(data[i:i + FIFO_FRAME_LEN] for i in range(0, len(data), FIFO_FRAME_LEN))
            left -= k
        return out

    # ------------------------------------------------------------------ sampling
    @staticmethod
    def _validity(raw, dead: bool, meta: Dict[str, object]) -> int:
        """Validity bits of one accel+gyro sample; flags go into ``meta``. Shared by poll and FIFO modes."""
        # A floating or dead bus reads as all-ones / all-zeros: never plausible data.
        if dead:
            meta["bus_suspect"] = True
            return 0
        if "rate_fault" in meta or "rate_suspect" in meta or "backstep_overlap" in meta:
            # FIFO frame rate implausible, or a frame at / just after a backwards time step (see _drain_fifo):
            # the window's time base cannot be trusted
            return 0
        valid = VALID_ALL
        if any(v in (32767, -32768) for v in raw[0:3]):
            valid &= ~VALID_ACCEL
            meta["saturated"] = True
        if any(v in (32767, -32768) for v in raw[3:6]):
            valid &= ~VALID_GYRO
            meta["saturated"] = True
        return valid

    def _next_sample(self) -> Optional[SensorSample]:
        if self.config.read_mode == "fifo":
            return self._next_sample_fifo()
        return self._next_sample_poll()

    def _next_sample_poll(self) -> Optional[SensorSample]:
        period = self._period
        while not self.stop_event.is_set():
            # Absolute-deadline pacing: deadlines advance by exactly one period, so
            # scheduling jitter never accumulates into drift.
            now = self._clock()
            if now < self._deadline:
                self._wait(self._deadline - now)
                if self.stop_event.is_set():
                    return None
            else:
                behind = now - self._deadline
                if behind >= period:
                    missed = int(behind / period)
                    self.stats.late += 1
                    self.stats.dropped += missed
                    self._deadline += missed * period
            self._deadline += period

            try:
                if self.stimulus is not None:
                    want = self.stimulus.active(self._clock())
                    if want != self._st_applied:
                        self.set_self_test(*(self._st_masks if want else (0, 0)))
                ready = self.read_data_ready() if self.config.data_ready_check else True
                block = self.read_raw_block()
                t = self._clock()
            except OSError as exc:
                self.stats.read_errors += 1
                self._consecutive_errors += 1
                self._bank = None  # force a bank re-select on the next attempt
                if self._consecutive_errors >= self.config.max_consecutive_errors:
                    raise SensorError(
                        f"ICM-20948: {self._consecutive_errors} consecutive SPI read errors: {exc}"
                    ) from exc
                continue
            self._consecutive_errors = 0

            raw = parse_raw_block(block)
            si, temp_c = self.convert(raw)
            meta: Dict[str, object] = {"temp_c": temp_c}
            # Stale read: the chip produced no new sample since the previous read (its oscillator runs
            # slightly slower than our poll clock) or the block repeats bit for bit (white noise makes that
            # practically impossible for two genuine samples). Delivered, but counted and marked. A dead-bus
            # frame (all 0x00/0xFF) is a bus fault, flagged below, not a duplicate.
            bus_suspect = block == b"\xff" * RAW_BLOCK_LEN or block == b"\x00" * RAW_BLOCK_LEN
            if not bus_suspect and (not ready or block == self._prev_block):
                self.stats.duplicates += 1
                meta["stale"] = True
            self._prev_block = block
            if self.stimulus is not None:
                meta["stimulus"] = 1 if self._st_applied else 0
                meta["stimulus_mode"] = self.stimulus.spec.label()
            valid = self._validity(raw, bus_suspect, meta)
            return SensorSample(
                t_mono=t,
                source=self.source_id,
                seq=self._take_seq(),
                ax=si[0],
                ay=si[1],
                az=si[2],
                gx=si[3],
                gy=si[4],
                gz=si[5],
                valid=valid,
                meta=meta,
            )
        return None

    # ------------------------------------------------------------------ FIFO mode
    def buffered_samples(self) -> int:
        """Samples of the last FIFO drain not handed out yet (always 0 in poll mode). Lets a wrapper such as
        :class:`tiny_aero.sensors.chain.SensorChainProvider` process one drained burst at a time."""
        return len(self._pending)

    @property
    def _drain_period(self) -> float:
        return self.config.fifo_drain_samples * self._period

    def _next_sample_fifo(self) -> Optional[SensorSample]:
        """Hand out queued samples; when the queue is empty, wait for the next drain slot and drain the FIFO.

        The drain cadence only has to be fast enough that the FIFO never fills (42 frames); a late drain loses
        nothing as long as it comes before that, so lateness is counted in ``stats.late`` but no slot is
        dropped here. Lost samples are counted only where they are really lost (FIFO reset, ``stats.dropped``)."""
        while not self.stop_event.is_set():
            if self._pending:
                return self._pending.popleft()
            if not self._fifo_cycle():
                return None
        return None

    def read_raw_burst(self) -> Optional["RawBurst"]:
        """ADR-0027 v2 chain: the next drained burst as raw bytes (:class:`RawBurst`) instead of one
        :class:`SensorSample` per frame. Same scheduling, drain, timestamp and reset logic as the per-sample path
        (:meth:`_fifo_cycle`); ``stats.samples`` counts the frames handed out, as if each had been read. Needs
        ``read_mode == "fifo"`` and ``raw_bursts = True`` (set before :meth:`open`). None at stop."""
        if not self._opened:
            raise RuntimeError(f"{type(self).__name__} is not open")
        if self.config.read_mode != "fifo" or not self.raw_bursts:
            raise RuntimeError("read_raw_burst needs read_mode='fifo' and raw_bursts=True")
        while not self.stop_event.is_set():
            if self._raw_pending:
                b = self._raw_pending.popleft()
                self.stats.samples += b.n
                self._seq += b.n
                return b
            if not self._fifo_cycle():
                return None
        return None

    def _fifo_cycle(self) -> bool:
        """One scheduling step of the FIFO mode: wait for the next drain slot (or self-test edge), drain, apply
        the stimulus. False when a stop request ended the wait."""
        now = self._clock()
        wake, drain_due = self._deadline, True
        edge = self._stimulus_edge()
        if edge is not None and edge < wake:
            wake, drain_due = edge, False  # self-test edge before the next drain slot: wake for it alone
        waited = False
        if now < wake:
            self._wait(wake - now)
            if self.stop_event.is_set():
                return False
            waited = True
            now = self._clock()
        if not drain_due and now >= self._deadline:
            drain_due = True  # the edge wake-up overshot into the drain slot
        if not drain_due:
            self._fifo_stimulus_step()
            return True
        # Lateness is judged only when no wait came first (as before the stimulus): a wait that overshoots
        # its target catches up by one period instead of counting as late, so ``stats.late`` keeps the
        # meaning it had in the poll-free FIFO soak.
        if not waited and now - self._deadline >= self._drain_period:
            self.stats.late += 1
            self._deadline = now
        self._deadline += self._drain_period
        resets_before = self.stats.fifo_resets
        try:
            self._drain_fifo()
        except OSError as exc:
            self.stats.read_errors += 1
            if self.event_log:
                self._log_event("read_error", error=str(exc))
            self._consecutive_errors += 1
            self._bank = None  # force a bank re-select on the next attempt
            # A failed transfer may have popped part of a frame: the FIFO content can no longer be trusted.
            try:
                self._fifo_resync("read_error")
            except OSError:
                pass  # retried implicitly: the next drain sees a misaligned count or an overflow
            if self._consecutive_errors >= self.config.max_consecutive_errors:
                raise SensorError(
                    f"ICM-20948: {self._consecutive_errors} consecutive FIFO read errors: {exc}"
                ) from exc
            return True
        if self._pending or self._raw_pending:
            self._consecutive_errors = 0
        elif self.stats.fifo_resets > resets_before:
            # An overflow / misaligned resync that produced no sample counts toward the same limit as a
            # read error: if the frame layout never lines up (e.g. the chip's FIFO frame is not the
            # assumed 12 bytes) the driver must fail loudly instead of resetting forever.
            self._consecutive_errors += 1
            if self._consecutive_errors >= self.config.max_consecutive_errors:
                raise SensorError(
                    f"ICM-20948: {self._consecutive_errors} consecutive FIFO drains without a sample "
                    f"(last FIFO reset: {self._gap_reason})"
                )
        self._fifo_stimulus_step()  # register writes only here: after a drain, never inside one
        return True

    # ------------------------------------------------------------------ FIFO mode + self-test stimulus
    def _stimulus_edge(self) -> Optional[float]:
        """Next scheduled self-test edge (square edge, pulse end, auto-off) still to be evaluated, or None."""
        if self.stimulus is None or self._st_eval_t == -math.inf:
            return None  # nothing evaluated yet: the control starts "off"
        edge = self.stimulus.next_change(self._st_eval_t)
        if edge is None or edge <= self._st_eval_t:  # already evaluated: never spin on a stale edge
            return None
        return edge

    def _fifo_stimulus_step(self) -> None:
        """Evaluate the stimulus control and, if needed, switch the self-test bits; FIFO mode only.

        Called between drains (after a drain, or at a scheduled edge), so the bank switch of set_self_test never
        interleaves with a FIFO_COUNT/FIFO_R_W sequence; the FIFO itself is not touched (no reset needed, the
        chip keeps queuing frames in bank 2). The time the bits took their new state is recorded and each frame
        is labelled by its own timestamp (_stimulus_label_at), so the ``stimulus`` meta and the run log's
        stimulus records stay aligned with the samples even though frames are drained in bursts. Timestamps
        are reconstructed (see _drain_fifo), so a frame within about half a period of the switch can carry the
        neighbouring state. A failed write counts as a read error; the bits then count as possibly on
        (``_st_applied``) and the write is retried at the next step."""
        if self.stimulus is None:
            return
        now = self._clock()
        self._st_eval_t = now
        want = self.stimulus.active(now)
        t_mark = now
        if want != self._st_applied or self._st_retry:
            try:
                self.set_self_test(*(self._st_masks if want else (0, 0)))
                self._st_retry = False
            except OSError as exc:
                self._st_retry = True  # bits in an unknown state: write again at the next step
                self.stats.read_errors += 1
                self._consecutive_errors += 1
                self._bank = None  # force a bank re-select before the next FIFO access
                if self._consecutive_errors >= self.config.max_consecutive_errors:
                    raise SensorError(
                        f"ICM-20948: {self._consecutive_errors} consecutive errors (self-test write): {exc}"
                    ) from exc
            t_mark = self._clock()  # frames before the last bit was written keep the previous state
        label = self.stimulus.spec.label()
        last = self._st_marks[-1] if self._st_marks else None
        if last is None or last[1] != self._st_applied or last[2] != label:
            self._st_marks.append((t_mark, self._st_applied, label))

    def _stimulus_label_at(self, t: float) -> Tuple[bool, str]:
        """Self-test state and command label in force at sample time ``t`` (non-decreasing across calls)."""
        marks = self._st_marks
        while len(marks) > 1 and marks[1][0] <= t:
            marks.popleft()
        return marks[0][1], marks[0][2]

    def _log_event(self, kind: str, **ctx) -> None:
        """ADR-0027 diagnostics: record one FIFO event (reset / read error / start-up flush) with its context
        (FIFO count and INT_STATUS_2 of the last drain, time since the previous count read) and print it to stderr.
        Only called when ``event_log`` is on, except for ``rate_fault`` (always logged: a sensor fault that never
        occurs at the nominal rate); reads the clock once and touches no register."""
        now = self._clock()
        ev: Dict[str, object] = {"t": round(now, 6), "kind": kind}
        ev.update(ctx)
        ev.setdefault("fifo_count", self._last_count)
        ev.setdefault("status", self._last_status)
        if self._prev_drain_t is not None:
            ev.setdefault("since_prev_drain_ms", round(1000.0 * (now - self._prev_drain_t), 3))
        ev["fifo_resets"] = self.stats.fifo_resets
        ev["read_errors"] = self.stats.read_errors
        self.fifo_events.append(ev)
        print("[tiny-aero] FIFO event: " + json.dumps(ev, sort_keys=True), file=sys.stderr, flush=True)

    def _fifo_resync(self, reason: str, **ctx) -> None:
        """Reset the FIFO and restart the timestamp anchor. The next sample is labelled with ``reason`` and is
        timestamped from the host clock again, so the loss shows up as a real gap to the validator."""
        self._gap_reason = reason
        self._t_anchor = None
        self._partial_cycles = 0
        if reason == "rate_fault":
            self._rate_clear()  # the next rate window is new evidence, not the frames that tripped this fault
        self._rate_seg_t = None  # stays None (next drain not counted) if the reset fails
        self._last_frame_clock = self._clock()
        self.stats.fifo_resets += 1
        if self.event_log:
            self._log_event("fifo_reset", reason=reason, **ctx)
        t_r = self._clock()  # before the reset: the frames of the next drain came after it (rate never overstated)
        self.reset_fifo()
        self._rate_seg_t = t_r

    def _drain_fifo(self) -> None:
        """One drain cycle: overflow check, count, read every complete frame, timestamp, queue the samples.

        Timestamps: frame ``i`` gets ``t_anchor + (i - i_anchor) * period`` (nominal ODR, running index, so
        no per-sample rounding accumulates). Each drain compares the newest frame's predicted time with the
        host clock (the newest frame was written on average half a period before the count was read) and
        slews the anchor by a bounded fraction of the error (FIFO_SLEW_GAIN, at most FIFO_MAX_RATE_ERROR of
        the burst length), so a chip ODR off nominal by up to that rate is tracked without steps. An error
        above FIFO_REANCHOR_PERIODS re-anchors to the clock (meta ``timestamp_reanchor``); a timeline more than
        FIFO_REANCHOR_PERIODS ahead of the clock is pulled back by FIFO_REANCHOR_STEP periods per drain (same
        meta, keeps monotonic order); both count in stats.timestamp_reanchors. After a FIFO reset
        the first burst is always anchored to the clock and the frames lost in between go to stats.dropped; if the
        timeline was more than FIFO_REANCHOR_PERIODS ahead of the clock it steps back once (meta
        ``timestamp_backstep`` = seconds) and the loss is estimated from the clock instead of the timeline.

        A backwards step breaks monotonic order on purpose: consumers that drop samples at or behind their last
        timestamp (StreamWindower, csv replay) silently drop the overlapping frames. So every frame of every burst
        up to and including the first burst that passes the newest timestamp before the step is flagged invalid
        (meta ``backstep_overlap``): the frames a consumer does accept at the seam make the windows across the step
        invalid instead of stitching two time bases together without a visible gap.

        Rate plausibility: the frames delivered over the last FIFO_RATE_WINDOW_S of host time must not exceed
        FIFO_RATE_FAULT_RATIO x ODR, and the timeline must not lead the clock by more than the lead limit; outside a
        quarantine, also not FIFO_RATE_FAST_RATIO x ODR over the last FIFO_RATE_FAST_WINDOW_S. The rate windows
        continue across FIFO resets (each drain counts its frames over the host time since the previous drain or
        since just before the reset; see _RateWindow), so overflow resets every few hundred ms - which also step a
        leading timeline back - cannot hide a persistent excess. A violation is a sensor fault
        (``stats.rate_faults``, FIFO event ``rate_fault``): every frame of the burst is flagged invalid (meta
        ``rate_fault``), the rate windows are emptied, the FIFO is reset (reason ``rate_fault``) and re-anchored to
        the clock, and every frame stays flagged invalid (meta ``rate_suspect``) during a quarantine: until a clean
        rate window, or until FIFO_RATE_QUARANTINE_MAX_S of host time without a fault or a backwards step. In
        quarantine a timeline ahead of the clock steps back at once (meta ``timestamp_backstep``).
        FIFO_RATE_FAULT_LIMIT faults in a row without a clean rate window raise SensorError, and so do
        FIFO_LEAD_FAULT_LIMIT lead faults within FIFO_LEAD_FAULT_HORIZON_S (a chip a few per cent too fast passes
        the rate window but keeps tripping the lead check). Nominal-rate data never trips it. Not covered: frames
        delivered before the first detection are not invalidated afterwards, and an excess too short to build the
        lead limit or fill the short window (about 0.5 s of 2x) is not detected at all.
        A FIFO count above FIFO_SIZE before the first sample goes through the start-up flush."""
        p = self._period
        if self._bank != 0:
            self.select_bank(0)
        fast = self.config.fifo_fast
        if fast:
            status, count, t_a, t_b = self._fast_status_count()
        else:
            status = self.read_register(REG_INT_STATUS_2)
            t_a = self._clock()
            count = self.read_fifo_count()
            t_b = self._clock()
        # event context, kept with the event log off too (the rate_fault event is always logged); no sample uses it
        since = None if self._prev_drain_t is None else round(1000.0 * (t_b - self._prev_drain_t), 3)
        self._last_count, self._last_status, self._prev_drain_t = count, status, t_b
        self._drain_since = since
        if status & FIFO_OVERFLOW_BITS or count >= FIFO_SIZE or count % FIFO_FRAME_LEN:
            self._evt_since = since
        startup = self._last_t is None and self.startup_flushes == 0
        if count > FIFO_SIZE and not startup:
            raise OSError(f"implausible FIFO count {count} (> {FIFO_SIZE} bytes)")
        if status & FIFO_OVERFLOW_BITS or count >= FIFO_SIZE:
            if startup:
                # Also a count above FIFO_SIZE here (2026-12-16 O1: 564 / 672 bytes ~0.34 s before the first
                # sample): nothing has been delivered, so it is a start-up flush, not a read error.
                # The consumer's first read came later than the FIFO depth after open() (37 ms at 1125 Hz): no
                # sample has been delivered yet, so nothing is lost from the stream. Flush once, without counting a
                # FIFO reset; the first sample carries meta "fifo_startup_flush" and the count stays visible in
                # ``startup_flushes``. A second overflow before the first sample is a normal reset.
                self.startup_flushes += 1
                self._startup_flag = True
                if self.event_log:
                    self._log_event("startup_flush", since_prev_drain_ms=self._evt_since)
                self._t_anchor = None
                self._partial_cycles = 0
                self._rate_clear()
                self._last_frame_clock = self._clock()
                self.reset_fifo()
                return
            if self.event_log:
                self._fifo_resync("overflow", since_prev_drain_ms=self._evt_since)
            else:
                self._fifo_resync("overflow")
            return
        if count % FIFO_FRAME_LEN:
            # Normally a frame being written at the moment of the count read: leave it for the next cycle
            # rather than reading a frame boundary we are not sure of. If it persists, the byte stream has
            # lost its frame alignment (e.g. an interrupted transfer): reset instead of decoding garbage.
            self._partial_cycles += 1
            if self._partial_cycles >= FIFO_PARTIAL_LIMIT:
                if self.event_log:
                    self._fifo_resync("misaligned", since_prev_drain_ms=self._evt_since)
                else:
                    self._fifo_resync("misaligned")
            return
        self._partial_cycles = 0
        n = count // FIFO_FRAME_LEN
        if n == 0:
            if t_b - self._last_frame_clock > max(FIFO_STALL_S, 4 * self._drain_period):
                self._last_frame_clock = t_b
                raise OSError("ICM-20948 FIFO is not filling")
            return
        if fast:
            data = self._fast_read_frames(n)
            frames = None
            temp_c = self._temp_c
        else:
            frames = self.read_fifo_frames(n)
            temp_c = raw_temp_to_celsius(struct.unpack(">h", self.read_registers(REG_TEMP_OUT_H, 2))[0])
            data = None
        self._last_frame_clock = t_b

        target = t_b - 0.5 * p  # expected time of the newest frame
        i_last = self._fifo_index + n - 1
        meta0: Dict[str, object] = {}
        fault: Optional[Dict[str, object]] = None
        if self._t_anchor is None:
            t_first = target - (n - 1) * p
            if self._last_t is not None:
                if self._last_t + p - t_first > FIFO_REANCHOR_PERIODS * p and self._last_target is not None:
                    # The timeline was ahead of the clock (e.g. a rate fault): re-anchor to the clock with one
                    # backwards step instead of keeping the lead; frames lost are estimated from the clock time
                    # of the newest delivered frame, not from its (ahead) timestamp.
                    meta0["timestamp_backstep"] = round(self._last_t + p - t_first, 6)
                    lost = max(0, int(round((t_first - self._last_target) / p)) - 1)
                    self._mark_backstep(t_b)
                else:
                    t_first = max(t_first, self._last_t + p)
                    lost = max(0, int(round((t_first - self._last_t) / p)) - 1)
                self.stats.dropped += lost
                meta0["fifo_lost"] = lost
            if self._gap_reason is not None:
                meta0["fifo_reset"] = self._gap_reason
            self._gap_reason = None
            if self._startup_flag:
                meta0["fifo_startup_flush"] = True
                self._startup_flag = False
            self._t_anchor, self._i_anchor = t_first, self._fifo_index
        elif t_b - t_a <= p:  # skip the clock comparison when the count read itself was delayed
            err = target - (self._t_anchor + (i_last - self._i_anchor) * p)
            if -err > self._rate_lead_limit:
                fault = {"cause": "lead", "lead_s": round(-err, 6)}
            if err > FIFO_REANCHOR_PERIODS * p:
                self._t_anchor, self._i_anchor = target - (n - 1) * p, self._fifo_index
                meta0["timestamp_reanchor"] = True
                self.stats.timestamp_reanchors += 1
            elif err < -FIFO_REANCHOR_PERIODS * p:
                # Timeline ahead of the clock (chip faster than nominal by more than FIFO_MAX_RATE_ERROR): it
                # cannot step back without breaking monotonic order, so pull it back by up to half a period
                # per drain. The first frame of this burst then follows the previous one after >= 0.5 period;
                # the newest timestamp stays within about FIFO_REANCHOR_PERIODS of the clock.
                if self._rate_quarantine:
                    # After a rate fault the bursts are flagged invalid anyway: step back to the clock at once
                    # instead of the slow pull-back (which would leave the timeline ahead for seconds).
                    meta0["timestamp_backstep"] = round(-err, 6)
                    self._t_anchor, self._i_anchor = target - (n - 1) * p, self._fifo_index
                    self._mark_backstep(t_b)
                else:
                    self._t_anchor += max(err, -FIFO_REANCHOR_STEP * p)
                meta0["timestamp_reanchor"] = True
                self.stats.timestamp_reanchors += 1
            else:
                bound = min(FIFO_MAX_RATE_ERROR * n, 0.5) * p
                self._t_anchor += max(-bound, min(bound, FIFO_SLEW_GAIN * err))
        self._last_target = target

        # frame-rate plausibility over sliding windows of host time that continue across FIFO resets (see
        # _RateWindow; without resets the long window is the frame count between its oldest and newest drain)
        if self._rate_seg_t is not None:
            dt = t_b - self._rate_seg_t
            odr = self.config.odr_hz
            rate = self._rate_win.push(dt, n)
            fast_rate = self._rate_fast.push(dt, n)
            if rate is not None:
                if rate > FIFO_RATE_FAULT_RATIO * odr:
                    if fault is None:
                        fault = {"cause": "rate"}
                    fault["rate_hz"] = round(rate, 3)
                elif fault is None:
                    self._rate_streak = 0  # a clean rate window: the fault (if any) is over
                    self._rate_quarantine = False
            if fault is None and fast_rate is not None and not self._rate_quarantine and fast_rate > FIFO_RATE_FAST_RATIO * odr:
                fault = {"cause": "rate", "rate_hz": round(fast_rate, 3), "window_s": self._rate_fast.span_min}
        self._rate_seg_t = t_b
        if fault is None and self._rate_quarantine and t_b - self._rate_evidence_t >= FIFO_RATE_QUARANTINE_MAX_S:
            # no fault and no backwards step for FIFO_RATE_QUARANTINE_MAX_S although no clean rate window came
            # (only if nearly every drain starts a new reset segment): the quarantine ends (the streak does not)
            self._rate_quarantine = False
        # markers for every frame of this burst (see the docstring); empty for a normal burst
        meta_all: Dict[str, object] = {}
        if fault is not None:
            meta_all["rate_fault"] = fault["cause"]
        elif self._rate_quarantine:
            meta_all["rate_suspect"] = True
        if self._backstep_until is not None:
            meta_all["backstep_overlap"] = True
            if self._t_anchor + (i_last - self._i_anchor) * p > self._backstep_until:
                self._backstep_until = None  # this burst passes the old timeline: the overlap ends here

        if self.raw_bursts:
            if data is None:
                assert frames is not None
                data = b"".join(frames)
            labels = None
            if self.stimulus is not None:  # labelled here, at drain time, exactly as the per-frame path does
                labels = [self._stimulus_label_at(self._t_anchor + (self._fifo_index + k - self._i_anchor) * p)
                          for k in range(n)]
            self._raw_pending.append(RawBurst(data, n, self._t_anchor, self._i_anchor, self._fifo_index, p,
                                              meta0, temp_c, labels, meta_all))
            self._last_t = self._t_anchor + (self._fifo_index + n - 1 - self._i_anchor) * p
            self._fifo_index += n
            if fault is not None:
                self._rate_fault(fault, n)
            return
        if frames is None:
            assert data is not None
            frames = [data[i:i + FIFO_FRAME_LEN] for i in range(0, len(data), FIFO_FRAME_LEN)]
        for k, frame in enumerate(frames):
            i = self._fifo_index + k
            t = self._t_anchor + (i - self._i_anchor) * p
            raw = parse_fifo_frame(frame)
            si, _ = self.convert((*raw, 0))
            meta: Dict[str, object] = {"temp_c": temp_c}
            if meta_all:
                meta.update(meta_all)
            if k == 0:
                meta.update(meta0)
            dead = frame == b"\xff" * FIFO_FRAME_LEN or frame == b"\x00" * FIFO_FRAME_LEN
            if self.stimulus is not None:
                on, label = self._stimulus_label_at(t)
                meta["stimulus"] = 1 if on else 0
                meta["stimulus_mode"] = label
            valid = self._validity(raw, dead, meta)
            self._pending.append(SensorSample(
                t_mono=t, source=self.source_id, seq=self._take_seq(),
                ax=si[0], ay=si[1], az=si[2], gx=si[3], gy=si[4], gz=si[5], valid=valid, meta=meta,
            ))
            self._last_t = t
        self._fifo_index += n
        if fault is not None:
            self._rate_fault(fault, n)

    def _rate_clear(self) -> None:
        """Empty the rate windows; the next drain is not counted."""
        self._rate_win.clear()
        self._rate_fast.clear()
        self._rate_seg_t = None

    def _mark_backstep(self, t_b: float) -> None:
        """A backwards time step: frames up to the old newest timestamp (and the burst that passes it) get the
        ``backstep_overlap`` marker; in quarantine it is also evidence that the excess rate persists."""
        if self._last_t is not None:
            self._backstep_until = max(self._last_t, self._backstep_until or -math.inf)
        if self._rate_quarantine:
            self._rate_evidence_t = t_b

    def _rate_fault(self, fault: Dict[str, object], n: int) -> None:
        """Implausible FIFO frame rate (see _drain_fifo): count it, always log a FIFO event (with the FIFO count,
        status and time since the previous count read of this drain), then reset the FIFO and re-anchor to the
        clock at the next drain. Fatal (SensorError, like persistent read errors): FIFO_RATE_FAULT_LIMIT faults in
        a row without a clean rate window in between, or FIFO_LEAD_FAULT_LIMIT lead faults within
        FIFO_LEAD_FAULT_HORIZON_S."""
        now = self._clock()
        self.stats.rate_faults += 1
        self._rate_streak += 1
        self._rate_quarantine = True
        self._rate_evidence_t = now
        leads = self._lead_fault_ts
        if fault.get("cause") == "lead":
            leads.append(now)
        while leads and now - leads[0] > FIFO_LEAD_FAULT_HORIZON_S:
            leads.popleft()
        lead = round(self._last_t - now, 6) if self._last_t is not None else None
        self._log_event("rate_fault", nominal_hz=round(self.config.odr_hz, 3), burst_frames=n, timeline_lead_s=lead,
                        streak=self._rate_streak, lead_faults_in_horizon=len(leads), fifo_count=self._last_count,
                        status=self._last_status, since_prev_drain_ms=self._drain_since, **fault)
        if self._rate_streak >= FIFO_RATE_FAULT_LIMIT:
            raise SensorError(
                f"ICM-20948: {self._rate_streak} FIFO rate faults in a row ({fault}): the chip delivers frames "
                f"faster than its configured ODR ({self.config.odr_hz:.1f} Hz)"
            )
        if len(leads) >= FIFO_LEAD_FAULT_LIMIT:
            raise SensorError(
                f"ICM-20948: {len(leads)} FIFO lead faults within {FIFO_LEAD_FAULT_HORIZON_S:.0f} s ({fault}): the "
                f"chip delivers frames persistently faster than its configured ODR ({self.config.odr_hz:.1f} Hz)"
            )
        try:
            self._fifo_resync("rate_fault")
        except OSError as exc:
            # the FIFO reset itself failed: the reason stays rate_fault (no second resync, fifo_resets counted once);
            # the next drain anchors to the clock again and sees a misaligned count or an overflow if needed
            self.stats.read_errors += 1
            self._bank = None
            if self.event_log:
                self._log_event("read_error", error=str(exc))

    # ------------------------------------------------------------------ ADR-0027 fast drain I/O
    _TX_STATUS = bytes([REG_INT_STATUS_2 | READ_FLAG, 0])
    _TX_COUNT = bytes([REG_FIFO_COUNTH | READ_FLAG, 0, 0])
    _TX_TEMP = bytes([REG_TEMP_OUT_H | READ_FLAG, 0, 0])

    def _fast_status_count(self) -> Tuple[int, int, float, float]:
        """INT_STATUS_2 + FIFO_COUNTH/L (+ TEMP_OUT when ``temp_interval_s`` has passed) in one multi-transfer
        call. Returns (status, count, t_a, t_b): host clock just before and just after the call."""
        want_temp = self._temp_c is None or self._clock() - self._temp_t >= self.config.temp_interval_s
        txs = (self._TX_STATUS, self._TX_COUNT, self._TX_TEMP) if want_temp else (self._TX_STATUS, self._TX_COUNT)
        t_a = self._clock()
        rx = self._bus().xfer_multi(txs)
        t_b = self._clock()
        if len(rx) != len(txs) or any(len(r) != len(t) for r, t in zip(rx, txs)):
            raise OSError("short SPI transfer in the fast drain")
        if want_temp:
            self._temp_c = raw_temp_to_celsius(struct.unpack(">h", rx[2][1:3])[0])
            self._temp_t = t_b
        return rx[0][1], fifo_count_from_bytes(rx[1][1], rx[1][2]), t_a, t_b

    def _fast_read_frames(self, n_frames: int) -> bytes:
        """Pop ``n_frames`` frames as one bytes object (transfers of at most ``fifo_max_burst_frames`` frames)."""
        cache = self._tx_frames
        out = []
        left = n_frames
        while left > 0:
            k = min(left, self.config.fifo_max_burst_frames)
            tx = cache.get(k)
            if tx is None:
                tx = cache[k] = bytes([REG_FIFO_R_W | READ_FLAG]) + bytes(k * FIFO_FRAME_LEN)
            rx = self._bus().xfer_multi((tx,))[0]
            if len(rx) != len(tx):
                raise OSError(f"short SPI transfer: expected {len(tx)} bytes, got {len(rx)}")
            out.append(rx[1:])
            left -= k
        return out[0] if len(out) == 1 else b"".join(out)
