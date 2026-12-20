"""T3-GEM-O1 donanım okuyucuları (Mikrofon + ICM-20948 IMU).

Tamamen Python standart kütüphanesi + NumPy kullanır; harici `smbus2`, `spidev`
veya `pyaudio` paketlerine ihtiyaç duymaz.
"""

from __future__ import annotations

import ctypes
import glob
import os
import shutil
import struct
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Deque, List, Optional, Tuple

import numpy as np

from src.imu_onuc import DEFAULT_FS, HPF_CUTOFF_HZ, compute_magnitude, highpass_filter
from src.ses_onuc import INSAN_ALT_SINIFLARI, SR, wav_oku_16k

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_SENARYOLAR: Tuple[str, ...] = (
    "otomatik_dongu",
    "cift_dogrulama",
    "sadece_ses",
    "sadece_imu",
    "gurultu",
    "hareketli",
)


def _aktif_senaryo(senaryo: str, t_sn: float) -> str:
    if senaryo != "otomatik_dongu":
        return senaryo
    faz = float(t_sn) % 24.0
    if faz < 4.0:
        return "gurultu"
    if faz < 9.0:
        return "sadece_ses"
    if faz < 14.0:
        return "sadece_imu"
    if faz < 20.0:
        return "cift_dogrulama"
    return "hareketli"

try:
    import fcntl
except ImportError:  # Windows geliştirme ortamı
    fcntl = None  # type: ignore[assignment]


class MikrofonAkisi:
    """GStreamer ALSA mikrofon akışını arka planda okuyan 3 saniyelik kayan tampon."""

    def __init__(
        self,
        backend: str = "auto",
        alsa_device: str = "hw:1,0",
        sr: int = SR,
        chunk_sec: float = 0.05,
        buffer_sec: float = 3.0,
        senaryo: str = "otomatik_dongu",
    ) -> None:
        self.sr = int(sr)
        self.buffer_sec = max(1.0, float(buffer_sec))
        self._buffer_len = max(self.sr, int(round(self.sr * self.buffer_sec)))
        self.alsa_device = alsa_device
        self.chunk_samples = max(160, int(round(self.sr * chunk_sec)))
        self.chunk_bytes = self.chunk_samples * 2
        self.requested_backend = backend
        self.backend = "simulate"
        self.uyari: Optional[str] = None
        self.senaryo = senaryo if senaryo in SIM_SENARYOLAR else "otomatik_dongu"

        self._tampon = np.zeros(self._buffer_len, dtype=np.float32)
        self._rms_gecmis: Deque[float] = deque([0.0] * 48, maxlen=48)
        self._son_ts: float = time.monotonic()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._sim_step = 0
        self._sim_t0 = time.monotonic()
        self._sim_rng = np.random.default_rng(17)
        self._sim_insan_klip: List[np.ndarray] = []
        self._sim_bg_klip: List[np.ndarray] = []
        self._sim_insan_idx = 0
        self._sim_bg_idx = 0
        self._sim_klipleri_yukle()

    def senaryo_ayarla(self, senaryo: str) -> None:
        if senaryo in SIM_SENARYOLAR:
            with self._lock:
                self.senaryo = senaryo
                self._sim_t0 = time.monotonic()

    def _sim_klipleri_yukle(self) -> None:
        ses_kok = PROJECT_ROOT / "test-seti" / "ses"
        if not ses_kok.is_dir():
            return
        try:
            for alt in sorted(ses_kok.iterdir()):
                if not alt.is_dir():
                    continue
                wavs = sorted(alt.glob("*.wav"))[:2]
                for wp in wavs:
                    arr = wav_oku_16k(wp)
                    if arr.size < self.chunk_samples:
                        continue
                    if alt.name in INSAN_ALT_SINIFLARI:
                        self._sim_insan_klip.append(arr)
                    else:
                        self._sim_bg_klip.append(arr)
        except Exception:
            # Simülasyon veri yüklemesi başarısız olursa sentetik yedeğe düş
            self._sim_insan_klip.clear()
            self._sim_bg_klip.clear()

    @staticmethod
    def _gst_yolu() -> Optional[str]:
        if Path("/usr/local/bin/gst-launch-1.0").exists():
            return "/usr/local/bin/gst-launch-1.0"
        return shutil.which("gst-launch-1.0")

    def baslat(self) -> None:
        if self.requested_backend == "simulate":
            self.backend = "simulate"
        else:
            gst = self._gst_yolu()
            if gst is not None and os.name == "posix":
                cmd = [
                    gst,
                    "-q",
                    "alsasrc",
                    f"device={self.alsa_device}",
                    "buffer-time=60000",
                    "latency-time=20000",
                    "!",
                    "audio/x-raw,format=S16LE,channels=2,rate=48000",
                    "!",
                    "audioconvert",
                    "!",
                    "audioresample",
                    "!",
                    f"audio/x-raw,format=S16LE,channels=1,rate={self.sr}",
                    "!",
                    "fdsink",
                    "fd=1",
                    "sync=false",
                ]
                try:
                    self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
                    ilk = self._tam_oku(self._proc.stdout, self.chunk_bytes)
                    if ilk is not None:
                        self.backend = "gstreamer"
                        self._ekle_parca(np.frombuffer(ilk, dtype=np.int16).astype(np.float32) / 32768.0)
                    else:
                        err = self._proc.stderr.read().decode(errors="ignore").strip() if self._proc.stderr else ""
                        self._kapat_proc()
                        if self.requested_backend == "gstreamer":
                            raise RuntimeError(f"GStreamer mikrofon başlatılamadı ({self.alsa_device}): {err}")
                        self.uyari = f"Mikrofon açılamadı ({self.alsa_device}), ses simülasyon moduna geçildi."
                        self.backend = "simulate"
                except Exception as exc:
                    self._kapat_proc()
                    if self.requested_backend == "gstreamer":
                        raise
                    self.uyari = f"GStreamer hatası ({exc}), ses simülasyon moduna geçildi."
                    self.backend = "simulate"
            else:
                if self.requested_backend == "gstreamer":
                    raise RuntimeError("gst-launch-1.0 bulunamadı.")
                self.uyari = "GStreamer/POSIX yok; ses simülasyon modunda çalışıyor."
                self.backend = "simulate"

        self._stop.clear()
        self._thread = threading.Thread(target=self._okuma_dongusu, daemon=True)
        self._thread.start()

    def _tam_oku(self, pipe: Optional[object], n_byte: int) -> Optional[bytes]:
        if pipe is None:
            return None
        veri = bytearray()
        while len(veri) < n_byte and not self._stop.is_set():
            parca = pipe.read(n_byte - len(veri))  # type: ignore[attr-defined]
            if not parca:
                return None
            veri.extend(parca)
        return bytes(veri) if len(veri) == n_byte else None

    def _ekle_parca(self, yeni: np.ndarray) -> None:
        n = len(yeni)
        rms = float(np.sqrt(np.mean(yeni * yeni))) if n > 0 else 0.0
        simdi = time.monotonic()
        with self._lock:
            if n >= self._buffer_len:
                self._tampon[:] = yeni[-self._buffer_len :]
            else:
                self._tampon[:-n] = self._tampon[n:]
                self._tampon[-n:] = yeni
            self._rms_gecmis.append(rms)
            self._son_ts = simdi

    def _klip_dilimi_al(self, klipler: List[np.ndarray], idx_ad: str, n: int) -> Optional[np.ndarray]:
        if not klipler:
            return None
        toplam = int(sum(len(k) for k in klipler))
        if toplam <= 0:
            return None
        pos = int(getattr(self, idx_ad))
        out = np.empty(n, dtype=np.float32)
        yazilan = 0
        while yazilan < n:
            offset = pos % toplam
            for k in klipler:
                if offset < len(k):
                    al = min(n - yazilan, len(k) - offset)
                    out[yazilan : yazilan + al] = k[offset : offset + al]
                    yazilan += al
                    pos += al
                    break
                offset -= len(k)
        setattr(self, idx_ad, pos % toplam)
        return out

    def _sim_parca(self) -> np.ndarray:
        n = self.chunk_samples
        t = (np.arange(n, dtype=np.float32) + self._sim_step) / float(self.sr)
        self._sim_step += n
        with self._lock:
            sen = self.senaryo
            t_rel = time.monotonic() - self._sim_t0
        aktif = _aktif_senaryo(sen, t_rel)

        if aktif in ("cift_dogrulama", "sadece_ses"):
            gercek = self._klip_dilimi_al(self._sim_insan_klip, "_sim_insan_idx", n)
            if gercek is not None:
                return np.clip(gercek * 1.15, -1.0, 1.0).astype(np.float32)
            # Sentetik insan vokal formant yedeği (yardım çağrısı benzeri harmonikler)
            sig = self._sim_rng.normal(0.0, 0.005, size=n).astype(np.float32)
            env = 0.65 + 0.35 * np.sin(2.0 * np.pi * 2.2 * t)
            f0 = 210.0 + 35.0 * np.sin(2.0 * np.pi * 1.4 * t)
            sig += env * (
                0.14 * np.sin(2.0 * np.pi * f0 * t)
                + 0.11 * np.sin(2.0 * np.pi * 2.6 * f0 * t)
                + 0.07 * np.sin(2.0 * np.pi * 4.5 * f0 * t)
            )
            return np.clip(sig, -1.0, 1.0).astype(np.float32)

        if aktif == "gurultu":
            gercek = self._klip_dilimi_al(self._sim_bg_klip, "_sim_bg_idx", n)
            if gercek is not None:
                return np.clip(gercek * 0.45, -1.0, 1.0).astype(np.float32)
            return np.clip(self._sim_rng.normal(0.0, 0.004, size=n), -1.0, 1.0).astype(np.float32)

        # sadece_imu veya hareketli: yalnızca düşük ortam taban gürültüsü
        return np.clip(self._sim_rng.normal(0.0, 0.003, size=n), -1.0, 1.0).astype(np.float32)

    def _okuma_dongusu(self) -> None:
        dt = self.chunk_samples / float(self.sr)
        while not self._stop.is_set():
            if self.backend == "gstreamer" and self._proc is not None:
                ham = self._tam_oku(self._proc.stdout, self.chunk_bytes)
                if ham is None:
                    break
                yeni = np.frombuffer(ham, dtype=np.int16).astype(np.float32) / 32768.0
                self._ekle_parca(yeni)
            else:
                t0 = time.perf_counter()
                self._ekle_parca(self._sim_parca())
                kalan = dt - (time.perf_counter() - t0)
                if kalan > 0:
                    time.sleep(kalan)

    def snapshot_zamanli(self) -> Tuple[np.ndarray, List[float], float]:
        with self._lock:
            return self._tampon.copy(), list(self._rms_gecmis), float(self._son_ts)

    def snapshot(self) -> Tuple[np.ndarray, List[float]]:
        tampon, rms, _ = self.snapshot_zamanli()
        return tampon, rms

    def _kapat_proc(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=1.5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def durdur(self) -> None:
        self._stop.set()
        self._kapat_proc()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)


class _SpiIcm20948:
    """Saf Python `fcntl.ioctl` tabanlı Linux `/dev/spidev*` ICM-20948 sürücüsü."""

    SPI_IOC_WR_MODE = 0x40016B01
    SPI_IOC_WR_BITS_PER_WORD = 0x40016B03
    SPI_IOC_WR_MAX_SPEED_HZ = 0x40046B04
    SPI_IOC_MESSAGE_1 = 0x40206B00  # sizeof(spi_ioc_transfer) == 32 (64-bit Linux)

    def __init__(self, dev_path: str, fs: int = DEFAULT_FS, speed_hz: int = 4_000_000) -> None:
        if fcntl is None:
            raise RuntimeError("SPI yalnızca Linux'ta desteklenir.")
        self.dev_path = dev_path
        self.fd = os.open(dev_path, os.O_RDWR)
        try:
            fcntl.ioctl(self.fd, self.SPI_IOC_WR_MODE, struct.pack("B", 0))
            fcntl.ioctl(self.fd, self.SPI_IOC_WR_BITS_PER_WORD, struct.pack("B", 8))
            fcntl.ioctl(self.fd, self.SPI_IOC_WR_MAX_SPEED_HZ, struct.pack("I", speed_hz))
            who = self._read_reg(0x00)
            if who != 0xEA:
                raise RuntimeError(f"{dev_path} üzerinde ICM-20948 WHO_AM_I=0x{who:02X} (beklenen 0xEA)")
            self._configure(fs)
        except Exception:
            os.close(self.fd)
            raise

    def _xfer(self, tx_bytes: bytes) -> bytes:
        n = len(tx_bytes)
        tx_buf = ctypes.create_string_buffer(tx_bytes, n)
        rx_buf = ctypes.create_string_buffer(n)
        xfer = struct.pack(
            "=QQIIHBBBBBB",
            ctypes.addressof(tx_buf),
            ctypes.addressof(rx_buf),
            n,
            4_000_000,
            0,
            8,
            0,
            0,
            0,
            0,
            0,
        )
        fcntl.ioctl(self.fd, self.SPI_IOC_MESSAGE_1, xfer)
        return rx_buf.raw

    def _write_reg(self, reg: int, val: int) -> None:
        self._xfer(bytes([reg & 0x7F, val & 0xFF]))

    def _read_reg(self, reg: int) -> int:
        return self._xfer(bytes([reg | 0x80, 0x00]))[1]

    def _read_burst(self, start_reg: int, count: int) -> bytes:
        tx = bytes([start_reg | 0x80]) + bytes(count)
        return self._xfer(tx)[1:]

    def _configure(self, fs: int) -> None:
        # Bank 0: uyandır ve SPI-only modu etkinleştir (I2C arayüzünü kapat)
        self._write_reg(0x7F, 0x00)
        self._write_reg(0x06, 0x01)
        self._write_reg(0x03, 0x10)  # USER_CTRL: I2C_IF_DIS
        time.sleep(0.05)
        # Bank 2: ODR = 1125 / (1 + div), ±2g + DLPF açık
        self._write_reg(0x7F, 0x20)
        div = max(0, int(round(1125.0 / float(fs))) - 1)
        self._write_reg(0x10, (div >> 8) & 0x0F)
        self._write_reg(0x11, div & 0xFF)
        self._write_reg(0x14, 0x01)
        self._write_reg(0x00, max(0, min(255, div)))
        self._write_reg(0x01, 0x01)
        self._write_reg(0x7F, 0x00)
        time.sleep(0.03)
        # Sensör uyandırma sonrası ilk geçiş örneklerini at
        for _ in range(10):
            self.read_sample()
            time.sleep(0.002)

    def read_sample(self) -> Tuple[np.ndarray, np.ndarray]:
        raw = self._read_burst(0x2D, 12)
        vals = struct.unpack(">6h", raw)
        accel = np.array(vals[:3], dtype=np.float32) / 16384.0
        gyro = np.array(vals[3:6], dtype=np.float32) / 131.0
        return accel, gyro

    def close(self) -> None:
        try:
            os.close(self.fd)
        except OSError:
            pass


class _I2cIcm20948:
    """Saf Python `fcntl.ioctl` tabanlı Linux `/dev/i2c-*` ICM-20948 sürücüsü."""

    I2C_SLAVE = 0x0703

    def __init__(self, bus_path: str, addr: int, fs: int = DEFAULT_FS) -> None:
        if fcntl is None:
            raise RuntimeError("I2C yalnızca Linux'ta desteklenir.")
        self.dev_path = f"{bus_path}@0x{addr:02X}"
        self.fd = os.open(bus_path, os.O_RDWR)
        try:
            fcntl.ioctl(self.fd, self.I2C_SLAVE, addr)
            self._write_reg(0x7F, 0x00)
            who = self._read_burst(0x00, 1)[0]
            if who != 0xEA:
                raise RuntimeError(f"{self.dev_path} WHO_AM_I=0x{who:02X} (beklenen 0xEA)")
            self._write_reg(0x06, 0x01)
            time.sleep(0.01)
            self._write_reg(0x7F, 0x20)
            div = max(0, int(round(1125.0 / float(fs))) - 1)
            self._write_reg(0x10, (div >> 8) & 0x0F)
            self._write_reg(0x11, div & 0xFF)
            self._write_reg(0x14, 0x01)
            self._write_reg(0x7F, 0x00)
        except Exception:
            os.close(self.fd)
            raise

    def _write_reg(self, reg: int, val: int) -> None:
        os.write(self.fd, bytes([reg & 0xFF, val & 0xFF]))

    def _read_burst(self, reg: int, count: int) -> bytes:
        os.write(self.fd, bytes([reg & 0xFF]))
        return os.read(self.fd, count)

    def read_sample(self) -> Tuple[np.ndarray, np.ndarray]:
        raw = self._read_burst(0x2D, 12)
        vals = struct.unpack(">6h", raw)
        accel = np.array(vals[:3], dtype=np.float32) / 16384.0
        gyro = np.array(vals[3:6], dtype=np.float32) / 131.0
        return accel, gyro

    def close(self) -> None:
        try:
            os.close(self.fd)
        except OSError:
            pass


class ImuAkisi:
    """IIO / SPI / I2C / Simülasyon kaynaklarından 225 Hz ivme + jiroskop akışı sağlar."""

    def __init__(
        self,
        backend: str = "auto",
        fs: int = DEFAULT_FS,
        spi_dev: str = "",
        i2c_bus: int = -1,
        i2c_addr: int = 0x68,
        buffer_sec: float = 5.0,
        senaryo: str = "otomatik_dongu",
    ) -> None:
        self.fs = int(fs)
        self.requested_backend = backend
        self.spi_dev = spi_dev
        self.i2c_bus = int(i2c_bus)
        self.i2c_addr = int(i2c_addr)
        self.buf_len = int(round(self.fs * buffer_sec))
        self.backend = "simulate"
        self.cihaz_yolu = "simulate"
        self.uyari: Optional[str] = None
        self.gercek_fs: float = float(self.fs)
        self.senaryo = senaryo if senaryo in SIM_SENARYOLAR else "otomatik_dongu"

        self._accel_buf = np.zeros((self.buf_len, 3), dtype=np.float32)
        self._accel_buf[:, 2] = 1.0
        self._gyro_buf = np.zeros((self.buf_len, 3), dtype=np.float32)
        self._enerji_gecmis: Deque[float] = deque([0.0] * 48, maxlen=48)
        self._son_ts: float = time.monotonic()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._iio_dir: Optional[Path] = None
        self._iio_scale: float = 0.000061035
        self._iio_has_gyro: bool = False
        self._iio_gyro_scale: float = 1.0 / 131.0
        self._dev: Optional[object] = None
        self._sim_step = 0
        self._sim_t0 = time.monotonic()
        self._sim_rng = np.random.default_rng(7)
        self._sim_bg_accel: Optional[np.ndarray] = None
        self._sim_bg_idx = 0
        self._sim_klipleri_yukle()

    def senaryo_ayarla(self, senaryo: str) -> None:
        if senaryo in SIM_SENARYOLAR:
            with self._lock:
                self.senaryo = senaryo
                self._sim_t0 = time.monotonic()

    def _sim_klipleri_yukle(self) -> None:
        imu_kok = PROJECT_ROOT / "test-seti" / "imu"
        if not imu_kok.is_dir():
            return
        try:
            bg_list = sorted(imu_kok.glob("cwru_bg_*.npz"))[:1]
            if bg_list:
                with np.load(bg_list[0]) as d:
                    self._sim_bg_accel = np.asarray(d["accel"], dtype=np.float32)
        except Exception:
            self._sim_bg_accel = None

    def _dene_iio(self) -> bool:
        for dev in sorted(glob.glob("/sys/bus/iio/devices/iio:device*")):
            name_file = Path(dev) / "name"
            if name_file.exists() and "icm" in name_file.read_text(errors="ignore").lower():
                p = Path(dev)
                if not (p / "in_accel_x_raw").exists():
                    continue
                self._iio_dir = p
                scale_file = p / "in_accel_scale"
                if scale_file.exists():
                    # IIO m/s^2 ölçeğini g'ye çevir (1g = 9.80665 m/s^2)
                    self._iio_scale = float(scale_file.read_text().strip()) / 9.80665
                self._iio_has_gyro = (p / "in_anglvel_x_raw").exists()
                g_scale = p / "in_anglvel_scale"
                if g_scale.exists():
                    # rad/s -> deg/s
                    self._iio_gyro_scale = float(g_scale.read_text().strip()) * (180.0 / np.pi)
                self.backend = "iio"
                self.cihaz_yolu = dev
                return True
        return False

    def _dene_spi(self) -> bool:
        adaylar = [self.spi_dev] if self.spi_dev else []
        if not adaylar:
            tum = sorted(glob.glob("/dev/spidev*"))
            if "/dev/spidev0.3" in tum:
                adaylar = ["/dev/spidev0.3"] + [x for x in tum if x != "/dev/spidev0.3"]
            else:
                adaylar = tum
        for dev in adaylar:
            if not dev or not Path(dev).exists():
                continue
            try:
                self._dev = _SpiIcm20948(dev, fs=self.fs)
                self.backend = "spi"
                self.cihaz_yolu = dev
                return True
            except Exception:
                continue
        return False

    def _dene_i2c(self) -> bool:
        if self.i2c_bus >= 0:
            buslar = [f"/dev/i2c-{self.i2c_bus}"]
        else:
            buslar = sorted(glob.glob("/dev/i2c-*"))
        for bus in buslar:
            if not Path(bus).exists():
                continue
            for addr in (self.i2c_addr, 0x69 if self.i2c_addr == 0x68 else 0x68):
                try:
                    self._dev = _I2cIcm20948(bus, addr=addr, fs=self.fs)
                    self.backend = "i2c"
                    self.cihaz_yolu = f"{bus}@0x{addr:02X}"
                    return True
                except Exception:
                    continue
        return False

    def baslat(self) -> None:
        b = self.requested_backend
        if b == "simulate":
            self.backend = "simulate"
            self.cihaz_yolu = "simulate"
        elif b == "iio":
            if not self._dene_iio():
                raise RuntimeError("Linux IIO altında ICM-20948 bulunamadı.")
        elif b == "spi":
            if not self._dene_spi():
                raise RuntimeError("SPI (/dev/spidev*) üzerinde ICM-20948 bulunamadı.")
        elif b == "i2c":
            if not self._dene_i2c():
                raise RuntimeError("I2C (/dev/i2c-*) üzerinde ICM-20948 bulunamadı.")
        else:  # auto: IIO -> SPI -> I2C -> simulate
            if not (self._dene_iio() or self._dene_spi() or self._dene_i2c()):
                self.backend = "simulate"
                self.cihaz_yolu = "simulate"
                self.uyari = "Donanım ICM-20948 bulunamadı; IMU simülasyon moduna geçildi."

        self._stop.clear()
        self._thread = threading.Thread(target=self._okuma_dongusu, daemon=True)
        self._thread.start()

    def _tek_ornek_oku(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.backend == "iio" and self._iio_dir is not None:
            ax = float((self._iio_dir / "in_accel_x_raw").read_text()) * self._iio_scale
            ay = float((self._iio_dir / "in_accel_y_raw").read_text()) * self._iio_scale
            az = float((self._iio_dir / "in_accel_z_raw").read_text()) * self._iio_scale
            if self._iio_has_gyro:
                gx = float((self._iio_dir / "in_anglvel_x_raw").read_text()) * self._iio_gyro_scale
                gy = float((self._iio_dir / "in_anglvel_y_raw").read_text()) * self._iio_gyro_scale
                gz = float((self._iio_dir / "in_anglvel_z_raw").read_text()) * self._iio_gyro_scale
                gyro = np.array([gx, gy, gz], dtype=np.float32)
            else:
                gyro = np.zeros(3, dtype=np.float32)
            return np.array([ax, ay, az], dtype=np.float32), gyro

        if self.backend in ("spi", "i2c") and self._dev is not None:
            return self._dev.read_sample()  # type: ignore[attr-defined]

        t = self._sim_step / float(self.fs)
        self._sim_step += 1
        with self._lock:
            sen = self.senaryo
            t_rel = time.monotonic() - self._sim_t0
        aktif = _aktif_senaryo(sen, t_rel)

        if aktif == "hareketli":
            accel = self._sim_rng.normal(0.0, 0.035, size=3).astype(np.float32)
            accel[2] += 1.0 + 0.15 * float(np.sin(2.0 * np.pi * 1.5 * t))
            gyro = np.array(
                [
                    28.0 + float(self._sim_rng.normal(0.0, 3.0)),
                    -18.0 + float(self._sim_rng.normal(0.0, 2.5)),
                    12.0 + float(self._sim_rng.normal(0.0, 2.0)),
                ],
                dtype=np.float32,
            )
            return accel, gyro

        if aktif in ("cift_dogrulama", "sadece_imu"):
            accel = self._sim_rng.normal(0.0, 0.0025, size=3).astype(np.float32)
            accel[2] += 1.0
            phase = t % 0.5  # 2 Hz düzenli insan vuruşu
            if phase < 0.20:
                imp = 0.095 * np.exp(-phase * 24.0) * np.sin(2.0 * np.pi * 42.0 * phase)
                accel[2] += float(imp)
                accel[0] += float(0.42 * imp)
            gyro = self._sim_rng.normal(0.0, 0.18, size=3).astype(np.float32)
            return accel, gyro

        if self._sim_bg_accel is not None and len(self._sim_bg_accel) > 0:
            accel = self._sim_bg_accel[self._sim_bg_idx % len(self._sim_bg_accel)].copy()
            self._sim_bg_idx += 1
            # Arka plan gürültü seviyesini düşük tut
            accel = accel * 0.25
            accel[2] += 0.75
        else:
            accel = self._sim_rng.normal(0.0, 0.002, size=3).astype(np.float32)
            accel[2] += 1.0
        gyro = self._sim_rng.normal(0.0, 0.12, size=3).astype(np.float32)
        return accel, gyro

    def _okuma_dongusu(self) -> None:
        dt = 1.0 / float(self.fs)
        t_next = time.perf_counter()
        sayac = 0
        t_fs0 = time.perf_counter()
        paket_acc: List[np.ndarray] = []
        paket_gyr: List[np.ndarray] = []
        ilk_blok = True

        while not self._stop.is_set():
            a, g = self._tek_ornek_oku()
            paket_acc.append(a)
            paket_gyr.append(g)
            sayac += 1

            # ~10 Hz tampon güncelleme (kilit çekişmesini azaltır)
            if len(paket_acc) >= 22:
                acc_blk = np.stack(paket_acc, axis=0)
                gyr_blk = np.stack(paket_gyr, axis=0)
                paket_acc.clear()
                paket_gyr.clear()
                n = acc_blk.shape[0]
                with self._lock:
                    if ilk_blok:
                        # Kartın gerçek duruş açısındaki medyan yerçekimiyle tamponu doldur (basamak zıplamasını önler)
                        self._accel_buf[:] = np.median(acc_blk, axis=0).astype(np.float32)
                        self._gyro_buf[:] = 0.0
                        ilk_blok = False
                    self._accel_buf[:-n] = self._accel_buf[n:]
                    self._accel_buf[-n:] = acc_blk
                    self._gyro_buf[:-n] = self._gyro_buf[n:]
                    self._gyro_buf[-n:] = gyr_blk
                    # Son 0.25 sn hareketli enerji özeti
                    hp = highpass_filter(self._accel_buf[-int(0.5 * self.fs) :], fs=self.fs, cutoff=HPF_CUTOFF_HZ)
                    rms_g = float(np.sqrt(np.mean(compute_magnitude(hp[-n:]) ** 2)))
                    self._enerji_gecmis.append(rms_g)
                    self._son_ts = time.monotonic()

            if sayac >= self.fs:
                simdi = time.perf_counter()
                self.gercek_fs = sayac / max(simdi - t_fs0, 1e-6)
                sayac = 0
                t_fs0 = simdi

            t_next += dt
            rem = t_next - time.perf_counter()
            if rem > 0:
                time.sleep(rem)
            elif rem < -0.1:
                t_next = time.perf_counter()

    def snapshot_zamanli(self) -> Tuple[np.ndarray, np.ndarray, List[float], float]:
        with self._lock:
            return self._accel_buf.copy(), self._gyro_buf.copy(), list(self._enerji_gecmis), float(self._son_ts)

    def snapshot(self) -> Tuple[np.ndarray, np.ndarray, List[float]]:
        acc, gyr, enerji, _ = self.snapshot_zamanli()
        return acc, gyr, enerji

    def durdur(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._dev is not None and hasattr(self._dev, "close"):
            self._dev.close()  # type: ignore[attr-defined]
