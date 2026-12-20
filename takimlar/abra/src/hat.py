"""Kamera, TIDL çıkarımı, DWA, çizim ve video kaydını ayrı iş parçacıklarında yürütür.

Planlayıcı her model çıktısı için karar üretir. Çizim en güncel kararı kullanır.
Kayıt zamanlaması geçen süreye göre ayarlanır.
"""
from __future__ import annotations

import ctypes
import fcntl
import http.client
import json
import math
import os
import queue
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

# Kamera kare gondermezse OpenCV V4L2 read() varsayilan 10 sn bekliyor (select timeout): 2 sn'ye indir,
# donan kamera daha cabuk fark edilip yeniden acilsin. Ilk VideoCapture'dan once ayarlanmali.
os.environ.setdefault("OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT", "2")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from gemstone_karar import EgimFiltresi
from model_kart import read_board_sensors, read_cpu_stat


# ------------------------------------------------------------------ yardimci yapilar
class Slot:
    """Tek kareli son-gelen kuyrugu (gecikme birikmez, her zaman en yeni veri islenir)."""

    def __init__(self):
        self.v = None
        self.seq = 0
        self.cond = threading.Condition()

    def put(self, val):
        with self.cond:
            self.v = val
            self.seq += 1
            self.cond.notify_all()

    def get(self, last_seq: int, timeout: float = 0.5):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq, timeout=timeout)
            if self.seq == last_seq:
                return None, last_seq
            return self.v, self.seq


class FpsOlcer:
    def __init__(self, alfa: float = 0.15):
        self.alfa = alfa
        self.deger = 0.0
        self.sayac = 0
        self._son: float | None = None

    def tik(self, now: float | None = None) -> float:
        now = time.monotonic() if now is None else now
        if self._son is not None:
            anlik = 1.0 / max(now - self._son, 1e-3)
            self.deger = anlik if self.sayac < 2 else (1.0 - self.alfa) * self.deger + self.alfa * anlik
        self._son = now
        self.sayac += 1
        return self.deger


# ------------------------------------------------------------------ IMU
def panel_imu_oku(zaman: float, port: int = 8090) -> dict | None:
    """gemstone-panel servisinden kareye en yakin kalibreli IMU ornegini alir (SPI cakismasi yok)."""
    bag = http.client.HTTPConnection("127.0.0.1", port, timeout=0.05)
    try:
        bag.request("GET", f"/api/karar-imu?t={zaman:.9f}")
        resp = bag.getresponse()
        if resp.status == 200:
            data = json.loads(resp.read(2048))
            if isinstance(data, dict) and math.isfinite(data.get("egim", float("nan"))):
                return data
    except (OSError, http.client.HTTPException, ValueError):
        return None
    finally:
        bag.close()
    return None


SPI_IOC_WR_MODE = 0x40016B01
SPI_IOC_MESSAGE_1 = 0x40206B00
ACCEL_OLCEK = 9.80665 / 16384.0
GYRO_OLCEK = (math.pi / 180.0) / 131.0


class DogrudanImu:
    """gemstone-panel kapaliyken /dev/spidev0.3 ICM-20948 okuyucu (sensors.py ile ayni eksenler)."""

    def __init__(self, dev: str = "/dev/spidev0.3", cfg_path: Path | None = None):
        self.dev = dev
        cfg = {}
        if cfg_path and cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cfg = {}
        self.flip = bool(cfg.get("flip", True))
        bias_dps = cfg.get("gyro_bias", [0.0, 0.0, 0.0])
        self.bias_rad = [math.radians(float(x)) for x in bias_dps]

        self.fd = os.open(dev, os.O_RDWR)
        fcntl.ioctl(self.fd, SPI_IOC_WR_MODE, struct.pack("B", 3))
        self._bank(0)
        who = self._read(0x00, 1)[0]
        if who != 0xEA:
            os.close(self.fd)
            raise RuntimeError(f"ICM-20948 WHO_AM_I=0x{who:02X}")
        self._w(0x06, 0x01)
        time.sleep(0.05)
        self._w(0x07, 0x00)
        self._w(0x03, 0x10)
        self._bank(2)
        self._w(0x01, (3 << 3) | 1)  # gyro +-250 dps, DLPF ~51 Hz
        self._w(0x14, (3 << 3) | 1)  # accel +-2g, DLPF ~50 Hz
        self._bank(0)
        time.sleep(0.03)

        self._lock = threading.Lock()
        self._t = np.zeros(150, np.float64)     # dairesel tampon: zaman damgalari
        self._ornekler: list[dict | None] = [None] * 150
        self._i = 0
        self._n = 0
        self._filtre = EgimFiltresi()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="imu")
        self._thread.start()

    def _xfer(self, data):
        tx = ctypes.create_string_buffer(bytes(data), len(data))
        rx = ctypes.create_string_buffer(len(data))
        tr = struct.pack("QQIIHBBBBBB", ctypes.addressof(tx), ctypes.addressof(rx), len(data), 1_000_000, 0, 8, 0, 0, 0, 0, 0)
        fcntl.ioctl(self.fd, SPI_IOC_MESSAGE_1, tr)
        return rx.raw

    def _read(self, reg: int, n: int = 1) -> bytes:
        return self._xfer([0x80 | reg] + [0] * n)[1:]

    def _w(self, reg: int, val: int):
        self._xfer([reg & 0x7F, val & 0xFF])
        time.sleep(0.002)

    def _bank(self, b: int):
        self._xfer([0x7F, (b & 3) << 4])
        time.sleep(0.001)

    def _run(self):
        while not self._stop.is_set():
            try:
                raw = self._read(0x2D, 12)
                now = time.monotonic()
                ax, ay, az, gx, gy, gz = struct.unpack(">hhhhhh", raw)
                acc = [ax * ACCEL_OLCEK, ay * ACCEL_OLCEK, az * ACCEL_OLCEK]
                gyr = [gx * GYRO_OLCEK, gy * GYRO_OLCEK, gz * GYRO_OLCEK]
                if self.flip:
                    acc = [acc[0], -acc[1], -acc[2]]
                    gyr = [gyr[0], -gyr[1], -gyr[2]]
                gyr = [gyr[i] - self.bias_rad[i] for i in range(3)]
                egim = self._filtre.guncelle(acc[0], acc[1], acc[2], -gyr[1], now)
                ornek = {
                    "t": now,
                    "egim": round(egim, 2),
                    "ivme": [round(v, 3) for v in acc],
                    "jiro": [round(v, 4) for v in gyr],
                }
                with self._lock:
                    self._t[self._i] = now
                    self._ornekler[self._i] = ornek
                    self._i = (self._i + 1) % len(self._t)
                    self._n = min(self._n + 1, len(self._t))
            except OSError:
                time.sleep(0.05)
            time.sleep(0.01)

    def esle(self, t_kare: float) -> dict | None:
        with self._lock:
            if self._n == 0:
                return None
            ts = self._t[: self._n] if self._n < len(self._t) else self._t
            j = int(np.abs(ts - t_kare).argmin())
            veri = self._ornekler[j]
        fark = abs(veri["t"] - t_kare)
        if fark > 0.10:
            return None
        return dict(veri, fark_ms=round(fark * 1000.0, 1))

    def kapat(self):
        self._stop.set()
        self._thread.join(timeout=0.5)
        try:
            os.close(self.fd)
        except OSError:
            pass


class ImuKaynagi:
    """Panel API aciksa onu, kapaliysa dogrudan SPI'yi, ikisi de yoksa hicbirini kullanmaz."""

    def __init__(self, spi_dev: str = "/dev/spidev0.3",
                 cfg_path: Path = Path("/home/gemstone/.config/gemstone-panel/imu.json"),
                 spi_dene: bool = True):
        self.dogrudan: DogrudanImu | None = None
        self.ad = "yok"
        if panel_imu_oku(time.monotonic()) is not None:
            self.ad = "panel_api"
        elif spi_dene:
            try:
                self.dogrudan = DogrudanImu(spi_dev, cfg_path)
                self.ad = "dogrudan_spi"
                time.sleep(0.15)
            except Exception as e:  # noqa: BLE001 - SPI yoksa IMU'suz devam
                self.ad = f"yok ({e})"

    @property
    def var(self) -> bool:
        return self.ad in ("panel_api", "dogrudan_spi")

    def esle(self, t_kare: float) -> dict | None:
        if self.dogrudan is not None:
            return self.dogrudan.esle(t_kare)
        if self.ad == "panel_api":
            return panel_imu_oku(t_kare)
        return None

    def kapat(self):
        if self.dogrudan is not None:
            self.dogrudan.kapat()


# ------------------------------------------------------------------ kart LED'i
class KartLed:
    """Kartta /sys/class/leds altinda kullanici LED'i varsa kayit durumunu gosterir."""

    def __init__(self):
        self.path: Path | None = None
        for p in sorted(Path("/sys/class/leds").glob("*")):
            if (p / "brightness").is_file():
                self.path = p
                break
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _set(self, on: bool):
        if self.path is None:
            return
        try:
            trig = self.path / "trigger"
            if trig.is_file():
                trig.write_text("none")
            mb = self.path / "max_brightness"
            val = mb.read_text().strip() if mb.is_file() else "1"
            (self.path / "brightness").write_text(val if on else "0")
        except OSError:
            pass

    def yanip_son(self, aralik: float = 0.2):
        if self.path is None:
            return
        self._stop.clear()

        def _loop():
            st = True
            while not self._stop.is_set():
                self._set(st)
                st = not st
                self._stop.wait(aralik)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def sabit(self, on: bool = True):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        self._set(on)


# ------------------------------------------------------------------ kamera
def kamera_bul(tercih: str = "/dev/video2", bekle_s: float = 30.0) -> str:
    """Arducam USB aygitinin boot sonrasinda gelmesini bekler."""
    son = time.monotonic() + bekle_s
    while True:
        adaylar = []
        for p in sorted(Path("/sys/class/video4linux").glob("video*")):
            try:
                nm = (p / "name").read_text().strip()
            except OSError:
                continue
            if "Arducam" in nm or "USB" in nm:
                adaylar.append("/dev/" + p.name)
        if tercih in adaylar:
            return tercih
        if adaylar:
            return adaylar[0]
        if Path(tercih).exists():
            return tercih
        if time.monotonic() >= son:
            raise RuntimeError(f"Kamera {bekle_s:.0f} sn icinde bulunamadi ({tercih})")
        time.sleep(1.0)


def usb_kamera_sifirla(dev: str) -> bool:
    """USB kamerayi fiziksel cikar-tak gibi sifirlar (sysfs authorized 0 -> 1). Root gerekir.

    Arducam USB3 hattinda 'uvcvideo ... Non-zero status (-71)' hatalarindan sonra kamera kare gondermeyi
    kesiyor ve kapatip acmak yetmiyor; bu sifirlama kamerayi geri getiriyor (kartta denendi, 17.12).
    """
    try:
        arayuz = (Path("/sys/class/video4linux") / Path(dev).name / "device").resolve()   # .../2-1.2/2-1.2:1.0
        yetki = arayuz.parent / "authorized"
        if not yetki.is_file():
            return False
        print(f"USB kamera sifirlaniyor: {arayuz.parent.name}", flush=True)
        yetki.write_text("0")
        time.sleep(1.0)
        yetki.write_text("1")
        time.sleep(2.0)                        # aygitin /dev'de yeniden olusmasi
        return True
    except OSError as e:
        print(f"UYARI: USB kamera sifirlanamadi: {e!r}", flush=True)
        return False


def kamera_ac(dev: str, w: int = 960, h: int = 600, fps: float = 30.0, usb_sifirla: bool = True):
    """Kamerayi acar ve ilk kareyi okur. Acilamazsa (usb_sifirla) USB aygitini sifirlayip bir kez daha dener."""
    cap, ilk = _kamera_ac_bir_kez(dev, w, h, fps)
    if cap is None and usb_sifirla and usb_kamera_sifirla(dev):
        try:
            dev = kamera_bul(dev, bekle_s=5.0)
        except RuntimeError:
            return None, None
        cap, ilk = _kamera_ac_bir_kez(dev, w, h, fps)
    return cap, ilk


def _kamera_ac_bir_kez(dev: str, w: int, h: int, fps: float):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)     # surucu destekliyorsa eski kare birikmesin
    ok, ilk = cap.read()
    if not cap.isOpened() or not ok:
        cap.release()
        return None, None
    return cap, ilk


# ------------------------------------------------------------------ HDMI ekran
def hdmi_cozunurluk(varsayilan: tuple[int, int] = (1920, 1080)) -> tuple[int, int]:
    """Bagli HDMI monitorun tercih edilen cozunurlugu (/sys/class/drm/card*-HDMI-*/modes ilk satiri)."""
    for d in sorted(Path("/sys/class/drm").glob("card*-HDMI-*")):
        try:
            if (d / "status").read_text().strip() != "connected":
                continue
            ilk = (d / "modes").read_text().split()[0]          # ornek: "1920x1080"
            w, h = ilk.split("x")
            return int(w), int(h.rstrip("i"))
        except (OSError, IndexError, ValueError):
            continue
    return varsayilan


class HdmiEkran:
    """Cizilen kareleri X/masaustu olmadan dogrudan HDMI monitore basar (Minimal imaj icin).

    gst-launch-1.0: fdsrc (stdin) -> rawvideoparse (BGR) -> kmssink (tidss). kmssink BGR'yi donusumsuz
    kabul eder ve kareyi ekran boyutuna donanimda (DSS) olcekler: CPU maliyeti yalnizca boruya yazmaktir.
    Ayri thread'de calisir, her zaman en yeni kareyi gosterir (cizim thread'i beklemez, gecikme birikmez).
    Ekran acilamazsa ya da gst kapanirsa yalnizca uyari basar; ana hat (karar/kayit) hic etkilenmez.
    Root gerekir (DRM master). Ekrani baska program (weston/X) tutuyorsa acilamaz.
    """

    def __init__(self, ekran: tuple[int, int] | None = None):
        self.ekran = ekran or hdmi_cozunurluk()
        self.slot = Slot()
        self.proc = None
        self.boyut = None                     # ilk karenin (w, h); sonraki kareler bu boyuta getirilir
        self.gosterilen = 0
        self.dur = threading.Event()
        self.th = threading.Thread(target=self._run, name="hdmi", daemon=True)
        self.th.start()

    def _ac(self, w: int, h: int):
        import shutil
        import subprocess
        gst = shutil.which("gst-launch-1.0")
        if gst is None:
            raise RuntimeError("gst-launch-1.0 bulunamadi (apt install gstreamer1.0-tools)")
        ew, eh = self.ekran
        olcek = min(ew / w, eh / h)           # en-boy oranini koru, ortala (kenarlar siyah)
        rw, rh = int(w * olcek) & ~1, int(h * olcek) & ~1
        rx, ry = (ew - rw) // 2, (eh - rh) // 2
        komut = [gst, "-q", "fdsrc", "fd=0", "!",
                 "rawvideoparse", f"width={w}", f"height={h}", "format=bgr", "framerate=30/1", "!",
                 "kmssink", "driver-name=tidss", "sync=false", f"render-rectangle=<{rx},{ry},{rw},{rh}>"]
        self.proc = subprocess.Popen(komut, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        print(f"HDMI ekran    : {w}x{h} -> {ew}x{eh} monitor ({rw}x{rh}, donanim olcekleme)", flush=True)

    def goster(self, kare: np.ndarray):
        if not self.dur.is_set():
            self.slot.put(kare)

    def _run(self):
        seq = 0
        try:
            while not self.dur.is_set():
                kare, seq = self.slot.get(seq, timeout=0.5)
                if kare is None:
                    continue
                if self.boyut is None:
                    self.boyut = (kare.shape[1], kare.shape[0])
                    self._ac(*self.boyut)
                if (kare.shape[1], kare.shape[0]) != self.boyut:
                    kare = cv2.resize(kare, self.boyut)
                if self.proc.poll() is not None:
                    raise RuntimeError(f"gst-launch kapandi: {self.proc.stderr.read().decode(errors='replace').strip()}")
                self.proc.stdin.write(np.ascontiguousarray(kare).data)
                self.gosterilen += 1
        except Exception as e:  # noqa: BLE001  ekran hatasi hatti durdurmamali
            print(f"UYARI: HDMI ekran kapatildi: {e!r}", flush=True)
            self.dur.set()

    def kapat(self):
        self.dur.set()
        self.th.join(timeout=2.0)
        if self.proc is not None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=3.0)
            except Exception:  # noqa: BLE001
                self.proc.kill()


# ------------------------------------------------------------------ video kaydi
def _gst_h264_hatti(yol: Path, fps: float) -> str:
    # AM67A/J722S donanim kodlayicisi (Wave5, v4l2h264enc). Kartta DENENMEDI: acilmazsa mp4v'ye dusulur.
    return (f"appsrc ! videoconvert ! video/x-raw,format=NV12 ! v4l2h264enc ! h264parse ! "
            f"mp4mux ! filesink location={yol}")


class MjpgAvi:
    """Hazir JPEG baytlarini MJPG AVI dosyasina yazar (OpenCV VideoWriter'siz).

    Neden: kartta VideoWriter (mp4v/MJPG) 960x600 bir kareyi ~100+ ms'de kodluyordu ve tekrar kareleri de
    bastan kodluyordu. cv2.imencode (libjpeg-turbo, NEON) birkac kat hizli; tekrar kare ayni baytlarin
    yeniden yazilmasidir (kodlama yok).
    Guc kesilmesine karsi: basliktaki boyut/kare sayisi her `guncelle_her` karede bir duzeltilir; idx1 dizini
    kapatirken yazilir. Dizinsiz (yarim kalmis) dosyayi ffmpeg/OpenCV/VLC sirayla okuyabilir.
    """

    def __init__(self, yol: Path, fps: float, boyut: tuple[int, int], guncelle_her: int = 8):
        self.yol = Path(yol)
        self.w, self.h = int(boyut[0]), int(boyut[1])
        self.fps = float(fps)
        self.guncelle_her = guncelle_her
        self.f = open(self.yol, "wb")
        self.n = 0
        self.idx: list[tuple[int, int]] = []
        self.max_boyut = 0
        self._basliklar()

    def _basliklar(self):
        W, H = self.w, self.h
        olcek, oran = 1000, int(round(self.fps * 1000))
        avih = struct.pack("<14I", int(round(1e6 / self.fps)), 0, 0, 0x10, 0, 0, 1, 0, W, H, 0, 0, 0, 0)
        strh = struct.pack("<4s4sIHHIIIIIIII4h", b"vids", b"MJPG", 0, 0, 0, 0, olcek, oran, 0, 0, 0,
                           0xFFFFFFFF, 0, 0, 0, W, H)
        strf = struct.pack("<IiiHH4sIiiII", 40, W, H, 1, 24, b"MJPG", W * H * 3, 0, 0, 0, 0)
        strl = b"strl" + b"strh" + struct.pack("<I", len(strh)) + strh + b"strf" + struct.pack("<I", len(strf)) + strf
        hdrl = b"hdrl" + b"avih" + struct.pack("<I", len(avih)) + avih + b"LIST" + struct.pack("<I", len(strl)) + strl
        f = self.f
        f.write(b"RIFF" + struct.pack("<I", 0) + b"AVI ")
        f.write(b"LIST" + struct.pack("<I", len(hdrl)))
        bas = f.tell()
        f.write(hdrl)
        self._toplam_kare_pos = bas + 4 + 8 + 16          # avih.dwTotalFrames
        strh_veri = bas + 4 + 8 + len(avih) + 8 + 4 + 8   # strh verisinin basi
        self._uzunluk_pos = strh_veri + 32                # strh.dwLength
        self._tampon_pos = strh_veri + 36                 # strh.dwSuggestedBufferSize
        f.write(b"LIST")
        self._movi_boyut_pos = f.tell()
        f.write(struct.pack("<I", 0) + b"movi")
        self._movi_pos = self._movi_boyut_pos + 4         # idx1 ofsetleri 'movi' etiketine gore
        self._guncelle()

    def _yama(self, pos: int, deger: int):
        self.f.seek(pos)
        self.f.write(struct.pack("<I", deger & 0xFFFFFFFF))

    def _guncelle(self, son: int | None = None):
        f = self.f
        son = f.tell() if son is None else son
        self._yama(4, son - 8)
        self._yama(self._movi_boyut_pos, son - self._movi_boyut_pos - 4)
        self._yama(self._toplam_kare_pos, self.n)
        self._yama(self._uzunluk_pos, self.n)
        self._yama(self._tampon_pos, self.max_boyut + 8)
        f.seek(son)

    def yaz(self, jpeg: bytes, adet: int = 1):
        f = self.f
        boyut = len(jpeg)
        dolgu = b"\0" if boyut & 1 else b""
        bas = struct.pack("<4sI", b"00dc", boyut)
        for _ in range(adet):
            self.idx.append((f.tell() - self._movi_pos, boyut))
            f.write(bas)
            f.write(jpeg)
            if dolgu:
                f.write(dolgu)
            self.n += 1
            if self.n % self.guncelle_her == 0:
                self.max_boyut = max(self.max_boyut, boyut)
                self._guncelle()
        self.max_boyut = max(self.max_boyut, boyut)

    def kapat(self):
        f = self.f
        if f.closed:
            return
        movi_son = f.tell()
        f.write(b"idx1" + struct.pack("<I", 16 * len(self.idx)))
        f.write(b"".join(struct.pack("<4sIII", b"00dc", 0x10, o, b) for o, b in self.idx))
        son = f.tell()
        self._yama(4, son - 8)
        self._yama(self._movi_boyut_pos, movi_son - self._movi_boyut_pos - 4)
        self._yama(self._toplam_kare_pos, self.n)
        self._yama(self._uzunluk_pos, self.n)
        self._yama(self._tampon_pos, self.max_boyut + 8)
        f.close()


class VideoKaydedici:
    """Kareleri arka plan thread'inde kodlar; duvar saatine gore yazar (oynatma = gercek sure).

    Cizim yavas kalirsa eksik zaman dilimleri son kare tekrarlanarak doldurulur; hizliysa fazla kareler
    atlanir. Kuyruk doluysa en eski kare atilir; cizim/plan hatti asla beklemez.

    kodlayici="mjpg" (otonom varsayilani): her kare bir kez cv2.imencode ile JPEG'e cevrilir, MjpgAvi yazar;
    tekrar kareler kodlanmaz. "mp4v"/"h264": OpenCV VideoWriter (tekrarlar da kodlanir, kartta yavas).

    ham_yol verilirse ayni thread, her karenin modele giren ham kamera karesini de MJPG AVI'ye yazar.
    Iki dosyada da ayni kareler tekrarlanir veya atlanir, zamanlama korunur.
    """

    def __init__(self, yol: Path, fps: float, boyut: tuple[int, int], kodlayici: str = "mp4v",
                 max_tekrar: int | None = None, ham_yol: Path | None = None,
                 ham_boyut: tuple[int, int] | None = None, ham_kalite: int = 92, kalite: int = 88):
        self.yol = yol
        self.fps = float(fps)
        self.boyut = boyut
        self.max_tekrar = max_tekrar or max(1, int(round(self.fps)))
        self.kodlayici = kodlayici
        self.kalite = kalite
        self.ham_kalite = ham_kalite
        self.writer = None      # OpenCV VideoWriter (mp4v/h264)
        self.avi = None         # MjpgAvi (mjpg)
        if kodlayici == "h264":
            w = cv2.VideoWriter(_gst_h264_hatti(yol, self.fps), cv2.CAP_GSTREAMER, 0, self.fps, boyut, True)
            if w.isOpened():
                self.writer = w
            else:
                print("UYARI: GStreamer donanim H.264 kodlayici acilamadi, mp4v kullaniliyor.", flush=True)
                self.kodlayici = "mp4v"
        if self.kodlayici == "mjpg":
            self.avi = MjpgAvi(yol, self.fps, boyut)
        elif self.writer is None:
            self.writer = cv2.VideoWriter(str(yol), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, boyut)
            if not self.writer.isOpened():
                raise RuntimeError(f"VideoWriter acilamadi: {yol}")
        self.ham_yol = ham_yol
        self.ham_boyut = ham_boyut or boyut
        self.ham_avi = MjpgAvi(ham_yol, self.fps, self.ham_boyut) if ham_yol is not None else None

        self.kuyruk: queue.Queue = queue.Queue(maxsize=3)
        self.yazilan = 0          # dosyaya yazilan kare (tekrarlar dahil)
        self.benzersiz = 0        # farkli kare sayisi
        self.tekrar = 0
        self.atlanan = 0
        self.kodlama_ms: list[float] = []   # benzersiz kare basina (kodlama + tekrarlar dahil yazma)
        self._t0: float | None = None
        self._thread = threading.Thread(target=self._run, daemon=True, name="video")
        self._thread.start()

    def ekle(self, kare: np.ndarray, t: float, ham: np.ndarray | None = None):
        """ham: ayni ana ait islenmemis kamera karesi (ham_yol verildiyse). Degistirilmeden saklanir."""
        item = (kare, t, ham)
        try:
            self.kuyruk.put_nowait(item)
        except queue.Full:
            try:
                self.kuyruk.get_nowait()
                self.atlanan += 1
            except queue.Empty:
                pass
            try:
                self.kuyruk.put_nowait(item)
            except queue.Full:
                self.atlanan += 1

    @staticmethod
    def _jpeg(img: np.ndarray, kalite: int) -> bytes:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(kalite)])
        if not ok:
            raise RuntimeError("JPEG kodlanamadi")
        return buf.tobytes()

    def _run(self):
        while True:
            item = self.kuyruk.get()
            if item is None:
                break
            kare, t, ham = item
            if self._t0 is None:
                self._t0 = t
            hedef = int((t - self._t0) * self.fps) + 1   # bu kareyle birlikte olmasi gereken kare sayisi
            n = hedef - self.yazilan
            if n <= 0:
                self.atlanan += 1
                continue
            n = min(n, self.max_tekrar)
            t0 = time.perf_counter()
            if self.ham_avi is not None:
                if ham is None:
                    ham = np.zeros((self.ham_boyut[1], self.ham_boyut[0], 3), np.uint8)
                elif (ham.shape[1], ham.shape[0]) != self.ham_boyut:
                    ham = cv2.resize(ham, self.ham_boyut, interpolation=cv2.INTER_AREA)
                self.ham_avi.yaz(self._jpeg(ham, self.ham_kalite), n)
            if self.avi is not None:
                self.avi.yaz(self._jpeg(kare, self.kalite), n)
            else:
                for _ in range(n):
                    self.writer.write(kare)
            self.kodlama_ms.append((time.perf_counter() - t0) * 1000.0)
            self.yazilan += n
            self.tekrar += n - 1
            self.benzersiz += 1

    def kapat(self):
        self.kuyruk.put(None)
        self._thread.join(timeout=20.0)
        if self.writer is not None:
            self.writer.release()
        if self.avi is not None:
            self.avi.kapat()
        if self.ham_avi is not None:
            self.ham_avi.kapat()


# ------------------------------------------------------------------ hat
@dataclass
class PlanSonucu:
    no: int
    bgr: np.ndarray
    small: np.ndarray
    cls: np.ndarray
    depth: np.ndarray
    t_kare: float
    pre_ms: float
    model_ms: float
    karar: object
    imu: dict | None
    egim: float
    yaw_rate: float
    hedef_yon: float
    dt: float
    hw: dict
    fps: dict = field(default_factory=dict)


class Hat:
    """4 asamali paralel hat. Geri cagirmalar:
       plan_sonrasi(ps)          -> plan thread'inde, her karar icin (CSV vb. hafif isler)
       ciz(ps) -> np.ndarray     -> cizim thread'inde, en yeni karar icin pano
       cizim_sonrasi(pano, ps)   -> cizim thread'inde (video kuyruguna ekleme, JPEG vb.)
    """

    def __init__(self, cap, ilk_kare, model, planlayici, imu: ImuKaynagi,
                 plan_sonrasi: Callable[[PlanSonucu], None] | None = None,
                 ciz: Callable[[PlanSonucu], np.ndarray] | None = None,
                 cizim_sonrasi: Callable[[np.ndarray, PlanSonucu], None] | None = None,
                 kamera_dev: str | None = None, kamera_fps: float = 30.0):
        self.cap = cap
        self.ilk_kare = ilk_kare
        self.kamera_dev = kamera_dev          # verilirse kamera donunca/koparsa yeniden acilir
        self.kamera_fps = kamera_fps
        self.kamera_yeniden_acma = 0
        self.model = model
        self.planlayici = planlayici
        self.imu = imu
        self.plan_sonrasi = plan_sonrasi
        self.ciz = ciz
        self.cizim_sonrasi = cizim_sonrasi

        self.stop_ev = threading.Event()
        self.cam_slot, self.inf_slot, self.plan_slot = Slot(), Slot(), Slot()
        self.fps = {"kamera": FpsOlcer(), "cikarim": FpsOlcer(), "plan": FpsOlcer(), "cizim": FpsOlcer()}
        self.hedef_yon = 0.0
        self.harita_sifirla = False
        self.cizim_ms: list[float] = []
        self.son_plan: PlanSonucu | None = None
        self.hata: BaseException | None = None
        self._threads: list[threading.Thread] = []
        prev = read_cpu_stat()
        time.sleep(0.05)
        self.hw, self._prev_cpu = read_board_sensors(prev)
        self._son_hw = time.monotonic()

    def fps_ozet(self) -> dict:
        return {k: round(v.deger, 2) for k, v in self.fps.items()}

    # --- asamalar
    def _koruma(self, hedef):
        def sar():
            try:
                hedef()
            except BaseException as e:  # noqa: BLE001 - thread hatasi ana thread'e iletilir
                self.hata = e
                self.stop_ev.set()
                raise
        return sar

    def _kamera(self):
        self.cam_slot.put((self.ilk_kare, time.monotonic()))
        while not self.stop_ev.is_set():
            ok, bgr = self.cap.read()
            if not ok:
                # V4L2: kare gelmezse read() ~10 sn bekleyip (select timeout) False doner, aygit koptuysa hemen.
                # Eskiden burada sonsuza kadar tekrar okunuyordu ve goruntu donuk kaliyordu.
                if self.kamera_dev is not None:
                    self._kamera_yeniden_ac()
                else:
                    time.sleep(0.03)
                continue
            now = time.monotonic()
            self.fps["kamera"].tik(now)
            self.cam_slot.put((bgr, now))

    def _kamera_yeniden_ac(self):
        """Donan/kopan USB kamerayi kapatip yeniden acar (aygit adi degismis olabilir: kamera_bul)."""
        self.kamera_yeniden_acma += 1
        print(f"UYARI: kamera kare gondermiyor, yeniden aciliyor (#{self.kamera_yeniden_acma})...", flush=True)
        try:
            self.cap.release()
        except Exception:  # noqa: BLE001
            pass
        h, w = self.ilk_kare.shape[:2]
        while not self.stop_ev.is_set():
            try:
                dev = kamera_bul(self.kamera_dev, bekle_s=0.0)
            except RuntimeError:
                time.sleep(1.0)
                continue
            cap, ilk = kamera_ac(dev, w, h, self.kamera_fps)
            if cap is not None:
                self.cap = cap
                self.cam_slot.put((ilk, time.monotonic()))
                print(f"Kamera yeniden acildi: {dev}", flush=True)
                return
            time.sleep(1.0)

    def _cikarim(self):
        seen = 0
        while not self.stop_ev.is_set():
            item, seen = self.cam_slot.get(seen, timeout=0.5)
            if item is None:
                continue
            bgr, t_kare = item
            small, cls, depth, pre_ms, model_ms = self.model.infer(bgr)
            self.fps["cikarim"].tik()
            self.inf_slot.put((bgr, small, cls, depth, t_kare, pre_ms, model_ms))

    def _plan(self):
        seen = 0
        son_t = None
        no = 0
        while not self.stop_ev.is_set():
            item, seen = self.inf_slot.get(seen, timeout=0.5)
            if item is None:
                continue
            bgr, small, cls, depth, t_kare, pre_ms, model_ms = item
            if self.harita_sifirla:
                self.harita_sifirla = False
                self.planlayici.sifirla()

            imu = self.imu.esle(t_kare)
            egim = float(imu["egim"]) if imu else 0.0
            yaw_rate = float(imu["jiro"][2]) if imu and len(imu.get("jiro", [])) >= 3 else 0.0

            now = time.monotonic()
            dt = min(max(now - son_t, 0.02), 0.5) if son_t is not None else 0.12
            son_t = now
            hedef_yon = self.hedef_yon
            karar = self.planlayici.planla(cls, depth, egim=egim, hedef_yon=hedef_yon, yaw_rate=yaw_rate, dt=dt)
            self.fps["plan"].tik(now)

            if now - self._son_hw >= 0.8:
                self.hw, self._prev_cpu = read_board_sensors(self._prev_cpu)
                self._son_hw = now

            no += 1
            ps = PlanSonucu(no, bgr, small, cls, depth, t_kare, pre_ms, model_ms, karar, imu, egim,
                            yaw_rate, hedef_yon, dt, self.hw, self.fps_ozet())
            self.son_plan = ps
            if self.plan_sonrasi is not None:
                self.plan_sonrasi(ps)
            self.plan_slot.put(ps)

    def _cizim(self):
        seen = 0
        while not self.stop_ev.is_set():
            ps, seen = self.plan_slot.get(seen, timeout=0.5)
            if ps is None or self.ciz is None:
                continue
            t0 = time.perf_counter()
            pano = self.ciz(ps)
            self.cizim_ms.append((time.perf_counter() - t0) * 1000.0)
            if len(self.cizim_ms) > 5000:
                del self.cizim_ms[:2500]
            self.fps["cizim"].tik()
            if self.cizim_sonrasi is not None and pano is not None:
                self.cizim_sonrasi(pano, ps)

    def baslat(self):
        for ad, fn in (("kamera", self._kamera), ("cikarim", self._cikarim),
                       ("plan", self._plan), ("cizim", self._cizim)):
            t = threading.Thread(target=self._koruma(fn), daemon=True, name=ad)
            t.start()
            self._threads.append(t)

    def durdur(self):
        self.stop_ev.set()
        for t in self._threads:
            t.join(timeout=3.0)
        try:
            self.cap.release()                # yeniden acildiysa cagiranin elindeki eski cap degil
        except Exception:  # noqa: BLE001
            pass
