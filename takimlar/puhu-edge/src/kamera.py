"""Linux V4L2 üzerinden USB kamera seçimi ve geçici pozlama ayarları."""
import fcntl
import struct
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import Lock
from time import monotonic

import cv2

# Linux videodev2.h ve v4l2-controls.h (aarch64 ve x86_64).
QUERYCAP = 0x80685600
G_CTRL, S_CTRL = 0xC008561B, 0xC008561C
CAPTURE, STREAMING = 0x00000001, 0x04000000
OUTPUT, M2M = 0x00002002, 0x0000C000
DEVICE_CAPS = 0x80000000
POZ_OTOMATIK, POZ, DEGISKEN_HIZ = 0x009A0901, 0x009A0902, 0x009A0903
KAZANC_OTOMATIK, KAZANC = 0x00980912, 0x00980913


def uygun(fd):
    bilgi = fcntl.ioctl(fd, QUERYCAP, bytes(104))
    surucu, _, veri_yolu, _, genel, aygit = struct.unpack_from("16s32s32sIII", bilgi)
    yetenek = aygit if genel & DEVICE_CAPS else genel
    usb = veri_yolu.startswith(b"usb") or surucu.rstrip(b"\0") == b"uvcvideo"
    return (usb and bool(yetenek & CAPTURE) and bool(yetenek & STREAMING)
            and not yetenek & (OUTPUT | M2M))


def denetim(fd, kod, deger=None):
    islem = G_CTRL if deger is None else S_CTRL
    veri = fcntl.ioctl(fd, islem, struct.pack("Ii", kod, deger or 0))
    return struct.unpack("Ii", veri)[1]


@contextmanager
def kilitle(fd, etkin, poz, kazanc):
    # Otomatik pozlama karanlıkta kare hızını düşürmesin.
    ayarlar = [(DEGISKEN_HIZ, 0)]
    # Otomatik kip değişince bazı sürücüler elle girilen değerleri sıfırlar.
    if etkin:
        ayarlar += [(POZ_OTOMATIK, 1), (KAZANC_OTOMATIK, 0), (POZ, poz), (KAZANC, kazanc)]
    onceki = {}
    for kod, _ in ayarlar:
        try:
            onceki[kod] = denetim(fd, kod)
        except OSError:
            pass
    eski = []
    try:
        for kod, deger in ayarlar:
            try:
                if kod not in onceki:
                    onceki[kod] = denetim(fd, kod)
                denetim(fd, kod, deger)
                eski.append((kod, onceki[kod]))
            except OSError:
                print(f"Kamera ayarı uygulanamadı: {kod:#x}")
        yield
    finally:
        for kod, once in reversed(eski):
            try:
                denetim(fd, kod, once)
            except OSError:
                print(f"Kamera ayarı geri yüklenemedi: {kod:#x}")


class Kontroller:
    """Okuma takılsa bile kapanışta ayarları ayrı tanıtıcıdan geri yükle."""
    def __init__(self):
        self.kilit = Lock()
        self.yigin = ExitStack()

    def uygula(self, yol, ayar, dur):
        with self.kilit:
            if not dur.is_set():
                fd = self.yigin.enter_context(yol.open("r+b", buffering=0))
                self.yigin.enter_context(kilitle(fd, ayar.low_light_lock, ayar.poz, ayar.kazanc))

    def geri_al(self):
        with self.kilit:
            self.yigin.close()


def ayarla(kamera, bicim, ayar):
    kod = cv2.VideoWriter_fourcc(*bicim)
    for alan, deger in [(cv2.CAP_PROP_FOURCC, kod), (cv2.CAP_PROP_FRAME_WIDTH, ayar.genislik),
                        (cv2.CAP_PROP_FRAME_HEIGHT, ayar.yukseklik), (cv2.CAP_PROP_FPS, ayar.fps),
                        (cv2.CAP_PROP_BUFFERSIZE, 2)]:
        kamera.set(alan, deger)
    w = kamera.get(cv2.CAP_PROP_FRAME_WIDTH)
    h = kamera.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = kamera.get(cv2.CAP_PROP_FPS)
    if (kamera.get(cv2.CAP_PROP_FOURCC) != kod or (w, h) != (ayar.genislik, ayar.yukseklik)
            or not (abs(fps - ayar.fps) <= ayar.fps * .05)):
        raise ValueError(f"{bicim} isteği karşılanmadı, gelen {w:g}x{h:g} {fps:g} FPS")


def kameradan(dur, ayar, kontroller):
    son = float("-inf")

    def uyar(metin):
        nonlocal son
        if monotonic() - son >= 5:
            print(f"Goruntu yok | {metin}", flush=True)
            son = monotonic()

    while not dur.is_set():
        yollar = [ayar.kamera] if ayar.kamera else sorted(Path("/dev").glob("video[0-9]*"))
        for yol in yollar:
            try:
                with yol.open("r+b", buffering=0) as fd:
                    if not uygun(fd):
                        continue
            except OSError as hata:
                uyar(f"{yol} açılamadı ({hata.errno})")
                continue
            for bicim in ("MJPG", "YUYV"):
                if dur.is_set():
                    return
                kamera = None
                try:
                    kamera = cv2.VideoCapture(str(yol), cv2.CAP_V4L2)
                    if not kamera.isOpened():
                        raise ValueError("Kamera açılamadı")
                    ayarla(kamera, bicim, ayar)
                    kontroller.uygula(yol, ayar, dur)
                    ilk = True
                    while not dur.is_set():
                        tamam, kare = kamera.read()
                        if not tamam or kare.shape[:2] != (ayar.yukseklik, ayar.genislik):
                            raise ValueError("Kare alınamadı veya boyut değişti")
                        if ilk:
                            print(f"Kamera açıldı: {yol} {bicim} {ayar.genislik}x{ayar.yukseklik} "
                                  f"{kamera.get(cv2.CAP_PROP_FPS):g} FPS", flush=True)
                            ilk = False
                        yield kare
                except (OSError, cv2.error, ValueError) as hata:
                    if isinstance(hata, cv2.error):
                        hata = f"OpenCV kamera hatası ({hata.code})"
                    elif isinstance(hata, OSError):
                        hata = f"Sistem hatası ({hata.errno})"
                    uyar(f"{yol} | {hata}")
                    yield None
                finally:
                    kontroller.geri_al()
                    if kamera is not None:
                        kamera.release()
        uyar("USB kamera bekleniyor")
        dur.wait(1)
