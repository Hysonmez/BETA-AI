"""Canlı akış modu: kameradan (USB/V4L2, CSI) ya da klasörden kare kare PCB anomali tespiti.

Jüri değerlendirmesi (degerlendir.sh -> cikarim.py -> sonuc.json) bu dosyayı KULLANMAZ; bu, kart üzerinde
çevre biriminden (kamera) ve kart sensörlerinden veri alıp uçtan uca çalışan uygulamadır.

    ./canli.sh                                   # kaynak oto: CSI -> USB -> test-seti/goruntuler klasörü
    ./canli.sh --kaynak /dev/video2 --kategori pcb1 --kaydet
    ./canli.sh --kaynak klasor --klasor test-seti/goruntuler --fps 2 --en-cok 20

Her kare: (isteğe bağlı kırpma) -> 256x256 -> EfficientAD-S (cikarim.py ile aynı model/son işlem) ->
skor = harita maksimumu -> eşikle NORMAL/KUSURLU -> ısı haritası bindirmesi. Terminale bir satır, cikti
dizinine canli.jsonl (kare, skor, karar, ms, ortam sensörleri), --kaydet ile bindirmeli görüntüler.
Ekran (DISPLAY) ve OpenCV varsa pencere açılır, yoksa başsız çalışır.

Kamera okuma sırası: OpenCV (cv2, V4L2) -> gst-launch-1.0 boru hattı -> ffmpeg. Hiçbiri pip istemez
(kartta python3-opencv ve GStreamer Edge AI paketiyle gelir). CSI (IMX219) için TI tiovxisp boru hattı.
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import glob
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cikarim import GIRIS, UZANTILAR, buyut, cpu_harita, kategori, model_bul, oturum_ac, sira_no  # noqa: E402

VIDEO_UZANTI = (".mp4", ".avi", ".mkv", ".mov", ".webm")
KATEGORILER = ("pcb1", "pcb2", "pcb3", "pcb4")

# TI Edge AI (AM67A/j722s) IMX219 CSI boru hattı; {cihaz}, {alt}, {g}, {y} doldurulur. --gst ile değiştirilebilir.
CSI_GST = ("v4l2src device={cihaz} io-mode=5 ! queue leaky=2 ! video/x-bayer,width=1920,height=1080,format=rggb ! "
           "tiovxisp sink_0::device={alt} sensor-name=SENSOR_SONY_IMX219_RPI "
           "dcc-isp-file=/opt/imaging/imx219/linear/dcc_viss.bin "
           "sink_0::dcc-2a-file=/opt/imaging/imx219/linear/dcc_2a.bin format-msb=7 ! "
           "video/x-raw,format=NV12 ! tiovxmultiscaler ! video/x-raw,width={g},height={y} ! videoconvert")
USB_GST = "v4l2src device={cihaz} ! videoconvert ! videoscale ! video/x-raw,width={g},height={y}"


# ---------------------------------------------------------------- kaynaklar
def v4l2_bilgi(cihaz: str):
    """(sürücü, kart adı, yakalama mı) VIDIOC_QUERYCAP ile; açılamazsa None."""
    try:
        fd = os.open(cihaz, os.O_RDWR | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        tampon = bytearray(104)
        fcntl.ioctl(fd, 0x80685600, tampon)  # VIDIOC_QUERYCAP
        surucu = tampon[0:16].split(b"\0")[0].decode(errors="replace")
        kart = tampon[16:48].split(b"\0")[0].decode(errors="replace")
        yetenek = int.from_bytes(tampon[84:88], "little")
        if yetenek & 0x80000000:  # V4L2_CAP_DEVICE_CAPS
            yetenek = int.from_bytes(tampon[88:92], "little")
        yakalama = bool(yetenek & 0x1) and not (yetenek & 0xC000)  # VIDEO_CAPTURE, M2M değil
        return surucu, kart, yakalama
    except OSError:
        return None
    finally:
        os.close(fd)


def csi_bul():
    """TI kamera kurulumu /dev/video-imx219-camN ve /dev/v4l-imx219-subdevN bağlarını oluşturur."""
    for cihaz in sorted(glob.glob("/dev/video-imx219-cam*")):
        n = cihaz.rsplit("cam", 1)[1]
        alt = f"/dev/v4l-imx219-subdev{n}"
        if os.path.exists(alt):
            return cihaz, alt
    return None


def usb_bul():
    for cihaz in sorted(glob.glob("/dev/video[0-9]*"), key=lambda c: int(re.sub(r"\D", "", c) or 0)):
        b = v4l2_bilgi(cihaz)
        if b and b[0] == "uvcvideo" and b[2]:
            return cihaz
    return None


class KlasorKaynak:
    """Klasördeki görüntüler sırayla 'akış' olarak (kare hızı --fps ile)."""

    def __init__(self, klasor: Path, en_cok: int = 0, dongu: bool = False):
        self.klasor = klasor
        d = [q for q in klasor.iterdir() if q.suffix.lower() in UZANTILAR]
        # test-seti adları pcbN_no: kategori kategori, içinde normal/kusurlu karışık sıra (cikarim.py ile aynı)
        d.sort(key=lambda q: (kategori(q.stem), sira_no(q.stem), q.stem))
        if en_cok:
            gr: dict[str, list] = {}
            for q in d:
                gr.setdefault(kategori(q.stem), []).append(q)
            d = [q for k in sorted(gr) for q in gr[k][:en_cok]]
        self.dosyalar, self.dongu = d, dongu
        self.ad = f"klasör {klasor} ({len(d)} görüntü)"

    def __iter__(self):
        while True:
            for q in self.dosyalar:
                yield q.stem, np.asarray(Image.open(q).convert("RGB"))
            if not self.dongu:
                return


class Cv2Kaynak:
    def __init__(self, cihaz, g, y, gst: str | None = None):
        import cv2
        self.cv2 = cv2
        if gst:
            self.cap = cv2.VideoCapture(gst + " ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1",
                                        cv2.CAP_GSTREAMER)
        else:
            self.cap = cv2.VideoCapture(cihaz, cv2.CAP_V4L2 if str(cihaz).startswith("/dev/") else cv2.CAP_ANY)
            if str(cihaz).startswith("/dev/"):
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, g)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, y)
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError("OpenCV kaynağı açamadı")
        ok, kare = self.cap.read()
        if not ok:
            raise RuntimeError("OpenCV kare okuyamadı")
        self.ilk = kare
        self.ad = f"OpenCV {gst or cihaz}"

    def __iter__(self):
        n, kare = 0, self.ilk
        while True:
            if kare is None:
                ok, kare = self.cap.read()
                if not ok:
                    return
            yield f"kare{n:05d}", kare[:, :, ::-1].copy()
            n += 1
            kare = None

    def kapat(self):
        self.cap.release()


class BoruKaynak:
    """gst-launch-1.0 ya da ffmpeg çıktısını (ham RGB, g x y) borudan okur. Python paketi gerekmez."""

    def __init__(self, komut: list[str], g, y, ad):
        self.g, self.y, self.ad = g, y, ad
        self.p = subprocess.Popen(komut, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        self.ilk = self._oku()
        if self.ilk is None:
            hata = self.p.stderr.read(2000).decode(errors="replace") if self.p.poll() is not None else "zaman aşımı"
            self.kapat()
            raise RuntimeError(f"{komut[0]} kare vermedi: {hata.strip()[-300:]}")

    def _oku(self):
        n = self.g * self.y * 3
        tampon = bytearray()
        while len(tampon) < n:
            parca = self.p.stdout.read(n - len(tampon))
            if not parca:
                return None
            tampon += parca
        return np.frombuffer(bytes(tampon), np.uint8).reshape(self.y, self.g, 3)

    def __iter__(self):
        n, kare = 0, self.ilk
        while kare is not None:
            yield f"kare{n:05d}", kare
            n += 1
            kare = self._oku()

    def kapat(self):
        if self.p.poll() is None:
            self.p.send_signal(signal.SIGINT)
            try:
                self.p.wait(2)
            except subprocess.TimeoutExpired:
                self.p.kill()


def gst_boru(boru: str, g, y):
    return ["gst-launch-1.0", "-q"] + shlex.split(boru + f" ! video/x-raw,format=RGB,width={g},height={y} ! "
                                                  "queue leaky=downstream max-size-buffers=1 ! fdsink fd=1 sync=false")


def ffmpeg_boru(giris: str, g, y, v4l2: bool):
    return (["ffmpeg", "-loglevel", "error"] + (["-f", "v4l2"] if v4l2 else ["-re"]) +
            ["-i", giris, "-vf", f"scale={g}:{y}", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])


def kamera_ac(cihaz: str, g, y, gst: str | None, okuyucu: str):
    """Sırayla dener: cv2 -> gst-launch -> ffmpeg. okuyucu ile tek yöntem zorlanabilir."""
    denemeler, hatalar = [], []
    v4l2 = cihaz.startswith("/dev/")
    if okuyucu in ("oto", "cv2"):
        denemeler.append(("cv2", lambda: Cv2Kaynak(cihaz, g, y, gst)))
    if okuyucu in ("oto", "gst") and shutil.which("gst-launch-1.0"):
        boru = gst or (USB_GST.format(cihaz=cihaz, g=g, y=y) if v4l2 else
                       f"filesrc location={cihaz} ! decodebin ! videoconvert ! videoscale")
        denemeler.append(("gst", lambda: BoruKaynak(gst_boru(boru, g, y), g, y, f"gst-launch: {boru}")))
    if okuyucu in ("oto", "ffmpeg") and shutil.which("ffmpeg") and not gst:
        denemeler.append(("ffmpeg", lambda: BoruKaynak(ffmpeg_boru(cihaz, g, y, v4l2), g, y, f"ffmpeg {cihaz}")))
    for ad, ac in denemeler:
        try:
            return ac()
        except Exception as e:  # noqa: BLE001
            hatalar.append(f"{ad}: {e}")
    raise RuntimeError(f"{cihaz} açılamadı ({'; '.join(hatalar) or 'okuyucu yok (cv2/gst-launch-1.0/ffmpeg)'})")


def kaynak_sec(o, takim: Path):
    k = o.kaynak
    klasor = o.klasor or takim / "test-seti" / "goruntuler"
    if k in ("oto", "csi"):
        csi = csi_bul()
        if csi:
            try:
                boru = o.gst or CSI_GST.format(cihaz=csi[0], alt=csi[1], g=o.genislik, y=o.yukseklik)
                return kamera_ac(csi[0], o.genislik, o.yukseklik, boru, "gst" if o.okuyucu == "oto" else o.okuyucu)
            except RuntimeError as e:
                print(f"UYARI: CSI kamera açılamadı: {e}", file=sys.stderr)
        elif k == "csi":
            sys.exit("HATA: CSI kamera bulunamadı (/dev/video-imx219-cam*)")
    if k in ("oto", "usb"):
        usb = usb_bul()
        if usb:
            try:
                return kamera_ac(usb, o.genislik, o.yukseklik, o.gst, o.okuyucu)
            except RuntimeError as e:
                print(f"UYARI: USB kamera açılamadı: {e}", file=sys.stderr)
        elif k == "usb":
            sys.exit("HATA: USB (uvcvideo) kamera bulunamadı")
    if k in ("oto", "klasor"):
        if not Path(klasor).is_dir():
            sys.exit(f"HATA: kamera yok ve klasör bulunamadı: {klasor}")
        if k == "oto":
            print("bilgi: kamera bulunamadı, klasör akışı kullanılıyor", file=sys.stderr)
        return KlasorKaynak(Path(klasor), o.en_cok, o.dongu)
    if Path(k).is_dir():
        return KlasorKaynak(Path(k), o.en_cok, o.dongu)
    if k.startswith("/dev/") or Path(k).suffix.lower() in VIDEO_UZANTI or o.gst:
        return kamera_ac(k, o.genislik, o.yukseklik, o.gst, o.okuyucu)
    sys.exit(f"HATA: bilinmeyen kaynak: {k}")


# ---------------------------------------------------------------- ön işleme, bindirme
def kirp(rgb: np.ndarray, kip: str):
    """(kırpılmış görüntü, (x, y, g, y)) döner. kip: yok | kare | oto | x,y,g,y (piksel ya da 0-1 oran)."""
    h, w = rgb.shape[:2]
    if kip == "yok":
        return rgb, (0, 0, w, h)
    if kip == "kare":
        s = min(h, w)
        x, y = (w - s) // 2, (h - s) // 2
        return rgb[y:y + s, x:x + s], (x, y, s, s)
    if kip == "oto":  # arka plandan (kenar rengi) belirgin ayrışan en büyük bölgenin sınır kutusu
        k = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]).astype(np.float32)
        orta = np.median(k, 0)
        esik = max(40.0, 1.5 * float(np.percentile(np.abs(k - orta).sum(1), 95)))
        m = np.abs(rgb.astype(np.float32) - orta).sum(2) > esik
        sat, sut = np.where(m.mean(1) > 0.08)[0], np.where(m.mean(0) > 0.08)[0]
        if len(sat) and len(sut):
            y0, y1, x0, x1 = sat[0], sat[-1] + 1, sut[0], sut[-1] + 1
            if 0.05 * h * w < (y1 - y0) * (x1 - x0) < 0.9 * h * w:
                # eğitim görüntülerindeki gibi nesne çevresinde arka plan payı bırakılır
                py, px = int(0.15 * (y1 - y0)), int(0.15 * (x1 - x0))
                y0, x0, y1, x1 = max(0, y0 - py), max(0, x0 - px), min(h, y1 + py), min(w, x1 + px)
                return rgb[y0:y1, x0:x1], (x0, y0, x1 - x0, y1 - y0)
        return rgb, (0, 0, w, h)
    v = [float(t) for t in kip.split(",")]
    if all(t <= 1.0 for t in v):
        v = [v[0] * w, v[1] * h, v[2] * w, v[3] * h]
    x, y, g, yk = (int(round(t)) for t in v)
    return rgb[y:y + yk, x:x + g], (x, y, g, yk)


def renk_haritasi(v: np.ndarray) -> np.ndarray:
    """0-1 -> jet benzeri RGB (uint8)."""
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def bindir(kare: np.ndarray, kutu, h: np.ndarray, alt: float, ust: float, kusurlu: bool, yazi: str) -> np.ndarray:
    x, y, g, yk = kutu
    v = np.clip((buyut(h, 256) - alt) / max(ust - alt, 1e-6), 0, 1)
    v = np.asarray(Image.fromarray((v * 255).astype(np.uint8)).resize((g, yk), Image.BILINEAR), np.float32) / 255
    bolge = kare[y:y + yk, x:x + g].astype(np.float32)
    a = (0.6 * v)[..., None]
    cikti = kare.copy()
    cikti[y:y + yk, x:x + g] = (bolge * (1 - a) + renk_haritasi(v).astype(np.float32) * a).astype(np.uint8)
    im = Image.fromarray(cikti)
    c = ImageDraw.Draw(im)
    renk = (220, 30, 30) if kusurlu else (30, 170, 60)
    c.rectangle([x, y, x + g - 1, y + yk - 1], outline=renk, width=max(2, kare.shape[1] // 300))
    c.rectangle([0, 0, im.width, 18], fill=(0, 0, 0))
    c.text((4, 3), yazi, fill=renk)
    return np.asarray(im)


# ---------------------------------------------------------------- model
class Modeller:
    """Kategori başına oturum; TIDL'de aynı anda tek oturum tutulur (C7x belleği)."""

    def __init__(self, dizin: Path, tur: str, is_parcacigi: int, esikler: dict):
        self.dizin, self.tur, self.ip, self.esikler = dizin, tur, is_parcacigi, esikler
        self.acik: dict[str, tuple] = {}

    def al(self, kat: str):
        if kat not in self.acik:
            bulunan = model_bul(self.dizin, self.tur, kat)
            if bulunan is None:
                sys.exit(f"HATA: '{self.tur}' için {kat} modeli yok ({self.dizin}/{self.tur}_{kat}...)")
            onnx, yan_yol, tidl = bulunan
            if tidl is not None and self.acik:
                self.kapat()
            oturum, calisma = oturum_ac(onnx, tidl, self.ip)
            yan = json.loads(yan_yol.read_text()) if yan_yol else None
            e = self.esikler.get(self.tur, {}).get(kat) or self.esikler.get("cpu_tam", {}).get(kat) or {}
            self.acik[kat] = (oturum, oturum.get_inputs()[0].name, yan, calisma, e)
            print(f"[{kat}] model {onnx.relative_to(self.dizin)} ({calisma}), eşik "
                  f"{e.get('esik', 'yok')}", file=sys.stderr, flush=True)
        return self.acik[kat]

    def kapat(self):
        self.acik.clear()
        gc.collect()


def harita_hesapla(m, rgb: np.ndarray):
    oturum, giris, yan, _, _ = m
    x = np.asarray(Image.fromarray(rgb).resize((GIRIS, GIRIS), Image.BILINEAR), np.float32).transpose(2, 0, 1)[None]
    c = oturum.run(None, {giris: x})
    return np.asarray(cpu_harita(*c, yan) if yan else c[0][0, 0], np.float32)


# ---------------------------------------------------------------- ana döngü
def pencere_ac(istek: str):
    if istek == "hayir" or not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        if istek == "evet":
            print("UYARI: ekran yok, başsız çalışılıyor", file=sys.stderr)
        return None
    try:
        import cv2
        cv2.namedWindow("PCB anomali", cv2.WINDOW_NORMAL)
        return cv2
    except Exception:  # noqa: BLE001
        return None


def main():
    takim = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model-dizini", type=Path, default=takim / "model")
    p.add_argument("--tur", default=os.environ.get("MODEL_TURU", "cpu_q8"), help="cpu_q8 | cpu_tam | tidl16")
    p.add_argument("--kaynak", default="oto",
                   help="oto | csi | usb | klasor | /dev/videoN | video dosyası | klasör yolu")
    p.add_argument("--klasor", type=Path, help="klasör akışı (varsayılan test-seti/goruntuler)")
    p.add_argument("--kategori", default="oto", help="pcb1..pcb4; oto: dosya adı önekinden, kamerada pcb1")
    p.add_argument("--fps", type=float, default=0.0, help="hedef kare hızı (0 = olabildiğince hızlı)")
    p.add_argument("--en-cok", type=int, default=0, help="klasörde kategori başına en çok N görüntü")
    p.add_argument("--kare-sayisi", type=int, default=0, help="N kareden sonra dur (0 = sınırsız)")
    p.add_argument("--dongu", action="store_true", help="klasör bitince başa dön")
    p.add_argument("--kirp", default="yok", help="yok | kare | oto | x,y,g,y (piksel ya da 0-1 oran)")
    p.add_argument("--genislik", type=int, default=1280)
    p.add_argument("--yukseklik", type=int, default=720)
    p.add_argument("--okuyucu", default="oto", choices=("oto", "cv2", "gst", "ffmpeg"))
    p.add_argument("--gst", help="özel GStreamer kaynak boru hattı (sonuna RGB dönüşümü eklenir)")
    p.add_argument("--esik", type=float, help="tüm kategoriler için eşik (varsayılan model/esikler.json)")
    p.add_argument("--cikti-dizini", type=Path, default=takim / "cikti" / "canli")
    p.add_argument("--kaydet", action="store_true", help="bindirmeli kareleri cikti-dizini/kareler/ altına yaz")
    p.add_argument("--son-kare", action="store_true", help="son bindirmeli kareyi cikti-dizini/son.jpg'ye yaz")
    p.add_argument("--pencere", default="oto", choices=("oto", "evet", "hayir"))
    p.add_argument("--sensor", default="oto", choices=("oto", "iio", "yok"),
                   help="kart sensörleri: oto = IIO + doğrudan I2C, iio = yalnız IIO")
    p.add_argument("--is-parcacigi", type=int, default=0)
    o = p.parse_args()

    yol = o.model_dizini / "esikler.json"
    esikler = json.loads(yol.read_text()) if yol.is_file() else {}
    modeller = Modeller(o.model_dizini, o.tur, o.is_parcacigi, esikler)
    sensor = None
    if o.sensor != "yok":
        from sensorler import Sensorler
        sensor = Sensorler(i2c=o.sensor == "oto")
    kaynak = kaynak_sec(o, takim)
    print(f"kaynak: {kaynak.ad} | model türü: {o.tur} | sensörler: "
          f"{', '.join(sensor.kaynaklar) if sensor and sensor.kaynaklar else 'yok'}", file=sys.stderr, flush=True)

    o.cikti_dizini.mkdir(parents=True, exist_ok=True)
    if o.kaydet:
        (o.cikti_dizini / "kareler").mkdir(exist_ok=True)
    kayit = open(o.cikti_dizini / "canli.jsonl", "w")
    cv2 = pencere_ac(o.pencere)
    maskeler = (Path(getattr(kaynak, "klasor", "")).parent / "maskeler") if isinstance(kaynak, KlasorKaynak) else None

    durdur = []
    signal.signal(signal.SIGINT, lambda *_: durdur.append(1))
    signal.signal(signal.SIGTERM, lambda *_: durdur.append(1))
    aralik = 1.0 / o.fps if o.fps > 0 else 0.0
    n, sureler, kararlar, dogru, etiketli = 0, [], {"NORMAL": 0, "KUSURLU": 0}, 0, 0
    sens = {}
    son_sensor = 0.0
    print("kare | ad | kategori | skor | esik | karar | ms | ortam", flush=True)
    try:
        for ad, kare in kaynak:
            t_bas = time.perf_counter()
            kat = o.kategori if o.kategori != "oto" else kategori(ad)
            if kat not in KATEGORILER:
                kat = "pcb1"
            m = None  # önceki kategorinin oturumuna referans kalmasın (TIDL: C7x belleği kapat() ile boşalsın)
            m = modeller.al(kat)
            parca, kutu = kirp(kare, o.kirp)
            t0 = time.perf_counter()
            h = harita_hesapla(m, parca)
            ms = (time.perf_counter() - t0) * 1000
            skor = float(h.max())
            e = m[4]
            esik = o.esik if o.esik is not None else e.get("esik", float("inf"))
            kusurlu = skor >= esik
            karar = "KUSURLU" if kusurlu else "NORMAL"
            kararlar[karar] += 1
            if sensor and time.perf_counter() - son_sensor > 1.0:
                sens, son_sensor = sensor.oku(), time.perf_counter()
            satir = {"kare": n, "ad": ad, "kategori": kat, "skor": round(skor, 4), "esik": round(esik, 4),
                     "karar": karar, "ms": round(ms, 1), "calisma": m[3], "zaman": round(time.time(), 3), **sens}
            if maskeler is not None and (maskeler / f"{ad}.png").is_file():
                gercek = bool((np.asarray(Image.open(maskeler / f"{ad}.png")) == 1).any())
                satir["gercek"] = "KUSURLU" if gercek else "NORMAL"
                etiketli += 1
                dogru += int(gercek == kusurlu)
            ortam = " ".join(f"{a}={d}" for a, d in sens.items()) or "-"
            print(f"{n:5d} | {ad} | {kat} | {skor:7.4f} | {esik:7.4f} | {karar:7s} | {ms:7.1f} ms | {ortam}"
                  + (f" | gercek={satir['gercek']}" if "gercek" in satir else ""), flush=True)
            kayit.write(json.dumps(satir, ensure_ascii=False) + "\n")
            kayit.flush()
            if o.kaydet or o.son_kare or cv2:
                yazi = f"{kat} {karar} skor {skor:.3f} / esik {esik:.3f}  {ms:.0f} ms ({m[3]})"
                if "sicaklik_c" in sens:
                    yazi += f"  {sens['sicaklik_c']:.1f} C"
                if "nem_yuzde" in sens:
                    yazi += f" %{sens['nem_yuzde']:.0f} nem"
                if "titresim_g" in sens:
                    yazi += f"  titresim {sens['titresim_g']:.4f} g"
                bd = bindir(kare, kutu, h, e.get("alt", esik * 0.9), e.get("ust", esik * 1.2), kusurlu, yazi)
                if o.kaydet:
                    Image.fromarray(bd).save(o.cikti_dizini / "kareler" / f"{n:05d}_{ad}_{karar}.jpg", quality=90)
                if o.son_kare:
                    Image.fromarray(bd).save(o.cikti_dizini / "son.tmp.jpg", "JPEG", quality=85)
                    os.replace(o.cikti_dizini / "son.tmp.jpg", o.cikti_dizini / "son.jpg")
                if cv2:
                    cv2.imshow("PCB anomali", bd[:, :, ::-1])
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
            sureler.append(ms)
            n += 1
            if durdur or (o.kare_sayisi and n >= o.kare_sayisi):
                break
            kalan = aralik - (time.perf_counter() - t_bas)
            if kalan > 0:
                time.sleep(kalan)
    finally:
        if hasattr(kaynak, "kapat"):
            kaynak.kapat()
        modeller.kapat()
        kayit.close()
    if sureler:
        ozet = {"kare": n, "ort_ms": round(float(np.mean(sureler)), 1),
                "p95_ms": round(float(np.percentile(sureler, 95)), 1), **kararlar}
        if etiketli:
            ozet["dogruluk"] = round(dogru / etiketli, 4)
            ozet["etiketli"] = etiketli
        (o.cikti_dizini / "ozet.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=2))
        print("özet: " + json.dumps(ozet, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
