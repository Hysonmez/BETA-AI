#!/usr/bin/env python3
"""
HATGÖZ canlı demo
=================

SJ4000 (USB UVC, MJPEG 1280x720 @ 30) -> T3 Gemstone O1 C7x + MMA (TIDL) -> boru maskesi.

Modelin boru dediği pikseller maviyle boyanır, hattın yönü sarı çizgiyle çizilir.
Görüntü kartta işlenir; aynı ağdaki bir bilgisayarın tarayıcısında canlı izlenir.
Bilgisayar yalnızca görüntüleyicidir, bütün çıkarım kartta yapılır.

Kartta (TIDL /dev/mem ve rpmsg aygıtlarını kullandığı için root gerekir):

    sudo -E python3 src/canli_demo.py
    tarayıcı:  http://<kart-ip>:8080

Geliştirme için CPU kipi. C7x'i KULLANMAZ, ekranda kırmızı "CPU · TEST" yazar:

    python3 src/canli_demo.py --cpu --kaynak ornek_kareler/

Ön işleme sözleşmesi eğitimdekiyle (training/veri.py) birebir aynıdır:
RGB, 512x512, /255, ImageNet ortalama ve standart sapması.
"""
import argparse
import glob
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

try:
    import cv2
except ImportError:
    sys.exit("OpenCV bulunamadı. Kartta:  sudo apt install -y python3-opencv")

try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_VAR = True
except ImportError:
    PIL_VAR = False

KOK = os.path.dirname(os.path.abspath(__file__))
TAKIM = os.path.dirname(KOK) if os.path.basename(KOK) == "src" else KOK
VARSAYILAN_ONNX = os.path.join(TAKIM, "model", "model.onnx")
VARSAYILAN_ARTIFACTS = os.path.join(TAKIM, "model", "artifacts")

GIRDI = 512
ORT = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
BORU = 1

# gruvbox dark
G = {
    "bg0h": "#1d2021", "bg0": "#282828", "bg1": "#3c3836", "bg2": "#504945",
    "fg": "#ebdbb2", "fg4": "#a89984", "gri": "#928374",
    "kirmizi": "#fb4934", "yesil": "#b8bb26", "sari": "#fabd2f",
    "mavi": "#83a598", "mavi_koyu": "#458588", "mor": "#d3869b",
    "aqua": "#8ec07c", "turuncu": "#fe8019",
    # Boru etiketi: yeşilimsi su altı sahnesinde gruvbox mavisi renk kayması gibi
    # okunuyor, bu yüzden varsayılan olarak doygun mavi.  --renk gruvbox ile değişir.
    "boru": "#2f6bff", "boru_kenar": "#7aa7ff",
}


def hex_rgb(h):
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def hex_bgr(h):
    r, g, b = hex_rgb(h)
    return (b, g, r)


# --------------------------------------------------------------------------- ön işleme

# Normalizasyonu tek geçişte yapan arama tablosu: uint8 RGB -> float32 normalize.
_LUT = np.zeros((256, 1, 3), np.float32)
for _c in range(3):
    _LUT[:, 0, _c] = (np.arange(256, dtype=np.float32) / 255.0 - ORT[_c]) / STD[_c]


def on_isle(bgr):
    """BGR kare -> (1, 3, 512, 512) float32.

    INTER_AREA, eğitimdeki PIL BILINEAR (kenar yumuşatmalı küçültme) ile ortalama
    0.2 gri seviye farkla aynı girdiyi üretir; INTER_LINEAR örtüşme yapar.
    """
    kucuk = cv2.resize(bgr, (GIRDI, GIRDI), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(kucuk, cv2.COLOR_BGR2RGB)
    x = cv2.LUT(rgb, _LUT)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


# --------------------------------------------------------------------------- ön kontroller


def rpmsg_kanal_kontrolu():
    """Açılışta her uzak çekirdek için rpmsg_chrdev kanalı kurulmuş mu?

    Kurulmamışsa TIDL 'Unable to create TX channels for CPU [c7x_1]' ile düşer
    ve yalnızca yeniden başlatma düzeltir.  dmesg döndüyse sessizce geçer.
    """
    try:
        cikti = subprocess.run(["dmesg"], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return None
    acik = set(re.findall(r"(virtio\d+): rpmsg host is online", cikti))
    kanal = set(re.findall(r"(virtio\d+): creating channel rpmsg_chrdev", cikti))
    if not acik:
        return None
    return sorted(acik - kanal)


AG_KAYNAGI = re.compile(r"^(https?|rtsp|rtmp|udp|tcp)://", re.I)


def ag_ipuclari(kaynak):
    print(f"\nAğ akışı açılamadı: {kaynak}")
    print("  1. Kart kameranın WiFi ağında mı:   ping -c 3 192.168.1.254")
    print("  2. Adresi önce Mac'te doğrula: tarayıcıda (HTTP) ya da VLC'de (RTSP) açılmalı.")
    print("  3. Kamera ekranında WiFi bağlı görünmeli; bazı modellerde canlı görüntü")
    print("     ancak video kipindeyken yayınlanır.")


def kamera_ipuclari(kaynak):
    print(f"\nKamera açılamadı: {kaynak}")
    print("  1. SJ4000'in USB kipi 'PC Camera' olmalı (Mass Storage değil).")
    print("  2. Sürücü yüklü mü:   lsmod | grep uvcvideo   (yoksa: sudo modprobe uvcvideo)")
    print("  3. Aygıtlar:          ls -l /dev/video*   (video0/1 VPU kodlayıcısıdır)")
    print("  4. Biçimler:          v4l2-ctl -d /dev/video2 --list-formats-ext")


def on_kontrol(a):
    if a.cpu:
        print("UYARI: CPU kipi. C7x KULLANILMIYOR; bu yalnızca geliştirme içindir.")
        return
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        sys.exit("TIDL root ister (/dev/mem, rpmsg). Şöyle çalıştır:\n"
                 "  sudo -E python3 " + " ".join(sys.argv))
    for yol, ad in ((a.onnx, "model"), (a.artifacts, "artifacts")):
        if not os.path.exists(yol):
            sys.exit(f"{ad} bulunamadı: {yol}")
    if not glob.glob(os.path.join(a.artifacts, "*tidl_net.bin")):
        sys.exit(f"{a.artifacts} içinde *_tidl_net.bin yok; derlenmiş artifacts klasörü değil.")
    eksik = rpmsg_kanal_kontrolu()
    if eksik:
        mesaj = (f"rpmsg kanalı kurulmamış uzak çekirdek var: {', '.join(eksik)}.\n"
                 "  C7x ile IPC açılamayacak. Kartı yeniden başlat:  sudo reboot\n"
                 "  Sonra ilk denemeyi doğrudan root ile yap.")
        if a.zorla:
            print("UYARI: " + mesaj)
        else:
            sys.exit(mesaj + "\n  (Yine de denemek için --zorla)")


def oturum_kur(a):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if a.cpu:
        return ort.InferenceSession(a.onnx, sess_options=so,
                                    providers=["CPUExecutionProvider"])
    mevcut = ort.get_available_providers()
    if "TIDLExecutionProvider" not in mevcut:
        raise RuntimeError(f"TIDLExecutionProvider yok ({mevcut}). TI'nin onnxruntime'ı "
                           "gerekli; PyPI sürümü TIDL içermez.")
    o = ort.InferenceSession(
        a.onnx, sess_options=so,
        providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
        provider_options=[{"tidl_tools_path": "",
                           "artifacts_folder": os.path.abspath(a.artifacts)}, {}])
    if "TIDLExecutionProvider" not in o.get_providers():
        raise RuntimeError("Oturum TIDL'e bağlanmadı, sessizce CPU'ya düştü.")
    return o


def ti_olcum(oturum):
    """
    TI'nin onnxruntime'ındaki get_TI_benchmark_data() ile son çıkarımın dökümü.
    Anahtarlar ve hesap TI'nin kendi sarmalayıcısıyla aynı
    (edgeai-tidl-tools runtimes/tidl_wrapper/python/onnxrt/onnxrt_wrapper.py):
    zaman damgaları ns, DDR sayaçları bayt.
    """
    try:
        b = oturum.get_TI_benchmark_data()
    except Exception:  # noqa: BLE001  (CPU kipi ya da TI dışı ORT)
        return None
    on, son = "ts:subgraph_", "_proc_start"
    ids = [k[len(on):-len(son)] for k in b if k.startswith(on) and k.endswith(son)]
    if not ids:
        return None

    def sure(ad):
        return sum(b[f"{on}{i}_{ad}_end"] - b[f"{on}{i}_{ad}_start"] for i in ids) / 1e6

    o = {"subgraph": len(ids), "islem_ms": sure("proc"),
         "kopya_ms": sure("copy_in") + sure("copy_out"),
         "toplam_ms": (b["ts:run_end"] - b["ts:run_start"]) / 1e6}
    ddr = (b.get("ddr:read_end", 0) - b.get("ddr:read_start", 0) +
           b.get("ddr:write_end", 0) - b.get("ddr:write_start", 0))
    o["ddr_mb"] = ddr / 1e6 if ddr > 0 else None
    return o


def tidl_gunlugunu_yakala(fn):
    """
    Oturum açılırken TIDL C katmanından şunu yazar:
      'Final number of subgraphs created are : 1, - Offloaded Nodes - 128, Total Nodes - 128'
    Bu satırı stdout/stderr'den yakalayıp sayıları panelde gösteriyoruz; böylece
    'her düğüm C7x'te' bilgisi elle yazılmıyor, TIDL'in kendi çıktısından geliyor.
    Yakalanan metin olduğu gibi terminale de basılır.
    """
    import ctypes
    import tempfile
    libc = ctypes.CDLL(None)
    sys.stdout.flush()
    sys.stderr.flush()
    eski1, eski2 = os.dup(1), os.dup(2)
    t = tempfile.TemporaryFile()
    os.dup2(t.fileno(), 1)
    os.dup2(t.fileno(), 2)
    try:
        sonuc = fn()
    finally:
        try:
            libc.fflush(None)
        except Exception:  # noqa: BLE001
            pass
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(eski1, 1)
        os.dup2(eski2, 2)
        os.close(eski1)
        os.close(eski2)
        t.seek(0)
        metin = t.read().decode("utf-8", "replace")
        t.close()
        sys.stdout.write(metin)
        sys.stdout.flush()
    m = re.search(r"subgraphs created are\s*:\s*(\d+).*?Offloaded Nodes\s*-\s*(\d+).*?"
                  r"Total Nodes\s*-\s*(\d+)", metin, re.S)
    dugum = None
    if m:
        sg, c7x, top = map(int, m.groups())
        dugum = {"subgraph": sg, "c7x": c7x, "toplam": top}
    return sonuc, dugum


# --------------------------------------------------------------------------- paylaşılan durum


class Paylasim:
    def __init__(self):
        self.kosul = threading.Condition()
        self.kare, self.kare_t, self.kare_no = None, 0.0, 0
        self.sonuc, self.sonuc_no = None, 0
        self.jpeg, self.jpeg_no = None, 0
        self.durum = {}
        self.hata = None


def yayinla(p, **alanlar):
    with p.kosul:
        for k, v in alanlar.items():
            setattr(p, k, v)
        p.kosul.notify_all()


# --------------------------------------------------------------------------- kamera


class Kamera(threading.Thread):
    """Son kareyi tutar; eski kareler düşer, böylece gecikme birikmez."""

    def __init__(self, a, p, dur):
        super().__init__(name="kamera", daemon=True)
        self.a, self.p, self.dur = a, p, dur
        self.cap, self.liste, self.i = None, None, 0
        self.ag, self.kopma = False, 0
        self.aralik = 1.0 / max(a.fps, 1)
        self.aciklama = ""
        self.zamanlar = deque(maxlen=60)

    def _ag_ac(self):
        cap = cv2.VideoCapture(self.a.kaynak, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def ac(self):
        k = self.a.kaynak
        if AG_KAYNAGI.match(k):
            # Ağ akışı: arabelleği küçük tut, eski kareler birikip gecikme yaratmasın.
            secenek = "fflags;nobuffer|flags;low_delay"
            if k.lower().startswith("rtsp"):
                secenek = "rtsp_transport;tcp|" + secenek
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", secenek)
            self.cap = self._ag_ac()
            ok, kare = (self.cap.read() if self.cap.isOpened() else (False, None))
            if not ok:
                ag_ipuclari(k)
                raise RuntimeError("ağ akışından kare gelmedi")
            self.ag = self.canli = True
            self.aciklama = f"ağ akışı {kare.shape[1]}x{kare.shape[0]} · WiFi"
            return
        m = re.fullmatch(r"(?:/dev/video)?(\d+)", k)
        if m:
            self.cap = cv2.VideoCapture(int(m.group(1)), cv2.CAP_V4L2)
            if not self.cap.isOpened():
                kamera_ipuclari(k)
                raise RuntimeError("kamera açılamadı")
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.a.genislik)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.a.yukseklik)
            self.cap.set(cv2.CAP_PROP_FPS, self.a.fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, kare = self.cap.read()
            if not ok:
                kamera_ipuclari(k)
                raise RuntimeError("kameradan kare gelmedi")
            fcc = int(self.cap.get(cv2.CAP_PROP_FOURCC))
            fcc = "".join(chr((fcc >> 8 * i) & 0xFF) for i in range(4))
            self.aciklama = (f"{kare.shape[1]}x{kare.shape[0]} {fcc} "
                             f"@ {self.cap.get(cv2.CAP_PROP_FPS):.0f}")
            self.canli = True
            return
        self.canli = False
        if os.path.isdir(k) or any(ch in k for ch in "*?["):
            desen = k if not os.path.isdir(k) else os.path.join(k, "*")
            self.liste = sorted(f for f in glob.glob(desen)
                                if f.lower().endswith((".jpg", ".jpeg", ".png")))
            if not self.liste:
                raise RuntimeError(f"görüntü yok: {k}")
            self.aciklama = f"{len(self.liste)} görüntü (test kaynağı)"
            return
        self.cap = cv2.VideoCapture(k)
        if not self.cap.isOpened():
            raise RuntimeError(f"kaynak açılamadı: {k}")
        f = self.cap.get(cv2.CAP_PROP_FPS)
        if f and f > 1:
            self.aralik = 1.0 / f
        self.aciklama = f"video dosyası @ {1 / self.aralik:.0f} fps (test kaynağı)"

    def _sigdir(self, kare):
        h, w = kare.shape[:2]
        o = min(self.a.genislik / w, self.a.yukseklik / h, 1.0)
        if o < 1.0:
            kare = cv2.resize(kare, (int(w * o) // 2 * 2, int(h * o) // 2 * 2),
                              interpolation=cv2.INTER_AREA)
        return kare

    def _oku(self):
        if self.ag:
            ok, kare = self.cap.read()
            if ok:
                self.kopma = 0
                return ok, kare
            self.kopma += 1
            if self.kopma % 10 == 0:
                print("  ağ akışı koptu, yeniden bağlanılıyor ...")
                self.cap.release()
                self.cap = self._ag_ac()
            time.sleep(0.1)
            return False, None
        if self.canli:
            return self.cap.read()
        time.sleep(self.aralik)
        if self.liste is not None:
            kare = cv2.imread(self.liste[self.i % len(self.liste)])
            self.i += 1
            return kare is not None, (self._sigdir(kare) if kare is not None else None)
        ok, kare = self.cap.read()
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, kare = self.cap.read()
        return ok, (self._sigdir(kare) if ok else None)

    def fps(self):
        z = self.zamanlar
        return (len(z) - 1) / (z[-1] - z[0]) if len(z) > 2 and z[-1] > z[0] else 0.0

    def run(self):
        hata = 0
        while not self.dur.is_set():
            ok, kare = self._oku()
            if not ok or kare is None:
                hata += 1
                if hata > (600 if self.ag else 60):
                    self.p.hata = "kameradan kare gelmiyor"
                    self.dur.set()
                time.sleep(0.01)
                continue
            hata = 0
            t = time.monotonic()
            self.zamanlar.append(t)
            with self.p.kosul:
                self.p.kare, self.p.kare_t = kare, t
                self.p.kare_no += 1
                self.p.kosul.notify_all()

    def kapat(self):
        if self.cap is not None:
            self.cap.release()


# --------------------------------------------------------------------------- çıkarım


class Cikarim(threading.Thread):
    """Oturumu açar, son kareyi işler, oturumu aynı iş parçacığında kapatır."""

    def __init__(self, a, p, dur):
        super().__init__(name="cikarim", daemon=True)
        self.a, self.p, self.dur = a, p, dur
        self.hazir = threading.Event()
        self.hata = None
        self.saglayicilar = []
        self.dugum = None

    def run(self):
        try:
            if self.a.cpu:
                oturum = oturum_kur(self.a)
            else:
                oturum, self.dugum = tidl_gunlugunu_yakala(lambda: oturum_kur(self.a))
            self.saglayicilar = oturum.get_providers()
        except Exception as e:  # noqa: BLE001
            self.hata = e
            self.hazir.set()
            return
        self.hazir.set()
        ad = oturum.get_inputs()[0].name
        son = 0
        try:
            while not self.dur.is_set():
                with self.p.kosul:
                    self.p.kosul.wait_for(
                        lambda: self.p.kare_no != son or self.dur.is_set(), timeout=0.5)
                    if self.dur.is_set() or self.p.kare_no == son:
                        continue
                    kare, t_kare, son = self.p.kare, self.p.kare_t, self.p.kare_no
                t0 = time.perf_counter()
                x = on_isle(kare)
                t1 = time.perf_counter()
                y = oturum.run(None, {ad: x})[0]
                t2 = time.perf_counter()
                ti = None if self.a.cpu else ti_olcum(oturum)
                if y.shape[1] == 2:
                    d = y[0, BORU] - y[0, 0]
                else:
                    d = np.where(y[0].argmax(0) == BORU, 1.0, -1.0).astype(np.float32)
                yayinla(self.p, sonuc=(kare, d, t_kare, (t1 - t0) * 1e3, (t2 - t1) * 1e3, ti),
                        sonuc_no=self.p.sonuc_no + 1)
        finally:
            del oturum  # TIDL deinit: açıldığı iş parçacığında, temiz kapanış


# --------------------------------------------------------------------------- sistem izleme


class Sistem(threading.Thread):
    """A53 yükü (/proc/stat), SoC sıcaklığı ve isteğe bağlı C7x yükü (perf_stats)."""

    def __init__(self, dur, perf_yolu=None):
        super().__init__(name="sistem", daemon=True)
        self.dur = dur
        self.a53, self.sicaklik, self.c7x = None, None, {}
        self.a53_cekirdek = []
        self.perf_yolu, self.perf = perf_yolu, None

    @staticmethod
    def _cpu():
        """{'cpu': (boşta, toplam), 'cpu0': ..., ...}"""
        s = {}
        with open("/proc/stat") as f:
            for satir in f:
                if not satir.startswith("cpu"):
                    break
                p = satir.split()
                v = [int(x) for x in p[1:]]
                s[p[0]] = (v[3] + (v[4] if len(v) > 4 else 0), sum(v))
        return s

    @staticmethod
    def _sicaklik():
        en = None
        for z in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
            try:
                v = int(open(z).read().strip()) / 1000.0
                en = v if en is None else max(en, v)
            except Exception:
                pass
        return en

    def _perf_oku(self):
        komut = [self.perf_yolu]
        if subprocess.run(["which", "stdbuf"], capture_output=True).returncode == 0:
            komut = ["stdbuf", "-oL"] + komut
        try:
            self.perf = subprocess.Popen(komut, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                         text=True, errors="replace",
                                         cwd=os.path.dirname(self.perf_yolu) or None)
        except Exception as e:  # noqa: BLE001
            print(f"UYARI: perf_stats başlatılamadı: {e}")
            return
        desen = re.compile(r"c7x_?(\d)\s*:\s*TOTAL LOAD\s*=\s*(\d+)\s*\.\s*(\d+)\s*%")
        for satir in self.perf.stdout:
            if self.dur.is_set():
                break
            m = desen.search(satir)
            if m:
                # perf_stats kesiri iki hane genişliğinde yazar: "0. 1 %" = 0.01
                self.c7x[m.group(1)] = int(m.group(2)) + int(m.group(3)) / 100.0

    def run(self):
        if self.perf_yolu:
            threading.Thread(target=self._perf_oku, name="perf_stats", daemon=True).start()
        try:
            onceki = self._cpu()
        except Exception:
            onceki = None
        while not self.dur.wait(1.0):
            try:
                simdi = self._cpu()
                if onceki:
                    yuk = {}
                    for ad, (b1, t1) in simdi.items():
                        if ad in onceki:
                            db, dt = b1 - onceki[ad][0], t1 - onceki[ad][1]
                            yuk[ad] = max(0.0, min(100.0, 100.0 * (1 - db / dt))) if dt else 0.0
                    self.a53 = yuk.get("cpu")
                    self.a53_cekirdek = [yuk[k] for k in sorted(yuk, key=lambda k: int(k[3:]) if k[3:] else -1)
                                         if k != "cpu"]
                onceki = simdi
            except Exception:
                pass
            self.sicaklik = self._sicaklik()

    def kapat(self):
        if self.perf and self.perf.poll() is None:
            self.perf.terminate()


def perf_stats_bul(deger):
    if not deger:
        return None
    if deger != "auto":
        return deger if os.path.isfile(deger) else None
    adaylar = [os.path.expanduser("~/perf_stats/perf_stats")]
    if os.environ.get("SUDO_USER"):
        adaylar.append(f"/home/{os.environ['SUDO_USER']}/perf_stats/perf_stats")
    adaylar += glob.glob("/home/*/perf_stats/perf_stats") + ["/opt/edgeai-gst-apps/scripts/perf_stats/bin/Release/perf_stats"]
    return next((y for y in adaylar if os.path.isfile(y) and os.access(y, os.X_OK)), None)


# --------------------------------------------------------------------------- çizim


def kucukleri_at(m, en_az):
    n, etiket, ist, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    tut = np.zeros(n, bool)
    tut[1:] = ist[1:, cv2.CC_STAT_AREA] >= en_az
    return tut[etiket]


def hat_kestir(m512, W, H):
    """Maskeye dayanıklı (Huber) doğru oturtur: açı ve merkeze uzaklık."""
    ys, xs = np.nonzero(m512)
    if len(xs) < 300:
        return None
    adim = max(1, len(xs) // 4000)
    pts = np.column_stack([xs[::adim] * (W / GIRDI), ys[::adim] * (H / GIRDI)]).astype(np.float32)
    vx, vy, x0, y0 = (float(v) for v in cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel())
    aci = math.degrees(math.atan2(vx, vy))          # dikeye göre, görüntüde y aşağı
    if aci > 90:
        aci -= 180
    elif aci < -90:
        aci += 180
    cx, cy = W / 2.0, H / 2.0
    t = (cx - x0) * vx + (cy - y0) * vy
    ax, ay = x0 + vx * t, y0 + vy * t                  # merkezin doğru üzerindeki izdüşümü
    uz = math.hypot(ax - cx, ay - cy) / (0.5 * math.hypot(W, H))
    L = 2 * max(W, H)
    ok, p1, p2 = cv2.clipLine((0, 0, W, H), (int(x0 - vx * L), int(y0 - vy * L)),
                              (int(x0 + vx * L), int(y0 + vy * L)))
    if not ok:
        return None
    return {"aci": aci, "uzaklik": uz, "p1": p1, "p2": p2, "ayak": (int(ax), int(ay))}


class Cizici:
    def __init__(self, a):
        self.a = a
        self.dolgu = {}
        if a.renk == "gruvbox":
            G["boru"], G["boru_kenar"] = G["mavi_koyu"], G["mavi"]
        self.mavi = hex_bgr(G["boru"])
        self.mavi_acik = hex_bgr(G["boru_kenar"])

    def _dolgu(self, W, H):
        if (W, H) not in self.dolgu:
            self.dolgu[(W, H)] = np.full((H, W, 3), self.mavi, np.uint8)
        return self.dolgu[(W, H)]

    def ciz(self, kare, d):
        H, W = kare.shape[:2]
        out = kare.copy()
        m512 = d > 0
        if self.a.min_bilesen > 0 and m512.any():
            temiz = kucukleri_at(m512, self.a.min_bilesen)
            d = np.where(temiz, np.maximum(d, 1e-3), np.minimum(d, -1e-3))
            m512 = temiz
        alan = float(m512.mean() * 100.0)
        maske = (cv2.resize(d, (W, H), interpolation=cv2.INTER_LINEAR) > 0).astype(np.uint8) * 255
        if alan > 0:
            karisim = cv2.addWeighted(out, 1 - self.a.alfa, self._dolgu(W, H), self.a.alfa, 0)
            cv2.copyTo(karisim, maske, out)
            kont, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, kont, -1, self.mavi_acik, max(2, W // 640), cv2.LINE_AA)
        hat = None
        if not self.a.hat_yok and alan > 0.5:
            hat = hat_kestir(m512, W, H)
            if hat:
                k = max(2, W // 640)
                cx, cy = W // 2, H // 2
                cv2.line(out, (cx, cy), hat["ayak"], hex_bgr(G["turuncu"]), 1, cv2.LINE_AA)
                cv2.line(out, hat["p1"], hat["p2"], hex_bgr(G["sari"]), k, cv2.LINE_AA)
                cv2.circle(out, hat["ayak"], 4 * k, hex_bgr(G["sari"]), -1, cv2.LINE_AA)
        r = max(8, W // 100)
        cv2.line(out, (W // 2 - r, H // 2), (W // 2 + r, H // 2), hex_bgr(G["fg"]), 1, cv2.LINE_AA)
        cv2.line(out, (W // 2, H // 2 - r), (W // 2, H // 2 + r), hex_bgr(G["fg"]), 1, cv2.LINE_AA)
        return out, alan, hat


# --------------------------------------------------------------------------- gösterge (HUD)

TR_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ°·●│", "cgiosuCGIOSUo.*|")


def font_bul(kalin, boyut):
    if not PIL_VAR:
        return None
    adlar = (["DejaVuSansMono-Bold.ttf"] if kalin else []) + ["DejaVuSansMono.ttf"]
    for kok in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu",
                "/usr/share/fonts/TTF", "/usr/share/fonts"):
        for ad in adlar:
            y = os.path.join(kok, ad)
            if os.path.isfile(y):
                return ImageFont.truetype(y, boyut)
    return None


class Gosterge:
    """btop esintili gruvbox paneller.  Saniyede 4 kez yeniden çizilir, her karede harmanlanır."""

    def __init__(self, W, H, cpu_kipi, kaynak_aciklama):
        self.W, self.H, self.cpu = W, H, cpu_kipi
        self.s = W / 1280.0
        self.kaynak = kaynak_aciklama
        self.f_marka = font_bul(True, int(22 * self.s))
        self.f = font_bul(False, int(15 * self.s))
        self.f_k = font_bul(False, int(13 * self.s))
        self.ttf = self.f is not None and self.f_marka is not None
        self.ust = self.alt = None
        self.son = 0.0

    # ---- yardımcılar
    def _metin(self, dr, xy, yazi, renk, font):
        dr.text(xy, yazi, fill=hex_rgb(G[renk]), font=font)

    def _gen(self, yazi, font):
        return font.getbbox(yazi)[2] if hasattr(font, "getbbox") else font.getsize(yazi)[0]

    def _kutu(self, dr, x0, y0, x1, y1, baslik):
        dr.rectangle([x0, y0, x1, y1], outline=hex_rgb(G["bg2"]), width=1)
        if baslik:
            g = self._gen(f" {baslik} ", self.f_k)
            dr.rectangle([x0 + 10, y0 - 1, x0 + 10 + g, y0 + 1], fill=hex_rgb(G["bg0h"]))
            self._metin(dr, (x0 + 10, y0 - int(8 * self.s)), f" {baslik} ", "fg4", self.f_k)

    def _cubuk(self, dr, x, y, w, h, oran):
        oran = max(0.0, min(1.0, oran))
        renk = "yesil" if oran < 0.6 else ("sari" if oran < 0.85 else "kirmizi")
        dr.rectangle([x, y, x + w, y + h], fill=hex_rgb(G["bg1"]))
        if oran > 0:
            dr.rectangle([x, y, x + int(w * oran), y + h], fill=hex_rgb(G[renk]))

    # ---- paneller
    def _ust_ciz(self, d):
        s, W = self.s, self.W
        h = int(44 * s)
        im = Image.new("RGB", (W, h), hex_rgb(G["bg0h"]))
        dr = ImageDraw.Draw(im)
        dr.line([0, h - 1, W, h - 1], fill=hex_rgb(G["bg2"]))
        x = int(16 * s)
        self._metin(dr, (x, int(9 * s)), "HATGÖZ", "sari", self.f_marka)
        x += self._gen("HATGÖZ", self.f_marka) + int(14 * s)
        self._metin(dr, (x, int(13 * s)), "│  sualtı boru hattı bölütleme", "fg4", self.f)
        if self.cpu:
            cip, renk = "● CPU · TEST KİPİ · C7x kullanılmıyor", "kirmizi"
        else:
            cip, renk = "● C7x + MMA · TIDL", "yesil"
        g = self._gen(cip, self.f)
        x1 = W - int(16 * s)
        sag = "T3 Gemstone O1"
        gs = self._gen(sag, self.f)
        self._metin(dr, (x1 - gs, int(13 * s)), sag, "fg4", self.f)
        x0 = x1 - gs - int(22 * s) - g
        dr.rectangle([x0 - int(8 * s), int(8 * s), x0 + g + int(8 * s), h - int(9 * s)],
                     outline=hex_rgb(G[renk]), width=1)
        self._metin(dr, (x0, int(13 * s)), cip, renk, self.f)
        return np.asarray(im)[:, :, ::-1].copy()

    def _alt_ciz(self, d):
        s = self.s
        sat_sayisi = 6 + (1 if d.get("c7x") else 0)
        w, h = int(440 * s), int((22 + 23 * sat_sayisi + 8) * s)
        im = Image.new("RGB", (w, h), hex_rgb(G["bg0h"]))
        dr = ImageDraw.Draw(im)
        self._kutu(dr, 0, int(8 * s), w - 1, h - 1, "C7x" if not self.cpu else "CPU · TEST")
        x, y, sat = int(14 * s), int(22 * s), int(23 * s)
        ex = int(150 * s)

        def satir(etiket, deger, renk="fg"):
            nonlocal y
            self._metin(dr, (x, y), etiket, "fg4", self.f)
            self._metin(dr, (x + ex, y), deger, renk, self.f)
            y += sat

        cik = d.get("cikarim_ms")
        satir("çıkarım" + (" (C7x)" if not self.cpu else " (CPU)"),
              f"{cik:6.1f} ms" if cik else "   ... ms", "aqua")
        # mini grafik, son 60 kare
        g = d.get("_gecmis") or []
        gx0, gy0, gx1, gy1 = x + ex + int(110 * s), int(24 * s), w - int(14 * s), int(24 * s) + sat - int(6 * s)
        if len(g) > 2:
            lo, hi = min(g), max(g)
            hi = hi if hi - lo > 1e-6 else lo + 1.0
            n = len(g)
            nokta = [(gx0 + (gx1 - gx0) * i / (n - 1), gy1 - (gy1 - gy0) * (v - lo) / (hi - lo))
                     for i, v in enumerate(g)]
            dr.line(nokta, fill=hex_rgb(G["aqua"]), width=max(1, int(1.5 * s)))
        fps = d.get("hat_fps")
        satir("hat hızı", f"{fps:6.1f} fps" if fps else "   ... fps")
        satir("boru alanı", f"{d.get('alan', 0.0):6.1f} %", "boru_kenar")
        if d.get("aci") is not None:
            satir("hat açısı", f"{d['aci']:+6.1f}°  uzaklık {100 * d['uzaklik']:4.1f} %", "sari")
        else:
            satir("hat açısı", "     -", "gri")
        a53 = d.get("a53")
        self._metin(dr, (x, y), "A53 yükü", "fg4", self.f)
        self._metin(dr, (x + ex, y), f"{a53:5.1f} %" if a53 is not None else "    - ", "fg", self.f)
        if a53 is not None:
            self._cubuk(dr, x + ex + int(90 * s), y + int(5 * s), w - x - ex - int(104 * s), int(8 * s), a53 / 100)
        y += sat
        c7x = d.get("c7x")
        if c7x:
            ort_c7x = sum(c7x.values()) / len(c7x)
            self._metin(dr, (x, y), "C7x meşgul", "fg4", self.f)
            self._metin(dr, (x + ex, y), f"{ort_c7x:5.1f} %", "fg", self.f)
            self._cubuk(dr, x + ex + int(90 * s), y + int(5 * s), w - x - ex - int(104 * s), int(8 * s), ort_c7x / 100)
            y += sat
        sic = d.get("sicaklik")
        gec = d.get("kart_gecikme_ms")
        satir("SoC / gecikme", (f"{sic:4.0f} °C" if sic is not None else "  - °C") +
              (f"   kart içi {gec:4.0f} ms" if gec else ""))
        return np.asarray(im)[:, :, ::-1].copy()

    def _alt_sag_ciz(self):
        s = self.s
        yazi1 = "■ boru   ━ hat yönü   ┼ merkez"
        yazi2 = self.kaynak
        w = max(self._gen(yazi1, self.f_k), self._gen(yazi2, self.f_k)) + int(24 * s)
        h = int(48 * s)
        im = Image.new("RGB", (w, h), hex_rgb(G["bg0h"]))
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, w - 1, h - 1], outline=hex_rgb(G["bg2"]))
        x, y = int(12 * s), int(7 * s)
        self._metin(dr, (x, y), "■", "boru_kenar", self.f_k)
        x2 = x + self._gen("■ boru   ", self.f_k)
        self._metin(dr, (x + self._gen("■", self.f_k), y), " boru   ", "fg4", self.f_k)
        self._metin(dr, (x2, y), "━", "sari", self.f_k)
        x3 = x2 + self._gen("━", self.f_k)
        self._metin(dr, (x3, y), " hat yönü   ", "fg4", self.f_k)
        x4 = x3 + self._gen(" hat yönü   ", self.f_k)
        self._metin(dr, (x4, y), "┼ merkez", "fg4", self.f_k)
        self._metin(dr, (x, y + int(19 * s)), yazi2, "gri", self.f_k)
        return np.asarray(im)[:, :, ::-1].copy()

    def guncelle(self, d):
        simdi = time.monotonic()
        if self.ttf and (self.ust is None or simdi - self.son > 0.25):
            self.ust = self._ust_ciz(d)
            self.alt = self._alt_ciz(d)
            if not hasattr(self, "sag"):
                self.sag = self._alt_sag_ciz()
            self.son = simdi
        self.d = d

    @staticmethod
    def _harmanla(out, panel, x, y, opak=0.86):
        h, w = panel.shape[:2]
        H, W = out.shape[:2]
        if x < 0 or y < 0 or x + w > W or y + h > H:
            return
        roi = out[y:y + h, x:x + w]
        cv2.addWeighted(panel, opak, roi, 1 - opak, 0, dst=roi)

    def uygula(self, out):
        if not self.ttf:
            return self._hershey(out)
        s = self.s
        self._harmanla(out, self.ust, 0, 0, 0.88)
        m = int(14 * s)
        self._harmanla(out, self.alt, m, self.H - self.alt.shape[0] - m)
        self._harmanla(out, self.sag, self.W - self.sag.shape[1] - m, self.H - self.sag.shape[0] - m)

    def _hershey(self, out):
        """Yazı tipi yoksa yedek: OpenCV Hershey, ASCII."""
        d = getattr(self, "d", {})
        renk = hex_bgr(G["kirmizi"] if self.cpu else G["yesil"])
        cv2.rectangle(out, (0, 0), (self.W, 36), hex_bgr(G["bg0h"]), -1)
        cv2.putText(out, "HATGOZ", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, hex_bgr(G["sari"]), 2, cv2.LINE_AA)
        durum = "CPU TEST KIPI" if self.cpu else "C7x + MMA (TIDL)"
        cv2.putText(out, durum, (self.W - 260, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, renk, 1, cv2.LINE_AA)
        satirlar = [f"cikarim {d.get('cikarim_ms') or 0:5.1f} ms",
                    f"hat hizi {d.get('hat_fps') or 0:5.1f} fps",
                    f"boru alani {d.get('alan', 0):5.1f} %"]
        if d.get("a53") is not None:
            satirlar.append(f"A53 yuku {d['a53']:5.1f} %")
        for i, t in enumerate(satirlar):
            cv2.putText(out, t.translate(TR_ASCII), (12, self.H - 20 - 24 * (len(satirlar) - 1 - i)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, hex_bgr(G["fg"]), 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- web


SAYFA = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HATGÖZ · canlı</title>
<style>
:root{--bg0h:#1d2021;--bg0:#282828;--bg1:#3c3836;--bg2:#504945;--fg:#ebdbb2;--fg4:#a89984;
--gri:#928374;--kirmizi:#fb4934;--yesil:#b8bb26;--sari:#fabd2f;--mavi:#83a598;--aqua:#8ec07c;--turuncu:#fe8019}
*{box-sizing:border-box}
body{margin:0;background:var(--bg0h);color:var(--fg);
font:14px/1.5 ui-monospace,"JetBrains Mono","SF Mono",Menlo,"DejaVu Sans Mono",monospace}
header{display:flex;align-items:center;gap:14px;padding:10px 16px;border-bottom:1px solid var(--bg2)}
.marka{color:var(--sari);font-weight:700;font-size:19px;letter-spacing:.5px}
.alt{color:var(--fg4)}
.cip{margin-left:auto;padding:2px 10px;border:1px solid var(--yesil);color:var(--yesil)}
.cip.cpu{border-color:var(--kirmizi);color:var(--kirmizi)}
main{display:grid;grid-template-columns:minmax(0,1fr) 460px;gap:16px;padding:16px}
.kutu{border:1px solid var(--bg2);position:relative;padding:16px 12px 10px;margin-bottom:16px}
.kutu>.b{position:absolute;top:-10px;left:10px;background:var(--bg0h);padding:0 6px;color:var(--fg4)}
img#akis{width:100%;max-height:calc(100vh - 130px);object-fit:contain;display:block;background:#000}
.s{display:flex;justify-content:space-between;padding:2px 0}
.e{color:var(--fg4)} .v{font-variant-numeric:tabular-nums}
.aqua{color:var(--aqua)} .mavi{color:#7aa7ff} .sari{color:var(--sari)} .yesil{color:var(--yesil)}
canvas{width:100%;height:56px;display:block;margin-top:6px}
footer{color:var(--gri);padding:0 16px 16px;font-size:12px}
button{background:none;border:1px solid var(--bg2);color:var(--fg4);font:inherit;padding:2px 10px;cursor:pointer}
/* yonga */
svg#yonga{width:100%;display:block}
svg text{font-family:inherit}
.blok{stroke:#504945;stroke-width:1.2;transition:fill .4s}
.pasif{fill:#2a2827;stroke:#3c3836}
.pasif+text,.pt{fill:#665c54}
.kizgin{animation:titre var(--hiz,.5s) ease-in-out infinite alternate}
@keyframes titre{from{filter:brightness(1)}to{filter:brightness(1.35) saturate(1.2)}}
.akim{stroke-dasharray:6 6;animation:ak 0.6s linear infinite}
@keyframes ak{to{stroke-dashoffset:-12}}
.dugum{display:flex;align-items:baseline;gap:10px;margin:8px 0 2px}
.dugum .n{font-size:30px;font-weight:700;color:var(--yesil);font-variant-numeric:tabular-nums}
.yol{display:flex;height:16px;margin:4px 0 2px;background:var(--bg1)}
.yol>i{display:block;height:100%;transition:width .4s}
.lej{display:flex;gap:12px;flex-wrap:wrap;font-size:12px;color:var(--fg4)}
.lej b{display:inline-block;width:10px;height:10px;margin-right:5px;vertical-align:-1px}
.kaynak{font-size:11px;color:var(--gri);margin-top:6px}
@media(max-width:1100px){main{grid-template-columns:1fr}}
</style></head><body>
<header><span class="marka">HATGÖZ</span>
<span class="alt">sualtı boru hattı bölütleme · T3 Gemstone O1 · TI AM67A</span>
<span id="cip" class="cip">● C7x + MMA · TIDL · INT8</span>
<button onclick="document.getElementById('akis').requestFullscreen()">tam ekran</button></header>
<main>
<div class="kutu"><span class="b">canlı görüntü</span><img id="akis" src="/akis" alt="canlı akış"></div>
<div>
 <div class="kutu"><span class="b">yonga: model nerede çalışıyor</span>
 <svg id="yonga" viewBox="0 0 440 300" xmlns="http://www.w3.org/2000/svg">
  <defs>
   <pattern id="izgara" width="10" height="10" patternUnits="userSpaceOnUse">
    <path d="M10 0H0V10" fill="none" stroke="#2e2c2b" stroke-width="1"/></pattern>
   <filter id="parilti" x="-40%" y="-40%" width="180%" height="180%"><feGaussianBlur stdDeviation="9"/></filter>
   <marker id="ok" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
    <path d="M0 0L10 5L0 10z" fill="#8ec07c"/></marker>
  </defs>
  <rect x="6" y="6" width="428" height="288" rx="12" fill="#32302f" stroke="#504945"/>
  <g id="bacak"></g>
  <rect x="26" y="26" width="388" height="248" rx="4" fill="#1d2021" stroke="#665c54"/>
  <rect x="26" y="26" width="388" height="248" rx="4" fill="url(#izgara)"/>
  <text x="38" y="46" fill="#fabd2f" font-size="13" font-weight="700">TI AM67A</text>
  <text x="112" y="46" fill="#7c6f64" font-size="10">J722S · şematik, ölçekli değil</text>

  <!-- A53 kumesi -->
  <rect x="36" y="58" width="158" height="110" rx="3" fill="none" stroke="#504945" stroke-dasharray="3 3"/>
  <text x="42" y="72" fill="#a89984" font-size="10">Arm Cortex-A53 ×4</text>
  <g id="a53g"></g>

  <!-- C7x #1 -->
  <rect id="c7x1p" x="206" y="58" width="198" height="110" rx="4" fill="#cc241d" opacity="0" filter="url(#parilti)"/>
  <rect id="c7x1" class="blok" x="206" y="58" width="198" height="110" rx="4" fill="#3c3836"/>
  <rect x="330" y="96" width="66" height="62" rx="3" fill="#1d2021" fill-opacity=".35" stroke="#ebdbb2" stroke-opacity=".25"/>
  <text x="363" y="124" fill="#ebdbb2" font-size="12" text-anchor="middle" font-weight="700">MMA</text>
  <text x="363" y="140" fill="#ebdbb2" font-size="8" text-anchor="middle" opacity=".8">matris</text>
  <text x="214" y="74" fill="#ebdbb2" font-size="12" font-weight="700">C7x #1 DSP</text>
  <text id="c7x1y" x="214" y="120" fill="#ebdbb2" font-size="34" font-weight="700">-</text>
  <text id="c7x1a" x="214" y="140" fill="#ebdbb2" font-size="10" opacity=".85">meşgul</text>
  <text id="c7x1m" x="214" y="158" fill="#ebdbb2" font-size="11">-</text>

  <!-- C7x #2 -->
  <rect id="c7x2" class="blok" x="206" y="178" width="150" height="48" rx="4" fill="#2a2827"/>
  <text x="214" y="196" fill="#a89984" font-size="11" font-weight="700">C7x #2 DSP + MMA</text>
  <text id="c7x2t" x="214" y="214" fill="#7c6f64" font-size="10">-</text>

  <!-- kullanilmayan bloklar -->
  <rect class="blok pasif" x="36" y="178" width="76" height="48" rx="3"/><text class="pt" x="74" y="200" font-size="10" text-anchor="middle">GPU</text>
  <text class="pt" x="74" y="214" font-size="8" text-anchor="middle">kullanılmıyor</text>
  <rect class="blok pasif" x="118" y="178" width="76" height="48" rx="3"/><text class="pt" x="156" y="200" font-size="10" text-anchor="middle">VPAC · ISP</text>
  <text class="pt" x="156" y="214" font-size="8" text-anchor="middle">kullanılmıyor</text>

  <!-- DDR -->
  <rect class="blok" x="36" y="236" width="368" height="28" rx="3" fill="#282828"/>
  <text x="44" y="254" fill="#a89984" font-size="10">MSMC · DDR denetleyici · LPDDR4 4 GB</text>
  <text id="ddrt" x="396" y="254" fill="#83a598" font-size="10" text-anchor="end"></text>

  <!-- veri akisi -->
  <path id="f1" class="akim" d="M194 113H204" stroke="#8ec07c" stroke-width="2" marker-end="url(#ok)"/>
  <path id="f2" class="akim" d="M398 236V170" stroke="#83a598" stroke-width="2" marker-end="url(#ok)"/>
  <path id="f3" class="akim" d="M115 168V234" stroke="#83a598" stroke-width="1.5" marker-end="url(#ok)"/>
  <text x="362" y="200" fill="#83a598" font-size="8">ağırlık</text>
  <text x="362" y="211" fill="#83a598" font-size="8">aktiv.</text>
 </svg>
 <div class="dugum"><span class="n" id="dn">-</span><span id="dt" class="e">ONNX düğümü C7x'te</span></div>
 <div class="s"><span class="e">CPU'ya düşen düğüm</span><span class="v yesil" id="dcpu">-</span></div>
 <div class="s"><span class="e">TIDL subgraph</span><span class="v" id="dsg">-</span></div>
 <div style="margin-top:8px" class="e">bir karenin yolu</div>
 <div class="yol"><i id="y1" style="background:#d79921"></i><i id="y2" style="background:#83a598"></i><i id="y3" style="background:#fb4934"></i><i id="y4" style="background:#665c54"></i></div>
 <div class="lej"><span><b style="background:#d79921"></b>A53 ön işleme <span id="l1" class="v">-</span></span>
  <span><b style="background:#83a598"></b>DDR kopya <span id="l2" class="v">-</span></span>
  <span><b style="background:#fb4934"></b>C7x ağ <span id="l3" class="v">-</span></span>
  <span><b style="background:#665c54"></b>diğer <span id="l4" class="v">-</span></span></div>
 <div class="kaynak" id="kaynak">-</div>
 </div>

 <div class="kutu"><span class="b" id="hb">hızlandırıcı</span>
  <div class="s"><span class="e" id="ce">çıkarım (C7x)</span><span class="v aqua" id="cik">-</span></div>
  <div class="s"><span class="e">çıkarım p95</span><span class="v" id="p95">-</span></div>
  <div class="s"><span class="e">hat hızı</span><span class="v" id="fps">-</span></div>
  <div class="s"><span class="e">kamera</span><span class="v" id="kfps">-</span></div>
  <div class="s"><span class="e">kart içi gecikme</span><span class="v" id="gec">-</span></div>
  <canvas id="g" width="600" height="112"></canvas>
 </div>
 <div class="kutu"><span class="b">sahne ve sistem</span>
  <div class="s"><span class="e">boru alanı</span><span class="v mavi" id="alan">-</span></div>
  <div class="s"><span class="e">hat açısı (dikeye göre)</span><span class="v sari" id="aci">-</span></div>
  <div class="s"><span class="e">merkeze uzaklık</span><span class="v sari" id="uz">-</span></div>
  <div class="s"><span class="e">SoC sıcaklığı</span><span class="v" id="sic">-</span></div>
  <div class="s"><span class="e">işlenen kare · süre</span><span class="v" id="kare">-</span></div>
 </div>
</div></main>
<footer>Bütün çıkarım T3 Gemstone O1 üzerinde yapılır; bu bilgisayar yalnızca görüntüler.
Mavi: modelin boru dediği pikseller · sarı: hattın yönü · turuncu: merkezden hatta dik uzaklık.
Yonga çizimi şematiktir; renkler canlı ölçümdür.</footer>
<script>
const $=i=>document.getElementById(i);
const f=(v,n,s)=>v==null?'-':v.toFixed(n).replace('.',',')+s;
const NS='http://www.w3.org/2000/svg';
function el(ad,o,ust){const e=document.createElementNS(NS,ad);for(const k in o)e.setAttribute(k,o[k]);ust.appendChild(e);return e}
// paket kenarindaki bacaklar
(function(){const g=$('bacak');for(let i=0;i<26;i++){const x=24+i*15.4;
 el('rect',{x:x,y:1,width:7,height:8,fill:'#b57614',opacity:.7},g);el('rect',{x:x,y:291,width:7,height:8,fill:'#b57614',opacity:.7},g)}
 for(let i=0;i<17;i++){const y=24+i*15.6;el('rect',{x:1,y:y,width:8,height:7,fill:'#b57614',opacity:.7},g);el('rect',{x:431,y:y,width:8,height:7,fill:'#b57614',opacity:.7},g)}})();
// A53 cekirdekleri
const A53=[];(function(){const g=$('a53g');for(let i=0;i<4;i++){const x=44+(i%2)*74,y=80+Math.floor(i/2)*44;
 const r=el('rect',{x:x,y:y,width:68,height:38,rx:3,class:'blok',fill:'#3c3836'},g);
 el('text',{x:x+6,y:y+14,fill:'#ebdbb2','font-size':10},g).textContent='A53 #'+i;
 const t=el('text',{x:x+6,y:y+31,fill:'#ebdbb2','font-size':13,'font-weight':700},g);t.textContent='-';A53.push([r,t])}})();
// isi renk olcegi: soguk koyu -> sari -> turuncu -> kirmizi (gruvbox)
const DUR=[[0,[60,56,54]],[25,[121,116,14]],[50,[215,153,33]],[75,[214,93,14]],[90,[204,36,29]],[100,[251,73,52]]];
function isi(p){p=Math.max(0,Math.min(100,p||0));for(let i=1;i<DUR.length;i++){if(p<=DUR[i][0]){const[a,ca]=DUR[i-1],[b,cb]=DUR[i],t=(p-a)/(b-a);
 return 'rgb('+ca.map((c,j)=>Math.round(c+(cb[j]-c)*t)).join(',')+')'}}return 'rgb(251,73,52)'}
function kizdir(r,p){r.setAttribute('fill',isi(p));if(p>70){r.classList.add('kizgin');r.style.setProperty('--hiz',(0.15+0.6*(100-p)/30)+'s')}else r.classList.remove('kizgin')}
function cizgi(g){const c=$('g'),x=c.getContext('2d');x.clearRect(0,0,c.width,c.height);
 if(!g||g.length<3)return;const lo=Math.min(...g),hi=Math.max(...g)+1e-6,n=g.length;
 x.strokeStyle='#504945';x.beginPath();x.moveTo(0,c.height-1);x.lineTo(c.width,c.height-1);x.stroke();
 x.strokeStyle='#8ec07c';x.lineWidth=2;x.beginPath();
 const x0=110;g.forEach((v,i)=>{const px=x0+i*(c.width-1-x0)/(n-1),py=c.height-6-(c.height-12)*(v-lo)/(hi-lo);i?x.lineTo(px,py):x.moveTo(px,py)});x.stroke();
 x.fillStyle='#a89984';x.font='20px monospace';x.fillText(hi.toFixed(1)+' ms',4,22);x.fillText(lo.toFixed(1)+' ms',4,c.height-10)}
async function yenile(){try{const d=await (await fetch('/durum',{cache:'no-store'})).json();
 const perf=d.c7x_perf||{};
 if(d.cpu){$('cip').textContent='● CPU · TEST KİPİ · C7x kullanılmıyor';$('cip').className='cip cpu';$('ce').textContent='çıkarım (CPU)';$('hb').textContent='CPU · TEST'}
 // C7x #1
 const y1=perf['1']!=null?perf['1']:(d.cpu?0:d.c7x_doluluk);
 kizdir($('c7x1'),y1);$('c7x1p').setAttribute('opacity',y1==null?0:Math.max(0,(y1-40)/60)*0.9);
 $('c7x1y').textContent=y1==null?'-':'%'+Math.round(y1);
 $('c7x1a').textContent=perf['1']!=null?'yük (perf_stats)':'meşgul';
 $('c7x1m').textContent=d.c7x_islem_ms==null?(d.cpu?'CPU kipi: C7x boşta':'-'):'ağ '+f(d.c7x_islem_ms,1,' ms/kare');
 // C7x #2
 if(perf['2']!=null){kizdir($('c7x2'),perf['2']);$('c7x2t').textContent='yük %'+Math.round(perf['2'])+' (perf_stats)'}
 else{$('c7x2t').textContent=(d.cekirdek_sayisi||1)>1?'çok çekirdek kipi':'boşta (num_cores 1)'}
 // A53
 (d.a53_cekirdek||[]).slice(0,4).forEach((v,i)=>{kizdir(A53[i][0],v);A53[i][1].textContent='%'+Math.round(v)});
 // akis oklari
 const akt=y1!=null&&y1>1;['f1','f2','f3'].forEach(i=>$(i).style.animationPlayState=akt?'running':'paused');
 $('ddrt').textContent=d.ddr_mb==null?'':f(d.ddr_mb,1,' MB / kare');
 // dugumler: TIDL'in oturum acilirken yazdigi satirdan
 if(d.dugum){$('dn').textContent=d.dugum.c7x+' / '+d.dugum.toplam;$('dcpu').textContent=String(d.dugum.toplam-d.dugum.c7x);
  $('dt').textContent="ONNX düğümü C7x'te"}
 else if(!d.cpu){$('dn').textContent=d.subgraph?'✓':'-';$('dt').textContent='TIDL düğüm sayısı günlükte bulunamadı'}
 $('dsg').textContent=d.subgraph==null?'-':d.subgraph;
 // kare yolu
 const on=d.on_isleme_ms||0,ko=d.c7x_kopya_ms||0,ag=d.c7x_islem_ms||0,top=Math.max(d.cikarim_ms||0,ko+ag)+on;
 const di=Math.max(0,top-on-ko-ag);
 if(top>0){[[on,'y1','l1'],[ko,'y2','l2'],[ag,'y3','l3'],[di,'y4','l4']].forEach(([v,b,l])=>{$(b).style.width=(100*v/top)+'%';$(l).textContent=f(v,1,' ms')})}
 const dz=d.derleme||{};
 $('kaynak').textContent='ölçüm: TI onnxruntime get_TI_benchmark_data() · /proc/stat'+(d.c7x_perf?' · perf_stats':'')+
  (dz.tidl?' · derleme: edgeai-tidl-tools '+dz.tidl+', INT8'+(dz.olcek!=null?', ölçek tipi '+dz.olcek:'')+(dz.kare?', '+dz.kare+' kalibrasyon karesi':''):'');
 // diger kutular
 $('cik').textContent=f(d.cikarim_ms,1,' ms');$('p95').textContent=f(d.cikarim_p95_ms,1,' ms');
 $('fps').textContent=f(d.hat_fps,1,' fps');$('kfps').textContent=f(d.kamera_fps,1,' fps');
 $('gec').textContent=f(d.kart_gecikme_ms,0,' ms');$('alan').textContent=f(d.alan,1,' %');
 $('aci').textContent=d.aci==null?'-':(d.aci>0?'+':'')+f(d.aci,1,'°');
 $('uz').textContent=d.uzaklik==null?'-':f(100*d.uzaklik,1,' %');
 $('sic').textContent=f(d.sicaklik,0,' °C');
 $('kare').textContent=d.kare+' · '+(d.sure_sn==null?'-':new Date(d.sure_sn*1000).toISOString().substr(11,8));
 cizgi(d.gecmis)}catch(e){}}
setInterval(yenile,500);yenile();
$('akis').onerror=function(){const im=this;im.onerror=null;
 (function cek(){im.onload=()=>setTimeout(cek,0);im.onerror=()=>setTimeout(cek,500);im.src='/kare.jpg?t='+Date.now()})()};
</script></body></html>
"""


def sunucu_kur(port, p, dur):
    SINIR = "hatgozkare"

    class Isleyici(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *a):
            pass

        def _gonder(self, govde, tur):
            self.send_response(200)
            self.send_header("Content-Type", tur)
            self.send_header("Content-Length", str(len(govde)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(govde)

        def do_GET(self):
            yol = self.path.split("?")[0]
            try:
                if yol in ("/", "/index.html"):
                    self._gonder(SAYFA.encode("utf-8"), "text/html; charset=utf-8")
                elif yol == "/durum":
                    with p.kosul:
                        d = dict(p.durum)
                    self._gonder(json.dumps(d).encode(), "application/json")
                elif yol == "/kare.jpg":
                    with p.kosul:
                        p.kosul.wait_for(lambda: p.jpeg is not None or dur.is_set(), timeout=2)
                        j = p.jpeg
                    if j is None:
                        self.send_error(503)
                    else:
                        self._gonder(j, "image/jpeg")
                elif yol == "/akis":
                    self.send_response(200)
                    self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={SINIR}")
                    self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    son = -1
                    while not dur.is_set():
                        with p.kosul:
                            p.kosul.wait_for(lambda: p.jpeg_no != son or dur.is_set(), timeout=1.0)
                            if p.jpeg is None or p.jpeg_no == son:
                                continue
                            j, son = p.jpeg, p.jpeg_no
                        self.wfile.write(f"--{SINIR}\r\nContent-Type: image/jpeg\r\n"
                                         f"Content-Length: {len(j)}\r\n\r\n".encode())
                        self.wfile.write(j)
                        self.wfile.write(b"\r\n")
                else:
                    self.send_error(404)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    class Sunucu(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    s = Sunucu(("0.0.0.0", port), Isleyici)
    threading.Thread(target=s.serve_forever, name="http", daemon=True).start()
    return s


def ip_adresleri():
    adresler = []
    try:
        adresler = subprocess.run(["hostname", "-I"], capture_output=True, text=True,
                                  timeout=2).stdout.split()
    except Exception:
        pass
    if not adresler:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("10.255.255.255", 1))
            adresler = [s.getsockname()[0]]
            s.close()
        except Exception:
            adresler = ["<kart-ip>"]
    return [a for a in adresler if ":" not in a] or ["<kart-ip>"]


# --------------------------------------------------------------------------- ana akış


def arguman_al():
    ap = argparse.ArgumentParser(description="HATGÖZ canlı demo: kamera -> C7x -> mavi boru maskesi")
    ap.add_argument("--kaynak", default="/dev/video2",
                    help="/dev/videoN, N, ağ akışı (http://, rtsp://), video dosyası "
                         "ya da görüntü klasörü (test)")
    ap.add_argument("--genislik", type=int, default=1280)
    ap.add_argument("--yukseklik", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--onnx", default=VARSAYILAN_ONNX)
    ap.add_argument("--artifacts", default=VARSAYILAN_ARTIFACTS)
    ap.add_argument("--cpu", action="store_true", help="C7x yerine CPU (yalnızca geliştirme)")
    ap.add_argument("--port", type=int, default=8080, help="0 = web sunucusu kapalı")
    ap.add_argument("--kalite", type=int, default=80, help="yayın JPEG kalitesi")
    ap.add_argument("--alfa", type=float, default=0.5, help="mavi dolgunun saydamlığı")
    ap.add_argument("--renk", choices=("canli", "gruvbox"), default="canli",
                    help="boru etiketinin mavisi: doygun (varsayılan) ya da gruvbox")
    ap.add_argument("--min-bilesen", type=int, default=0,
                    help="512x512 ölçeğinde bundan küçük lekeleri at (0 = kapalı)")
    ap.add_argument("--hat-yok", action="store_true", help="hat yönü çizgisini çizme")
    ap.add_argument("--kaydet", default=None, help="işlenmiş görüntüyü .avi olarak kaydet")
    ap.add_argument("--pencere", action="store_true", help="kartın kendi ekranında da göster")
    ap.add_argument("--c7x-yuk", nargs="?", const="auto", default=None, metavar="PERF_STATS",
                    help="TI perf_stats ile iki C7x çekirdeğinin yükünü de oku (yol ya da otomatik). "
                         "Verilmese de C7x meşguliyeti TI ORT zaman damgalarından ölçülür.")
    ap.add_argument("--sure", type=float, default=0, help="saniye sonra dur (0 = sınırsız)")
    ap.add_argument("--zorla", action="store_true", help="rpmsg ön kontrolünü uyarıya çevir")
    return ap.parse_args()


def main():
    a = arguman_al()
    on_kontrol(a)

    dur = threading.Event()
    p = Paylasim()
    signal.signal(signal.SIGTERM, lambda *_: dur.set())

    # 1) çıkarım oturumu, kamera açılmadan önce: hata varsa hızlı düşsün
    print("çıkarım oturumu açılıyor ..." + (" (CPU)" if a.cpu else " (TIDL, C7x)"))
    cik = Cikarim(a, p, dur)
    cik.start()
    cik.hazir.wait(180)
    if cik.hata is not None or not cik.hazir.is_set():
        msj = str(cik.hata) if cik.hata else "zaman aşımı"
        print(f"\nOturum açılamadı: {msj}")
        if "Create state" in msj or "IPC" in msj:
            print("  C7x ile IPC kurulamadı. Kartı yeniden başlat ve ilk denemeyi root ile yap.")
        sys.exit(1)
    print(f"bağlı sağlayıcılar: {cik.saglayicilar}")

    # 2) kamera
    kam = Kamera(a, p, dur)
    try:
        kam.ac()
    except RuntimeError as e:
        dur.set()
        cik.join(5)
        sys.exit(str(e))
    print(f"kaynak: {a.kaynak}  ({kam.aciklama})")
    kam.start()

    sistem = Sistem(dur, perf_stats_bul(a.c7x_yuk))
    if a.c7x_yuk and not sistem.perf_yolu:
        print("UYARI: perf_stats bulunamadı, C7x yükü gösterilmeyecek.")
    sistem.start()

    sunucu = None
    if a.port:
        sunucu = sunucu_kur(a.port, p, dur)
        for ip in ip_adresleri():
            print(f"izle:  http://{ip}:{a.port}")

    cizici = Cizici(a)
    hud = None
    yazici = None
    gecmis = deque(maxlen=60)
    tum_cikarim = []
    c7x_pencere = deque()          # (bitiş zamanı, C7x işlem ms): son 2 saniye
    ti_son = deque(maxlen=30)
    derleme = {}
    try:
        with open(os.path.join(a.artifacts, "hatgoz_derleme.json"), encoding="utf-8") as f:
            derleme = json.load(f)
    except Exception:  # noqa: BLE001
        pass
    sec = derleme.get("secenekler") or {}
    derleme_ozet = {"tidl": derleme.get("edgeai_tidl_tools"),
                    "olcek": sec.get("advanced_options:quantization_scale_type"),
                    "kare": len(derleme.get("kalibrasyon_kareleri") or []) or None}
    cekirdek_sayisi = 1
    for k, v in (derleme.get("secenekler") or derleme.get("options") or {}).items():
        if k.endswith("num_cores"):
            cekirdek_sayisi = int(v)
    cizim_t = deque(maxlen=60)
    son, baslangic = 0, time.monotonic()
    son_gecikme = None
    print("çalışıyor. Durdurmak için Ctrl+C.\n")

    try:
        while not dur.is_set():
            with p.kosul:
                p.kosul.wait_for(lambda: p.sonuc_no != son or dur.is_set(), timeout=0.5)
                if dur.is_set():
                    break
                if p.sonuc_no == son:
                    if not cik.is_alive() or not kam.is_alive():
                        p.hata = p.hata or "bir iş parçacığı durdu"
                        break
                    continue
                (kare, d, t_kare, on_ms, cik_ms, ti), son = p.sonuc, p.sonuc_no

            out, alan, hat = cizici.ciz(kare, d)
            H, W = out.shape[:2]
            if hud is None or hud.W != W or hud.H != H:
                hud = Gosterge(W, H, a.cpu, kam.aciklama)
            gecmis.append(cik_ms)
            tum_cikarim.append(cik_ms)
            simdi = time.monotonic()
            cizim_t.append(simdi)
            hat_fps = (len(cizim_t) - 1) / (cizim_t[-1] - cizim_t[0]) if len(cizim_t) > 2 else None
            c7x_ort = (sum(sistem.c7x.values()) / len(sistem.c7x)) if sistem.c7x else None
            # C7x meşguliyeti: son 2 sn'de TIDL subgraph'ının C7x'te işlemde geçirdiği süre / 2 sn
            doluluk = None
            if ti:
                ti_son.append(ti)
                c7x_pencere.append((simdi, ti["islem_ms"]))
                while c7x_pencere and simdi - c7x_pencere[0][0] > 2.0:
                    c7x_pencere.popleft()
                aralik = min(2.0, simdi - baslangic)
                if aralik > 0.3:
                    doluluk = min(100.0, 100.0 * sum(v for _, v in c7x_pencere) / 1e3 / aralik)

            def ort(anahtar):
                v = [t[anahtar] for t in ti_son if t.get(anahtar) is not None]
                return float(np.mean(v)) if v else None
            durum = {
                "cpu": a.cpu,
                "saglayici": cik.saglayicilar[0] if cik.saglayicilar else None,
                "cikarim_ms": float(np.mean(gecmis)),
                "cikarim_p95_ms": float(np.percentile(gecmis, 95)),
                "on_isleme_ms": on_ms,
                "hat_fps": hat_fps,
                "kamera_fps": kam.fps(),
                "alan": alan,
                "aci": hat["aci"] if hat else None,
                "uzaklik": hat["uzaklik"] if hat else None,
                "a53": sistem.a53,
                "c7x": c7x_ort,
                "c7x_perf": dict(sistem.c7x) if sistem.c7x else None,
                "c7x_doluluk": doluluk,
                "c7x_islem_ms": ort("islem_ms"),
                "c7x_kopya_ms": ort("kopya_ms"),
                "tidl_toplam_ms": ort("toplam_ms"),
                "ddr_mb": ort("ddr_mb"),
                "dugum": cik.dugum,
                "subgraph": (cik.dugum or {}).get("subgraph") or (ti_son[-1]["subgraph"] if ti_son else None),
                "cekirdek_sayisi": cekirdek_sayisi,
                "a53_cekirdek": [round(v, 1) for v in sistem.a53_cekirdek],
                "derleme": derleme_ozet,
                "sicaklik": sistem.sicaklik,
                "kare": len(tum_cikarim),
                "sure_sn": simdi - baslangic,
                "gecmis": [round(v, 2) for v in gecmis],
            }
            durum["kart_gecikme_ms"] = son_gecikme
            hud.guncelle({**durum, "_gecmis": list(gecmis),
                          "c7x": sistem.c7x or ({"1": doluluk} if doluluk is not None else {})})
            hud.uygula(out)
            ok, jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, a.kalite])
            # kameradan dönüşten yayına hazır JPEG'e kadar, kartın içinde geçen süre
            son_gecikme = (time.monotonic() - t_kare) * 1e3
            durum["kart_gecikme_ms"] = son_gecikme
            if ok:
                yayinla(p, jpeg=jpg.tobytes(), jpeg_no=p.jpeg_no + 1, durum=durum)
            if a.kaydet:
                if yazici is None:
                    yazici = cv2.VideoWriter(a.kaydet, cv2.VideoWriter_fourcc(*"MJPG"), 15, (W, H))
                yazici.write(out)
            if a.pencere:
                cv2.imshow("HATGOZ", out)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if len(tum_cikarim) % 100 == 0:
                print(f"  {len(tum_cikarim):6d} kare   çıkarım {durum['cikarim_ms']:6.1f} ms   "
                      f"hat {hat_fps or 0:5.1f} fps   boru %{alan:5.1f}   "
                      f"A53 %{sistem.a53 or 0:4.1f}")
            if a.sure and simdi - baslangic > a.sure:
                break
    except KeyboardInterrupt:
        pass
    finally:
        dur.set()
        with p.kosul:
            p.kosul.notify_all()
        cik.join(10)
        kam.kapat()
        sistem.kapat()
        if sunucu:
            sunucu.shutdown()
        if yazici is not None:
            yazici.release()
        if a.pencere:
            cv2.destroyAllWindows()

    if p.hata:
        print(f"\nDurdu: {p.hata}")
    if tum_cikarim:
        g = np.asarray(tum_cikarim[3:] or tum_cikarim)
        print(f"\nözet: {len(tum_cikarim)} kare   çıkarım ort {g.mean():.2f} ms   "
              f"p95 {np.percentile(g, 95):.2f} ms   "
              f"({'CPU' if a.cpu else 'C7x + MMA'})")


if __name__ == "__main__":
    main()
