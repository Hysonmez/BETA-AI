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

Tarayıcıda F tam ekran, S kare indirme, boşluk görüntüyü ve paneli dondurma.
Bu kontroller karttaki çıkarımı ve AVI kaydını durdurmaz.
Eski ayrıntılı video göstergesi için --hud ayrintili ekleyin.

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
    # 800 nokta: cv2.fitLine'ın Huber kipi nokta sayısıyla doğrusal yavaşlıyor; 4000 nokta
    # A53'te kare başına onlarca ms tutup demo döngüsünü kısıyordu.  Sentetik 300 maskede
    # 800 nokta 4000 noktayla aynı açı hatasını verdi (medyan 0,46°), 5 kat hızlı.
    adim = max(1, len(xs) // 800)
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


class AyrintiliGosterge:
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


class Gosterge:
    """Kayıtta da görünen tek satırlık gösterge. Yalnızca küçük bir alanı işler."""

    def __init__(self, W, H, cpu_kipi, kaynak_aciklama):
        self.W, self.H, self.cpu = W, H, cpu_kipi
        self.olcek = min(W / 1280, H / 720)
        self.font = font_bul(True, max(8, int(17 * self.olcek)))
        self.son = 0.0
        self.panel = None

    def guncelle(self, d):
        simdi = time.monotonic()
        if self.panel is not None and simdi - self.son < 0.25:
            return
        self.son = simdi
        self.baslik = "CPU · TEST KİPİ" if self.cpu else "C7x + MMA · TIDL"
        if d.get("ornek"):
            self.baslik = "SİMÜLASYON"
        self.renk = "#ff8585" if self.cpu else "#68ecd5"
        ms, fps = d.get("cikarim_ms"), d.get("hat_fps")
        self.yazi = f"{ms:.1f} ms" if ms is not None else "..."
        if fps is not None:
            self.yazi += f"   {fps:.1f} fps"
        if d.get("aci") is not None:
            self.yazi += f"   {d['aci']:+.1f}°"
        self.yazi = self.yazi.replace(".", ",")
        if not self.font:
            return
        k = max(3, int(12 * self.olcek))
        def genislik(t):
            return self.font.getbbox(t)[2] if hasattr(self.font, "getbbox") else self.font.getsize(t)[0]
        bol = 2 * k + genislik(self.baslik)
        h = 2 * k + self.font.size
        w = min(self.W, bol + 2 * k + genislik(self.yazi))
        im = Image.new("RGB", (w, h), "#07131e")
        dr = ImageDraw.Draw(im)
        dr.text((k, k * .75), self.baslik, fill=self.renk, font=self.font)
        dr.line((bol, k, bol, h - k), fill="#475e70", width=max(1, int(self.olcek)))
        dr.text((bol + k, k * .75), self.yazi, fill="#f1f7ff", font=self.font)
        self.panel = np.asarray(im)[:, :, ::-1].copy()

    def uygula(self, out):
        m = max(2, int(self.olcek * 20))
        if self.panel is not None:
            m = max(0, min(m, self.W - self.panel.shape[1], self.H - self.panel.shape[0]))
            AyrintiliGosterge._harmanla(out, self.panel, m, self.H - m - self.panel.shape[0], .85)
        else:
            yazi = (self.baslik + " | " + self.yazi).translate(TR_ASCII)
            olcek = max(.25, .55 * self.olcek)
            p = (m, self.H - m)
            cv2.putText(out, yazi, p, cv2.FONT_HERSHEY_SIMPLEX, olcek, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, yazi, p, cv2.FONT_HERSHEY_SIMPLEX, olcek, hex_bgr(self.renk), 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- web


SAYFA = r"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>HATGÖZ · Hat takibi</title>
<style>
:root{color-scheme:dark;--bg:#090e14;--card:#101821;--line:#25323e;--dim:#9aaebf;--text:#edf4f9;--teal:#4de1c6;--blue:#669dff;--yellow:#ffca54;--mono:ui-monospace,"SFMono-Regular",Consolas,"Liberation Mono",monospace}
*{box-sizing:border-box}
body{margin:0;color:var(--text);background:var(--bg);font:14px/1.4 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}
[hidden]{display:none!important}
button{font:inherit;color:inherit;cursor:pointer;border:0;background:transparent;padding:0}
button:focus-visible{outline:2px solid var(--teal);outline-offset:3px}
svg{display:block}
.icon{width:19px;height:19px;fill:none;stroke:currentColor;stroke-width:1.75;stroke-linecap:round;stroke-linejoin:round;flex:none}
.wrap{width:min(95%,1510px);margin:auto}
header{border-bottom:1px solid var(--line);background:#0d141c}
.row,nav,button,.brand,.badge,.legend,.pair,.pill,.title,.actions{display:flex;align-items:center;gap:10px}
.row{justify-content:space-between}
header .wrap{min-height:72px;display:grid;align-items:center;grid-template-columns:1fr auto 1fr;gap:16px}
.brand{font-size:22px;letter-spacing:1px;font-weight:800;line-height:1}
.brand svg{width:41px;color:var(--teal)}
.brand small{font-weight:400;letter-spacing:0;font-size:14px;padding:4px 0 4px 17px;border-left:1px solid #354351;margin-left:7px}
small,.muted,.legend,.label,.pair,.telem{color:var(--dim);font-size:13px}
nav{height:100%;gap:24px}
nav button{position:relative;justify-content:center;height:100%;color:var(--dim);font-weight:600;padding:0 6px;gap:8px}
nav button[aria-pressed=true]{color:var(--teal)}
nav button[aria-pressed=true]:after{content:'';height:2px;background:var(--teal);position:absolute;inset:auto 0 0}
nav button:hover{color:white}
#mode{justify-self:end;gap:8px;font-size:13px;font-weight:600}
#mode .icon{color:var(--teal)}
#mode .muted{font-weight:400}
#mode.cpu,#mode.cpu .icon,#mode.cpu small{color:#ff7a80}
main.wrap{margin-top:clamp(16px,1.6vw,28px);margin-bottom:20px}
.grid{display:grid;grid-template-columns:minmax(0,2.35fr) minmax(346px,1fr);gap:18px}
.card{border-radius:15px;border:1px solid var(--line);background:var(--card);overflow:hidden;min-width:0}
.panel{padding:21px 23px}
.title{font-size:16px;letter-spacing:-.25px;font-weight:600;margin:0}
.title .icon{color:var(--teal);width:20px;height:20px}
.video{display:flex;flex-direction:column}
#stage{position:relative;background:#03090d;aspect-ratio:16/9;isolation:isolate;overflow:hidden}
#stage:fullscreen,#stage.full{width:100vw;height:100dvh;border-radius:0}
#stage.full{position:fixed;inset:0;z-index:20}
#akis,#frozen{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;display:block}
#stage:after{content:"";position:absolute;inset:0;background:linear-gradient(#0005,transparent 19%);pointer-events:none}
#stateBox{position:absolute;inset:0;display:grid;place-content:center;background:#07131dd9;color:#d4e6f0;font-weight:500}
.tools{position:absolute;inset:16px 16px auto;z-index:2;gap:6px}
.pill,.actions button{border:1px solid #ffffff25;border-radius:9px;background:#06111cce;color:white;height:36px;font-size:13px;backdrop-filter:blur(8px)}
.pill{padding:0 13px;gap:10px}
#state{font-weight:650}
#clock{font:13px var(--mono);border-left:1px solid #ffffff4a;padding-left:10px}
.dot{border-radius:100%;background:currentColor;width:7px;height:7px;display:inline-block;box-shadow:0 0 0 4px #ffffff0a;flex:none}
.actions{gap:6px}
.actions button{width:36px;justify-content:center}
.actions button:hover,.actions button.on{background:#1a3845}
.actions button:disabled{opacity:.5;cursor:default}
.foot{padding:0 20px;min-height:52px;flex:1;flex-wrap:wrap}
.legend{gap:18px}
.legend span,.pair,.badge{display:inline-flex;align-items:center;gap:8px}
.legend i,.key{display:inline-block;width:10px;height:10px;background:var(--blue);border-radius:2px}
.legend .axis{background:var(--yellow);height:3px;width:15px}
.legend .off{background:#ff9244;height:2px;width:14px}
.legend .icon{height:15px;width:15px;color:white}
.telem{font:12px var(--mono)}
aside{display:grid;grid-template-rows:auto 1fr;gap:18px;min-width:0}
.badge{font-size:12px;font-weight:600;border-radius:20px;padding:5px 10px;color:var(--teal);background:#16322f}
.badge .dot{width:6px;height:6px}
.idle{color:var(--dim);background:#22303d}
#compass{width:100%;max-width:340px;margin:5px auto 2px;height:clamp(144px,13.6vw,214px)}
#compass text{font:12px var(--mono);fill:var(--dim);text-anchor:middle}
#compass #angle{font:600 34px Arial,sans-serif;letter-spacing:-1px;fill:var(--yellow)}
#compass #ref{font:13px Arial,sans-serif}
#needle{transition:transform .28s ease;transform-origin:160px 147px}
.duo{display:grid;grid-template-columns:1fr 1fr;border-top:1px solid var(--line);padding-top:16px}
.duo>div+div{border-left:1px solid var(--line);padding-left:12%}
.num{font-size:26px;line-height:1.2;letter-spacing:-.7px;font-weight:550;margin-top:5px}
#area{color:#80adff}
.sys{display:flex;flex-direction:column;justify-content:space-between;gap:14px}
.temp{color:#ccdbe4;font-size:13px;gap:4px}
.temp .icon{width:16px}
.meter{background:#253441;height:7px;border-radius:3px;margin-top:9px;overflow:hidden}
.meter i{display:block;width:0;height:100%;background:var(--teal);border-radius:3px;transition:width .38s}
#am{background:var(--blue)}
.line{border-top:1px solid var(--line);padding-top:14px}
.link{font-weight:500;color:var(--teal);font-size:13px;gap:4px}
.link:hover{text-decoration:underline}
.link .icon{width:15px}
.val{font:600 14px var(--mono)}
#nodes{color:var(--text)}
.footdata{display:flex;gap:12px;align-items:center}
.latency,.rates{min-height:182px}
.latency{display:flex;flex-direction:column;gap:13px}
.plot{display:flex;align-items:center;gap:24px;flex:1}
.plot .num{font-size:32px;color:var(--teal);margin:0 0 5px}
.num small{letter-spacing:0;font-weight:400;font-size:15px;color:var(--dim)}
#graph{height:104px;width:100%;min-width:0;flex:1}
#graph text{font:11px var(--mono);fill:var(--dim)}
#window{color:var(--dim);font-size:12px;border:1px solid #334554;border-radius:7px;padding:5px 9px}
.rates{display:flex;flex-direction:column;justify-content:space-between;gap:12px}
.rates .duo{border:none;padding:0}
.info{margin:17px 3px;flex-wrap:wrap;font-size:12px;color:var(--dim)}
.info b{color:#c0ced8;font-weight:500}
#detail{display:grid;grid-template-columns:minmax(0,1.24fr) minmax(330px,1fr);gap:18px}
#yonga{width:100%;max-width:720px;margin:24px auto}
#yonga text{font-family:var(--mono)}
#yonga .blok{stroke:#33475b;transition:fill .35s}
.pasif{fill:#15212b}.pt{fill:#8599ab}
.akim{stroke-dasharray:5 4;animation:flow .75s linear infinite paused}
@keyframes flow{to{stroke-dashoffset:-18}}
.hardware-stack{display:grid;gap:18px}.hardware-stack section{display:flex;flex-direction:column;justify-content:space-between}
.hardware-stack .row:not(:first-child),#times>.row:first-child{padding:13px 0;border-bottom:1px solid var(--line)}
.hardware-stack .row:last-child{border:0;padding-bottom:0}
.hardware-stack .row span:last-child{font-family:var(--mono);text-align:right}
.hardware-stack .title{margin-bottom:10px}
#segments{display:flex;margin:20px 0 10px;border-radius:6px;overflow:hidden;height:12px;background:#21313d}
#segments i{transition:width .3s}
#build{overflow-wrap:anywhere;line-height:1.8}
@media(min-width:1001px) and (max-height:850px){
 header .wrap{min-height:60px}main.wrap{margin-top:14px}.grid,aside{gap:14px}.panel{padding:15px 19px}
 .wrap{max-width:max(1120px,calc((100vh - 296px)*2.53))}.foot{min-height:44px}
 #compass{height:clamp(143px,20vh,180px)}.duo{padding-top:10px}.sys{gap:11px}
 .latency,.rates{min-height:160px;gap:9px}#graph{height:86px}.line{padding-top:11px}
}
@media(max-width:1160px){.brand small,.short{display:none}.grid,aside{gap:13px}.panel{padding:16px}.legend{gap:12px}.sys{gap:11px}}
@media(max-width:1000px){
 .grid{grid-template-columns:1fr 1fr}.video,.latency,aside{grid-column:1/-1}aside{grid-template-columns:1fr 1fr;grid-template-rows:auto}
 .rates{grid-column:1/-1;display:grid;grid-template-columns:1fr 1.7fr 1fr;align-items:center;min-height:auto}.rates .line{display:block;padding:0;border:0}.rates .line b{display:block;font:550 24px Arial;margin-top:6px}
 .wrap{width:95%}#compass{height:170px}#detail{grid-template-columns:1fr}#mode .muted{display:none}
}
@media(max-width:720px){
 header .wrap{display:flex;flex-wrap:wrap;justify-content:space-between;padding-top:13px;gap:7px}nav{height:40px;width:100%;gap:16px;order:3}nav button{flex:1}
 .brand{font-size:19px}.brand svg{width:35px}#mode{font-size:12px}
 aside,.grid{grid-template-columns:1fr}.rates{display:flex;align-items:stretch}.rates .line{display:flex;border-top:1px solid var(--line);padding-top:12px}.rates .line b{font:600 14px var(--mono);margin:0}
 .tools{inset:8px 8px auto}.pill,.actions button{height:31px;border-radius:7px;font-size:12px}.actions button{width:31px}.actions .icon{width:16px}.pill{padding:0 9px;gap:7px}#clock{font-size:11px;padding-left:7px}
 .foot{justify-content:center;padding:10px 6px;min-height:38px}.footdata{display:none}.legend{font-size:11px;gap:10px}.legend span{gap:4px}
 .plot{display:block}.plot .num{font-size:25px;margin:0}.plot>div{display:flex;align-items:center;gap:14px}
 .sys{gap:18px}#graph{margin-top:10px;height:94px}.panel{padding:17px}.info{font-size:11px}.title{font-size:15px}
 .hardware-stack{gap:12px}.hardware-stack .row{font-size:13px}#window{font-size:11px}
}
@media(max-width:370px){#clock{display:none}.legend{flex-wrap:wrap;justify-content:center}}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style>
</head>
<body>
<svg style="display:none" aria-hidden="true"><symbol id="i-screen" viewBox="0 0 24 24"><path d="M3 4h18v13H3z M8 21h8m-4-4v4"/></symbol>
<symbol id="i-chip" viewBox="0 0 24 24"><path d="M5 5h14v14H5z M9 9h6v6H9z M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"/></symbol>
<symbol id="i-target" viewBox="0 0 24 24"><path d="M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M2 12h5m10 0h5M12 2v5m0 10v5M14 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0"/></symbol>
<symbol id="i-camera" viewBox="0 0 24 24"><path d="M3 7h4l2-3h6l2 3h4v13H3z M16 13a4 4 0 1 1-8 0 4 4 0 1 1 8 0"/></symbol>
<symbol id="i-full" viewBox="0 0 24 24"><path d="M4 9V4h5m6 0h5v5M4 15v5h5m6 0h5v-5"/></symbol>
<symbol id="i-shrink" viewBox="0 0 24 24"><path d="M4 9h5V4m6 0v5h5M4 15h5v5m6 0v-5h5"/></symbol>
<symbol id="i-plus" viewBox="0 0 24 24"><path d="M12 3v18M3 12h18"/></symbol>
<symbol id="i-pause" viewBox="0 0 24 24"><path d="M7 5h3v14H7zM14 5h3v14h-3z"/></symbol>
<symbol id="i-play" viewBox="0 0 24 24"><path d="M6 4v16l13-8z"/></symbol>
<symbol id="i-temp" viewBox="0 0 24 24"><path d="M9 14V5a3 3 0 1 1 6 0v9a5 5 0 1 1-6 0M12 10v8"/></symbol>
<symbol id="i-right" viewBox="0 0 24 24"><path d="M9 5l7 7-7 7"/></symbol>
<symbol id="i-pulse" viewBox="0 0 24 24"><path d="M2 12h5l3-8 4 16 3-8h5"/></symbol>
<symbol id="i-speed" viewBox="0 0 24 24"><path d="M3 18a10 10 0 1 1 18 0H3z M12 15l5-6M6 13h1M9 8l1 1M14 7l-.5 1"/></symbol>
<symbol id="i-layers" viewBox="0 0 24 24"><path d="M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5"/></symbol>
<symbol id="i-info" viewBox="0 0 24 24"><path d="M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 11v6M12 7v.4"/></symbol>
</svg>
<header><div class="wrap">
<div class="brand"><svg viewBox="0 0 44 36" fill="none" stroke="currentColor" stroke-width="2.7" stroke-linecap="round">
<path d="M2 18Q22 -9 42 18Q22 45 2 18Z"/><circle cx="22" cy="18" r="8"/>
<path d="M22 2v7m0 18v7M2 18h7m26 0h7"/><circle cx="22" cy="18" r="2.9" fill="currentColor" stroke="none"/></svg>
HATGÖZ<small>Su altı hat takibi</small></div>
<nav aria-label="Panel seçimi">
<button id="monitor" aria-pressed="true"><svg class="icon" aria-hidden="true"><use href="#i-screen"/></svg>İzleme</button><button id="hardware" aria-pressed="false"><svg class="icon" aria-hidden="true"><use href="#i-chip"/></svg>Donanım</button>
</nav>
<div class="row" id="mode"><svg class="icon" aria-hidden="true"><use href="#i-chip"/></svg><span id="board">Bağlanıyor</span><span class="muted" id="provider"></span></div>
</div></header>
<main class="wrap">
<div class="grid" id="live">
<section class="card video" aria-label="Kamera görüntüsü">
<div id="stage">
<img id="akis" alt="Boru maskesi ve hat yönü"><canvas id="frozen" hidden></canvas>
<div id="stateBox" role="status">Görüntü bekleniyor…</div>
<div class="row tools">
<div class="pill"><i class="dot" id="light"></i><span id="state" aria-live="polite">Bağlanıyor</span><time id="clock">00:00:00</time></div>
<div class="actions">
<button id="pause" aria-label="Görüntüyü dondur" title="Görüntüyü dondur (Boşluk)" disabled><svg class="icon" aria-hidden="true"><use href="#i-pause"/></svg></button>
<button id="snapshot" aria-label="Kareyi indir" title="Kareyi indir (S)" disabled><svg class="icon" aria-hidden="true"><use href="#i-camera"/></svg></button>
<button id="expand" aria-label="Tam ekran" title="Tam ekran (F)"><svg class="icon" aria-hidden="true"><use href="#i-full"/></svg></button>
</div></div></div>
<div class="foot row"><div class="legend"><span><i id="mask"></i>Boru maskesi</span><span class="direction"><i class="axis"></i>Hat yönü</span><span class="direction"><i class="off"></i>Uzaklık</span><span><svg class="icon" aria-hidden="true"><use href="#i-plus"/></svg>Merkez</span></div>
<div class="footdata telem"><span id="res"></span><span id="frame"></span></div></div>
</section>
<aside>
<section class="panel card">
<div class="row"><h2 class="title"><svg class="icon" aria-hidden="true"><use href="#i-target"/></svg>Hat takibi</h2><span id="lock" class="badge idle"><i class="dot"></i><span id="track">Bekleniyor</span></span></div>
<svg id="compass" viewBox="0 0 320 185" role="img" aria-label="Dikey eksene göre hat açısı">
<title>Çizgi görüntüde aşağı doğru ilerlerken sola yatıyorsa açı negatif, sağa yatıyorsa pozitiftir.</title>
<defs><linearGradient id="glow" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#ffc656" stop-opacity=".2"/><stop offset="1" stop-color="#ffc656" stop-opacity="0"/></linearGradient></defs>
<path d="M45 147 A115 115 0 0 1 275 147" fill="none" stroke="#304253" stroke-width="6"/>
<g id="ticks"></g>
<path id="sector" fill="url(#glow)"/><path id="delta" fill="none" stroke="#ffca54" stroke-width="6"/>
<g id="needle" hidden><path d="M160 22L153 43H167Z" fill="#ffca54"/><path d="M160 40V74" stroke="#ffca54" stroke-width="2"/></g>
<text x="160" y="125" id="angle">—</text><text x="160" y="148" id="ref">Hat açısı</text>
</svg>
<div class="duo"><div><div class="label">Boru alanı</div><div class="num" id="area">—</div></div>
<div title="Görüntü merkezinin hatta dik uzaklığı, yarım köşegene oranlanır."><div class="label">Merkezden uzaklık</div><div class="num" id="offset">—</div></div></div>
</section>
<section class="panel card sys">
<div class="row"><h2 class="title"><svg class="icon" aria-hidden="true"><use href="#i-chip"/></svg>Sistem yükü</h2><span class="pair temp"><svg class="icon" aria-hidden="true"><use href="#i-temp"/></svg><span id="temp">—</span></span></div>
<div><div class="row"><span id="cname">C7x + MMA</span><span class="val" id="cval">—</span></div><div class="meter"><i id="cm"></i></div></div>
<div><div class="row"><span id="aname">Cortex-A53</span><span class="val" id="aval">—</span></div><div class="meter"><i id="am"></i></div></div>
<div class="row line"><small id="nodes">Düğüm sayısı bekleniyor</small><button class="link" id="more">Ayrıntılar <svg class="icon" aria-hidden="true"><use href="#i-right"/></svg></button></div>
</section>
</aside>
<section class="card panel latency">
<div class="row"><h2 class="title"><svg class="icon" aria-hidden="true"><use href="#i-pulse"/></svg>Çıkarım süresi</h2><span id="window">Son 60 kare</span></div>
<div class="plot"><div><div class="num"><span id="avg">—</span> <small>ms</small></div>
<small title="Karelerin %95’inin tamamlandığı süre">p95 &nbsp; <b id="p95">—</b></small></div>
<svg id="graph" role="img" aria-label="Son karelerin çıkarım süreleri"></svg></div>
</section>
<section class="card panel rates"><h2 class="title"><svg class="icon" aria-hidden="true"><use href="#i-speed"/></svg>Görüntü akışı</h2>
<div class="duo"><div><div class="label" id="camlabel">Kamera</div><div class="num"><span id="cfps">—</span> <small>fps</small></div></div>
<div><div class="label">İşlenen</div><div class="num"><span id="fps">—</span> <small>fps</small></div></div></div>
<div class="row line"><small>Kart içi gecikme</small><b class="val" id="delay">—</b></div>
</section>
</div>
<div id="detail" hidden>
<section class="panel card"><div class="row"><h2 class="title"><svg class="icon" aria-hidden="true"><use href="#i-chip"/></svg>İşlemci yerleşimi</h2><small>TI AM67A</small></div>
<svg id="yonga" viewBox="0 0 440 300" xmlns="http://www.w3.org/2000/svg">
  <defs>
   <pattern id="izgara" width="10" height="10" patternUnits="userSpaceOnUse">
    <path d="M10 0H0V10" fill="none" stroke="#142230" stroke-width="1"/></pattern>
   <filter id="parilti" x="-40%" y="-40%" width="180%" height="180%"><feGaussianBlur stdDeviation="9"/></filter>
   <marker id="ok" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
    <path d="M0 0L10 5L0 10z" fill="#4de1c6"/></marker>
  </defs>
  <rect x="6" y="6" width="428" height="288" rx="12" fill="#253649" stroke="#395069"/>
  <g id="bacak"></g>
  <rect x="26" y="26" width="388" height="248" rx="4" fill="#0a141e" stroke="#607688"/>
  <rect x="26" y="26" width="388" height="248" rx="4" fill="url(#izgara)"/>
  <text x="38" y="46" fill="#55e7ce" font-size="13" font-weight="700">TI AM67A</text>
  <text x="129" y="46" fill="#94aabd" font-size="10">J722S</text>

  <!-- A53 kumesi -->
  <rect x="36" y="58" width="158" height="110" rx="3" fill="none" stroke="#395069" stroke-dasharray="3 3"/>
  <text x="42" y="72" fill="#b2c7d6" font-size="10">Arm Cortex-A53 ×4</text>
  <g id="a53g"></g>

  <!-- C7x #1 -->
  <rect id="c7x1p" x="206" y="58" width="198" height="110" rx="4" fill="#cc241d" opacity="0" filter="url(#parilti)"/>
  <rect id="c7x1" class="blok" x="206" y="58" width="198" height="110" rx="4" fill="#20364a"/>
  <rect x="330" y="96" width="66" height="62" rx="3" fill="#0a141e" fill-opacity=".35" stroke="#f0f6fa" stroke-opacity=".25"/>
  <text x="363" y="124" fill="#f0f6fa" font-size="12" text-anchor="middle" font-weight="700">MMA</text>
  <text x="363" y="140" fill="#f0f6fa" font-size="8" text-anchor="middle" opacity=".8">matris</text>
  <text x="214" y="74" fill="#f0f6fa" font-size="12" font-weight="700">C7x #1 DSP</text>
  <text id="c7x1y" x="214" y="120" fill="#f0f6fa" font-size="34" font-weight="700">-</text>
  <text id="c7x1a" x="214" y="140" fill="#f0f6fa" font-size="10" opacity=".85">meşgul</text>
  <text id="c7x1m" x="214" y="158" fill="#f0f6fa" font-size="11">-</text>

  <!-- C7x #2 -->
  <rect id="c7x2" class="blok" x="206" y="178" width="150" height="48" rx="4" fill="#1a2c3b"/>
  <text x="214" y="196" fill="#b2c7d6" font-size="11" font-weight="700">C7x #2 DSP + MMA</text>
  <text id="c7x2t" x="214" y="214" fill="#94aabd" font-size="10">-</text>

  <!-- kullanilmayan bloklar -->
  <rect class="blok pasif" x="36" y="178" width="76" height="48" rx="3"/><text class="pt" x="74" y="200" font-size="10" text-anchor="middle">GPU</text>
  <text class="pt" x="74" y="214" font-size="8" text-anchor="middle">kullanılmıyor</text>
  <rect class="blok pasif" x="118" y="178" width="76" height="48" rx="3"/><text class="pt" x="156" y="200" font-size="10" text-anchor="middle">VPAC · ISP</text>
  <text class="pt" x="156" y="214" font-size="8" text-anchor="middle">kullanılmıyor</text>

  <!-- DDR -->
  <rect class="blok" x="36" y="236" width="368" height="28" rx="3" fill="#152534"/>
  <text x="44" y="254" fill="#b2c7d6" font-size="10">MSMC · DDR · LPDDR4 4 GB</text>
  <text id="ddrt" x="396" y="254" fill="#83b8ff" font-size="10" text-anchor="end"></text>

  <!-- veri akisi -->
  <path id="f1" class="akim" d="M194 113H204" stroke="#4de1c6" stroke-width="2" marker-end="url(#ok)"/>
  <path id="f2" class="akim" d="M398 236V170" stroke="#83b8ff" stroke-width="2" marker-end="url(#ok)"/>
  <path id="f3" class="akim" d="M115 168V234" stroke="#83b8ff" stroke-width="1.5" marker-end="url(#ok)"/>
  <text x="362" y="200" fill="#83b8ff" font-size="8">ağırlık</text>
  <text x="362" y="211" fill="#83b8ff" font-size="8">aktiv.</text>
 </svg>
<div class="row line"><small>Çekirdekler ve veri akışı · Şematik görünüm</small><span id="detailstate" class="badge"></span></div>
</section>
<div class="hardware-stack">
<section class="panel card"><h2 class="title"><svg class="icon" aria-hidden="true"><use href="#i-layers"/></svg>Model dağılımı</h2>
<div class="row">Çalıştırma ortamı<span id="engine">—</span></div>
<div class="row">C7x üzerinde çalışan düğüm<span id="dn">—</span></div>
<div class="row">CPU üzerinde çalışan düğüm<span id="dcpu">—</span></div>
<div class="row">TIDL alt grafiği<span id="dsg">—</span></div></section>
<section class="panel card"><h2 class="title"><svg class="icon" aria-hidden="true"><use href="#i-pulse"/></svg>Kare başına işlem süresi</h2>
<div id="segments"></div><div id="times"></div>
</section>
</div>
<section class="card panel" style="grid-column:1/-1"><h2 class="title"><svg class="icon" aria-hidden="true"><use href="#i-info"/></svg>Ölçüm bilgileri</h2><p class="muted" id="build"></p></section>
</div>
<footer class="row info"><span id="source"></span><span id="msg" role="status"></span><span id="session"></span></footer>
</main>
<script>
'use strict';
const $=id=>document.getElementById(id);
const txt=(id,value)=>{$(id).textContent=value??'—'};
const valid=Number.isFinite;
const fmt=(v,n=1,s='')=>valid(v)?v.toFixed(n).replace('.',',')+s:'—';
const pct=(v,n=1)=>valid(v)?'%'+fmt(v,n):'—';
const clamp=v=>Math.max(0,Math.min(100,v));
const tick=(s)=>[Math.floor(s/3600),Math.floor(s/60)%60,Math.floor(s%60)].map(v=>String(v).padStart(2,'0')).join(':');
const symbol=name=>'<svg class="icon" aria-hidden="true"><use href="#i-'+name+'"/></svg>';
const stream=$('akis'), still=$('frozen'), stage=$('stage');
let frozen=false, current=null, health='Bağlanıyor', fallback=false, pollTimer=0, lastNo=null, lastChange=0;
const NS='http://www.w3.org/2000/svg';
function el(ad,o,ust){const e=document.createElementNS(NS,ad);for(const k in o)e.setAttribute(k,o[k]);ust.appendChild(e);return e}
function point(a,r){
    const t=a*Math.PI/180;
    return [160+r*Math.sin(t),147-r*Math.cos(t)];
}
for(let a=-90;a<=90;a+=3){
    const [x1,y1]=point(a,107),[x2,y2]=point(a,a%15===0?94:101);
    el('line',{x1,x2,y1,y2,stroke:a%15?'#486076':'#90a6ba','stroke-width':a%15?1:1.6},$('ticks'));
    if(a%45===0){
        const [x,y]=point(a,134);
        el('text',{x,y:y+4},$('ticks')).textContent=(a>0?'+':'')+a+'°';
    }
}
function gauge(a){
    const v=valid(a)?Math.max(-90,Math.min(a,90)):0;
    const [x,y]=point(v,115);
    const arc='M160 32 A115 115 0 0 '+(v>=0?1:0)+' '+x+' '+y;
    $('sector').setAttribute('d',arc+' L160 147 Z');
    $('delta').setAttribute('d',arc);
    $('needle').style.display=valid(a)?'':'none';
    $('needle').removeAttribute('hidden');
    $('needle').style.transform='rotate('+v+'deg)';
    txt('angle',valid(a)?(v>0?'+':'')+fmt(v,1,'°'):'—');
}
function chart(values){
    const svg=$('graph'),w=svg.clientWidth,h=svg.clientHeight;
    if(!w||!h)return;
    const data=(values||[]).filter(valid);
    svg.innerHTML='<defs><linearGradient id="fillGraph" x1="0" y1="0" x2="0" y2="1"><stop stop-color="#46e3c4" stop-opacity=".27"/><stop offset="1" stop-color="#46e3c4" stop-opacity=".01"/></linearGradient></defs>';
    if(data.length<2)return;
    const lo=Math.floor(Math.min(...data)-.1),hi=Math.ceil(Math.max(...data)+.1);
    const left=hi>999?55:40,right=w-8;
    for(let i=0;i<3;i++){
        const y=10+(h-20)*i/2;
        el('line',{x1:left,x2:right,y1:y,y2:y,stroke:'#344450','stroke-dasharray':'4 5'},svg);
        const v=hi-(hi-lo)*i/2;
        el('text',{x:0,y:y+4},svg).textContent=fmt(v,Number.isInteger(v)?0:1);
    }
    const points=data.map((v,i)=>[left+(right-left)*i/(data.length-1),10+(hi-v)*(h-20)/(hi-lo)]);
    const line='M'+points.join(' L');
    el('path',{d:line+' L'+right+' '+h+' L'+left+' '+h+'Z',fill:'url(#fillGraph)'},svg);
    el('path',{d:line,fill:'none',stroke:'#4de1c6','stroke-width':2,'stroke-linejoin':'round'},svg);
    const [cx,cy]=points[points.length-1];
    el('circle',{cx,cy,r:6,fill:'#4de1c63a'},svg);
    el('circle',{cx,cy,r:3,fill:'#4de1c6'},svg);
}
new ResizeObserver(()=>chart(current?.gecmis)).observe($('graph'));
// paket kenarindaki bacaklar
(function(){const g=$('bacak');for(let i=0;i<26;i++){const x=24+i*15.4;
 el('rect',{x:x,y:1,width:7,height:8,fill:'#516b7e',opacity:.7},g);el('rect',{x:x,y:291,width:7,height:8,fill:'#516b7e',opacity:.7},g)}
 for(let i=0;i<17;i++){const y=24+i*15.6;el('rect',{x:1,y:y,width:8,height:7,fill:'#516b7e',opacity:.7},g);el('rect',{x:431,y:y,width:8,height:7,fill:'#516b7e',opacity:.7},g)}})();
// A53 cekirdekleri
const A53=[];(function(){const g=$('a53g');for(let i=0;i<4;i++){const x=44+(i%2)*74,y=80+Math.floor(i/2)*44;
 const r=el('rect',{x:x,y:y,width:68,height:38,rx:3,class:'blok',fill:'#20364a'},g);
 el('text',{x:x+6,y:y+14,fill:'#f0f6fa','font-size':10},g).textContent='A53 #'+i;
 const t=el('text',{x:x+6,y:y+31,fill:'#f0f6fa','font-size':13,'font-weight':700},g);t.textContent='-';A53.push([r,t])}})();

function shade(e,v){
    if(!valid(v)){e.setAttribute('fill','#1b2936');return}
    e.setAttribute('fill','hsl('+(195-clamp(v)*.27)+' 60% '+(16+clamp(v)*.16)+'%)');
}
function detail(d){
    const perf=d.c7x_perf||{},cpu=d.cpu;
    const v=cpu?null:perf['1']??d.c7x_doluluk;
    shade($('c7x1'),v);shade($('c7x2'),perf['2']);
    txt('c7x1y',pct(v,0));txt('c7x1a',cpu?'CPU testi':valid(perf['1'])?'yük':'meşguliyet');
    txt('c7x1m',cpu?'Kullanılmıyor':fmt(d.c7x_islem_ms,1,' ms/kare'));
    txt('c7x2t',valid(perf['2'])?'Yük '+pct(perf['2'],0):cpu?'CPU testi':d.cekirdek_sayisi>1?'Çok çekirdek':'Model kullanmıyor');
    A53.forEach(([r,t],i)=>{const val=d.a53_cekirdek?.[i];shade(r,val);t.textContent=pct(val,0)});
    ['f1','f2','f3'].forEach(id=>$(id).style.animationPlayState=v>1&&!frozen&&!health?'running':'paused');
    txt('ddrt',valid(d.ddr_mb)?fmt(d.ddr_mb,1,' MB/kare'):'');
    txt('engine',cpu?'CPU':'TIDL · C7x + MMA');
    txt('dn',d.dugum?d.dugum.c7x+' / '+d.dugum.toplam:cpu?'CPU testi':'Veri yok');
    txt('dcpu',d.dugum?d.dugum.toplam-d.dugum.c7x:cpu?'Tümü':'—');
    txt('dsg',d.subgraph);
    const split=!cpu&&valid(d.c7x_kopya_ms)&&valid(d.c7x_islem_ms);
    const times=[['Ön işleme',d.on_isleme_ms,'#82aaff']];
    if(split){
        times.push(['DDR kopyalama',d.c7x_kopya_ms,'#c4a0ff'],['C7x üzerinde işlem',d.c7x_islem_ms,'#4de1c6'],
            ['Diğer (tahmini)',Math.max(0,d.cikarim_ms-d.c7x_islem_ms-d.c7x_kopya_ms),'#ffca54']);
    }else times.push([cpu?'CPU çıkarımı':'Model çıkarımı',d.cikarim_ms,'#4de1c6']);
    const total=times.reduce((s,t)=>s+(t[1]||0),0);
    $('times').replaceChildren();$('segments').replaceChildren();
    for(const [name,ms,color] of times){
        const bar=document.createElement('i'),row=document.createElement('div');
        bar.style.cssText='background:'+color+';width:'+(total&&ms?100*ms/total:0)+'%';
        $('segments').append(bar);
        row.className='row';
        row.innerHTML='<span class="pair"><i class="key" style="background:'+color+'"></i>'+name+'</span><span>'+fmt(ms,2,' ms')+'</span>';
        $('times').append(row);
    }
    const z=d.derleme||{};
    txt('build',[d.ornek?'Simülasyon verileri':cpu?'ONNX Runtime · CPU test kipi':'TI ONNX Runtime · get_TI_benchmark_data()',
        !d.ornek&&'/proc/stat',!d.ornek&&d.c7x_perf&&'perf_stats',!cpu&&z.tidl&&'edgeai-tidl-tools '+z.tidl,
        !cpu&&z.olcek!=null&&'Ölçek tipi '+z.olcek,!cpu&&z.kare&&z.kare+' kalibrasyon karesi',
        valid(d.tidl_toplam_ms)&&'TIDL toplamı '+fmt(d.tidl_toplam_ms,2,' ms')].filter(Boolean).join(' · '));
}
function meter(prefix,v){
    txt(prefix+'val',pct(v,0));
    $(prefix+'m').style.width=(valid(v)?clamp(v):0)+'%';
}
function paint(d){
    current=d;
    $('mode').classList.toggle('cpu',!!d.cpu);
    txt('board',d.cpu?'CPU · TEST KİPİ':'T3 Gemstone O1');
    txt('provider',d.cpu?'C7x devre dışı':'·  C7x + MMA');
    txt('clock',tick(d.sure_sn||0));
    txt('res',d.boyut);txt('frame','#'+d.kare);
    const detected=valid(d.aci);
    $('lock').classList.toggle('idle',!detected);
    txt('track',d.hat_acik===false?'Takip kapalı':detected?'Hat bulundu':'Hat bulunamadı');
    gauge(d.aci);
    txt('area',pct(d.alan));
    txt('offset',valid(d.uzaklik)?pct(100*d.uzaklik):'—');
    $('mask').style.background=d.renk==='gruvbox'?'#83a598':'#669dff';
    document.querySelectorAll('.direction').forEach(e=>e.hidden=d.hat_acik===false);
    txt('temp',fmt(d.sicaklik,1,' °C'));
    const perf=d.c7x_perf?.['1'];
    txt('cname',d.cpu?'C7x devre dışı':valid(perf)?'C7x #1 yükü':'C7x + MMA meşguliyeti');
    txt('aname',d.cpu?'CPU yükü':'Cortex-A53 yükü');
    meter('c',d.cpu?null:perf??d.c7x_doluluk);meter('a',d.a53);
    txt('nodes',d.cpu?'CPU test kipi':d.dugum?d.dugum.c7x+' / '+d.dugum.toplam+' düğüm C7x üzerinde':'Düğüm sayısı alınamadı');
    txt('avg',fmt(d.cikarim_ms,2));txt('p95',fmt(d.cikarim_p95_ms,2,' ms'));
    txt('window','Son '+(d.gecmis?.length||0)+' kare');chart(d.gecmis);
    txt('camlabel',d.canli?'Kamera':'Kaynak');txt('cfps',fmt(d.kamera_fps));txt('fps',fmt(d.hat_fps));
    txt('delay',fmt(d.kart_gecikme_ms,1,' ms'));
    txt('source',d.ornek?'Simülasyon · Görüntü ve ölçümler temsilidir.':d.kaynak||'');
    txt('session',d.kare.toLocaleString('tr-TR')+' kare  ·  '+tick(d.sure_sn||0));
    statusView();if(!$('detail').hidden)detail(d);
}
function statusView(){
    const name=frozen?'Donduruldu':health||(current?.ornek?'Simülasyon':current?.canli?'Canlı':'Test kaynağı');
    txt('state',name);txt('detailstate',name);
    const color=frozen?'#ffca54':health?'#ff8484':current?.canli?'#4de1c6':'#ffca54';
    $('light').style.color=color;$('detailstate').style.color=color;
    $('stateBox').hidden=frozen||!health;
    if(health&&!frozen)txt('stateBox',current?'Son ölçümler gösteriliyor. Yeni kare bekleniyor…':'Görüntü bekleniyor…');
    $('pause').disabled=!frozen&&(!current||!stream.naturalWidth||!!health);
    $('snapshot').disabled=$('pause').disabled;
    if(health&&!frozen){
        txt('track','Veri bekleniyor');$('lock').classList.add('idle');
        ['f1','f2','f3'].forEach(id=>$(id).style.animationPlayState='paused');
    }
    txt('msg',frozen?'Görüntü ve ölçümler donduruldu.':health&&current?'Son ölçümler gösteriliyor.':'');
}
function tab(showDetails){
    $('live').hidden=showDetails;$('detail').hidden=!showDetails;
    $('monitor').setAttribute('aria-pressed',!showDetails);$('hardware').setAttribute('aria-pressed',showDetails);
    if(current&&showDetails)detail(current);
    if(!showDetails)chart(current?.gecmis);
    window.scrollTo(0,0);
}
$('monitor').onclick=()=>tab(false);
$('hardware').onclick=$('more').onclick=()=>tab(true);
function capture(){
    if(!stream.naturalWidth)return false;
    still.width=stream.naturalWidth;still.height=stream.naturalHeight;
    still.getContext('2d').drawImage(stream,0,0);return true;
}
function button(id,label,key,icon){
    const b=$(id);b.title=label+' ('+key+')';b.setAttribute('aria-label',label);b.innerHTML=symbol(icon);
}
$('pause').onclick=()=>{
    if(!frozen&&!capture())return;
    frozen=!frozen;still.hidden=!frozen;
    $('pause').classList.toggle('on',frozen);
    button('pause',frozen?'Devam et':'Görüntüyü dondur','Boşluk',frozen?'play':'pause');
    statusView();
    if(!frozen)refresh();
};
$('snapshot').onclick=()=>{
    if(!frozen&&!capture())return;
    still.toBlob(blob=>{
        if(!blob)return;
        const a=document.createElement('a');a.href=URL.createObjectURL(blob);
        a.download='hatgoz-'+(current?.ornek?'simulasyon-':'')+Date.now()+'.jpg';a.click();
        setTimeout(()=>URL.revokeObjectURL(a.href),5000);
    },'image/jpeg',.96);
};
function fullIcon(){
    const full=document.fullscreenElement||stage.classList.contains('full');
    button('expand',full?'Tam ekrandan çık':'Tam ekran','F',full?'shrink':'full');
}
document.addEventListener('fullscreenchange',fullIcon);
$('expand').onclick=async()=>{
    if(document.fullscreenElement)return document.exitFullscreen();
    if(stage.classList.contains('full'))stage.classList.remove('full');
    else try{await stage.requestFullscreen()}catch{stage.classList.add('full')}
    fullIcon();
};
document.addEventListener('keydown',e=>{
    if(e.altKey||e.ctrlKey||e.metaKey||e.repeat||$('live').hidden)return;
    if(e.key==='Escape'&&stage.classList.contains('full'))$('expand').click();
    if(e.code==='Space'&&(e.target.tagName!=='BUTTON'||!e.target.matches(':focus-visible'))){e.preventDefault();$('pause').click()}
    if(e.code==='KeyF')$('expand').click();
    if(e.code==='KeyS')$('snapshot').click();
});
// Görüntü ve telemetri ayrı kanallardan gelir. Kartta çıkarım durduğunda
// son değerleri canlı veri gibi göstermemek için kare sayısını da izliyoruz.
let pending=false, fallbackTimer, retry=0;
function stillRequest(){
    if(!frozen)stream.src='/kare.jpg?t='+Date.now();
    else fallbackTimer=setTimeout(stillRequest,350);
}
function tryMJPEG(){
    clearTimeout(fallbackTimer);fallback=false;
    stream.src='/akis?t='+Date.now();
}
stream.onload=()=>{
    if(fallback){
        clearTimeout(fallbackTimer);
        fallbackTimer=setTimeout(stillRequest,45);
    }
    statusView();
};
stream.onerror=()=>{
    fallback=true;clearTimeout(fallbackTimer);
    fallbackTimer=setTimeout(stillRequest,450);
};
async function refresh(){
    if(pending)return;
    clearTimeout(pollTimer);
    if(frozen){pollTimer=setTimeout(refresh,500);return}
    pending=true;
    const controller=new AbortController(),timeout=setTimeout(()=>controller.abort(),2400);
    try{
        const res=await fetch('/durum',{cache:'no-store',signal:controller.signal});
        if(!res.ok)throw Error('durum');
        const d=await res.json();
        if(frozen)return;
        if(!valid(d.kare)){health='Başlatılıyor';lastNo=null;return}
        const now=performance.now();
        if(d.kare!==lastNo){lastNo=d.kare;lastChange=now}
        const stale=now-lastChange>Math.max(3500,4*(d.cikarim_ms||0));
        if(!stale&&((!stream.naturalWidth&&now-retry>3500)||health==='Bağlantı kesildi'||health==='Akış durdu'||d.kare<current?.kare)){
            retry=now;tryMJPEG();
        }
        health=stale?'Akış durdu':!stream.naturalWidth?'Görüntü bekleniyor':'';
        paint(d);
    }catch(e){if(!frozen)health='Bağlantı kesildi'}
    finally{
        clearTimeout(timeout);pending=false;statusView();
        pollTimer=setTimeout(refresh,500);
    }
}
tryMJPEG();refresh();


</script>
</body></html>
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
                if yol == "/favicon.ico":
                    self.send_response(204)
                    self.end_headers()
                elif yol in ("/", "/index.html"):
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
    ap.add_argument("--hud", choices=("sade", "ayrintili"), default="sade",
                    help="Görüntü üstü bilgiler. Eski yerleşim için --hud ayrintili")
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
                sinif = AyrintiliGosterge if a.hud == "ayrintili" else Gosterge
                hud = sinif(W, H, a.cpu, kam.aciklama)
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
                "kaynak": kam.aciklama,
                "canli": kam.canli,
                "boyut": f"{W} × {H}",
                "hat_acik": not a.hat_yok,
                "renk": a.renk,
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
