#!/usr/bin/env python3
"""GPS-Denied Edge Görsel Konumlandırma — T3-GEM-O1 Canlı USB Kamera & Simülasyon Uygulaması.

Hem masaüstü/HDMI (cv2.imshow) hem de T3 Gemstone OS Minimal (ekransız, --web MJPEG yayını)
ortamlarında harici kütüphane gerektirmeden çalışır.

Kullanım örnekleri:
  1) T3-GEM-O1 + HDMI monitör (Desktop imajı) ile canlı mat baskı harita demosu:
     sudo bash -c "source /opt/t3-edgeai-env && python3 src/canli_demo.py \
         --kamera 0 --harita docs/uydu_haritasi.jpg --tam-ekran"

  2) T3-GEM-O1 Minimal OS (X11 yok) üzerinde yerleşik yerel web monitörü (--web):
     sudo bash -c "source /opt/t3-edgeai-env && python3 src/canli_demo.py \
         --kamera 0 --harita docs/uydu_haritasi.jpg --web --port 8080"
     (Ardından USB-C ile bağlı PC tarayıcısından http://192.168.7.2:8080 açılır;
      tüm yapay zekâ çıkarımı %100 T3-GEM-O1 üzerinde gerçekleşir.)

  3) Kamera olmadan harita üzerinde İHA uçuş simülasyonu:
     python3 src/canli_demo.py --simulasyon --harita docs/uydu_haritasi.jpg --video cikti/demo_sim.mp4

Canlı tuşlar (HDMI/pencere modunda):
  + / - : Kamera görüş alanı (FOV) dijital yakınlaştırma (harita yüksekliğine uyum için)
  r     : Bayesci zamansal filtreyi ve izi sıfırla
  q     : Çıkış
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

KOK = Path(__file__).resolve().parent.parent
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from src.cikarim import GoruntuKodlayici
from src.eslestirme import HaritaIndeksi
from src.zamansal_filtre import CiftHipotezliTakipci, ZamansalKonumFiltresi


def kare_ortadan_kirp(bgr: np.ndarray, zoom: float = 1.0) -> np.ndarray:
    """Dikdörtgen kamera karesinden zoom oranına göre kare merkez kırpımı alır."""
    h, w = bgr.shape[:2]
    zoom = max(1.0, min(float(zoom), 3.5))
    kenar = max(64, int(round(min(h, w) / zoom)))
    y0 = (h - kenar) // 2
    x0 = (w - kenar) // 2
    return bgr[y0 : y0 + kenar, x0 : x0 + kenar]


def haritadan_iha_karesi_uret(
    harita: np.ndarray,
    merkez_x: float,
    merkez_y: float,
    aci_derece: float,
    olcek: float = 1.0,
    hedef_boyut: int = 224,
) -> np.ndarray:
    """Geniş tampon kırpımıyla siyah köşe sızıntısı olmadan döndürülmüş İHA kamera karesi üretir."""
    h, w = harita.shape[:2]
    kirp_boyut = int(round(hedef_boyut / olcek))
    tampon = int(math.ceil(kirp_boyut * 1.55))
    yari = tampon // 2

    x1, y1 = int(round(merkez_x)) - yari, int(round(merkez_y)) - yari
    x2, y2 = x1 + tampon, y1 + tampon

    yama = harita[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        yama = cv2.copyMakeBorder(
            yama, max(0, -y1), max(0, y2 - h), max(0, -x1), max(0, x2 - w), cv2.BORDER_REFLECT_101
        )

    c = (yama.shape[1] * 0.5, yama.shape[0] * 0.5)
    M = cv2.getRotationMatrix2D(c, aci_derece, 1.0)
    donmus = cv2.warpAffine(yama, M, (yama.shape[1], yama.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    cx, cy = donmus.shape[1] // 2, donmus.shape[0] // 2
    r = kirp_boyut // 2
    kesit = donmus[cy - r : cy - r + kirp_boyut, cx - r : cx - r + kirp_boyut]
    return cv2.resize(kesit, (hedef_boyut, hedef_boyut), interpolation=cv2.INTER_AREA)


def gorsel_panel_olustur(
    kamera_karesi: np.ndarray,
    harita_onizleme: np.ndarray,
    olcek_x: float,
    olcek_y: float,
    filtre_izi: deque[tuple[float, float]],
    ham_xy: tuple[float, float],
    gercek_izi: deque[tuple[float, float]] | None,
    bilgi: dict,
) -> np.ndarray:
    """Sol: canlı İHA kamerası + telemetri HUD; Sağ: harita üzerinde canlı konum izi."""
    panel_h = harita_onizleme.shape[0]
    sol_w = 380
    sag = harita_onizleme.copy()

    if gercek_izi and len(gercek_izi) >= 2:
        pts = np.array([[int(x * olcek_x), int(y * olcek_y)] for x, y in gercek_izi], dtype=np.int32)
        cv2.polylines(sag, [pts], False, (60, 230, 90), 2, cv2.LINE_AA)
        gx, gy = pts[-1]
        cv2.circle(sag, (int(gx), int(gy)), 7, (60, 230, 90), 2, cv2.LINE_AA)

    # Çok-parçalı iz çizimi (yeniden kilitlenmede harita boyunca yapay çapraz çizgi çekmez)
    iz_parcalari = bilgi.get("iz_parcalari")
    if iz_parcalari:
        for parca in iz_parcalari:
            if len(parca) >= 2:
                pts = np.array([[int(x * olcek_x), int(y * olcek_y)] for x, y in parca], dtype=np.int32)
                cv2.polylines(sag, [pts], False, (255, 220, 40), 3, cv2.LINE_AA)
    elif len(filtre_izi) >= 2:
        pts = np.array([[int(x * olcek_x), int(y * olcek_y)] for x, y in filtre_izi], dtype=np.int32)
        cv2.polylines(sag, [pts], False, (255, 220, 40), 3, cv2.LINE_AA)

    hx, hy = int(ham_xy[0] * olcek_x), int(ham_xy[1] * olcek_y)
    cv2.drawMarker(sag, (hx, hy), (50, 70, 255), cv2.MARKER_TILTED_CROSS, 14, 2, cv2.LINE_AA)

    # Arka planda biriken gölge hipotezi varsa turuncu halka ile göster
    golge_xy = bilgi.get("golge_xy")
    if golge_xy is not None and bilgi.get("golge_agirlik", 0.0) >= 3.0:
        gx_c, gy_c = int(golge_xy[0] * olcek_x), int(golge_xy[1] * olcek_y)
        cv2.circle(sag, (gx_c, gy_c), 14, (0, 165, 255), 2, cv2.LINE_AA)

    if filtre_izi:
        fx, fy = int(filtre_izi[-1][0] * olcek_x), int(filtre_izi[-1][1] * olcek_y)
        cv2.circle(sag, (fx, fy), 10, (255, 235, 60), -1, cv2.LINE_AA)
        cv2.circle(sag, (fx, fy), 14, (20, 20, 20), 2, cv2.LINE_AA)

    # Üst durum şeridi
    npu_aktif = bilgi["saglayici"] == "TIDLExecutionProvider"
    serit_renk = (30, 120, 45) if npu_aktif else (35, 45, 60)
    cv2.rectangle(sag, (0, 0), (sag.shape[1], 34), serit_renk, -1)
    cv2.putText(
        sag,
        f"T3-GEM-O1 | TIDL NPU | {bilgi['fps']:.1f} FPS ({bilgi['ms']:.1f} ms) | GPS: YOK | OFFLINE"
        if npu_aktif
        else f"T3-GEM-O1 | CPU | {bilgi['fps']:.1f} FPS ({bilgi['ms']:.1f} ms) | GPS: YOK | OFFLINE",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (245, 250, 255),
        1,
        cv2.LINE_AA,
    )

    sol = np.full((panel_h, sol_w, 3), 24, dtype=np.uint8)
    cam_goster = cv2.resize(kamera_karesi, (340, 340), interpolation=cv2.INTER_LINEAR)
    sol[20:360, 20:360] = cam_goster
    cv2.rectangle(sol, (20, 20), (360, 360), (90, 210, 255), 2)

    satirlar = [
        ("GPS-DENIED EDGE GEOLOC", (80, 230, 255), 0.62, 2),
        (f"Donanim: {bilgi['saglayici']}", (110, 245, 130) if npu_aktif else (230, 235, 240), 0.48, 1),
        (f"FPS: {bilgi['fps']:.1f}  |  Gecikme: {bilgi['ms']:.1f} ms", (240, 245, 250), 0.50, 1),
        (f"Konum (X,Y): ({bilgi['fx']:.0f}, {bilgi['fy']:.0f}) px", (255, 230, 80), 0.50, 1),
        (
            f"Benzerlik: {bilgi['benzerlik']:.3f} | Zoom: {bilgi.get('zoom', 1.0):.2f}x",
            (230, 235, 240),
            0.48,
            1,
        ),
        ("Baglanti: GPS YOK / INTERNET YOK", (120, 240, 160), 0.48, 1),
    ]
    if "hata_px" in bilgi:
        satirlar.append((f"Anlik Hata: {bilgi['hata_px']:.1f} px", (255, 200, 90), 0.48, 1))
    elif "aktif_agirlik" in bilgi:
        satirlar.append(
            (
                f"Kilit: {bilgi['aktif_agirlik']:.1f}/18 | Aday: {bilgi.get('golge_agirlik', 0.0):.1f} | Z: {bilgi.get('z_skor', 0.0):.1f}",
                (255, 210, 120),
                0.44,
                1,
            )
        )
    satirlar.append(("Camgobegi: Kilitli Takip | Kirmizi: Ham", (200, 210, 220), 0.43, 1))
    satirlar.append(("Tuslar: [+/-] Zoom | [R] Sifirla | [Q] Cikis", (175, 185, 195), 0.42, 1))

    y_metin = 392
    for metin, renk, olcek_f, kalinlik in satirlar:
        cv2.putText(sol, metin, (18, y_metin), cv2.FONT_HERSHEY_SIMPLEX, olcek_f, renk, kalinlik, cv2.LINE_AA)
        y_metin += 26

    return np.hstack([sol, sag])


def renk_dengesi_uygula(bgr: np.ndarray, harita_ort: np.ndarray, harita_std: np.ndarray, guc: float = 0.75) -> np.ndarray:
    """Oda ışığı / baskı renk kaymasını (ör. sarı lamba tonunu) referans haritaya yumuşakça hizalar."""
    x = bgr.astype(np.float32)
    m = x.mean(axis=(0, 1))
    s = np.maximum(x.std(axis=(0, 1)), 12.0)
    duz = (x - m) * (harita_std / s) + harita_ort
    karisim = (1.0 - guc) * x + guc * duz
    return np.clip(karisim, 0.0, 255.0).astype(np.uint8)


def _v4l2_ayarla(cihaz_ind: int | None, kontroller: str) -> bool:
    """Linux V4L2 kamerasına (Logitech C270 vb.) 50Hz / pozlama / beyaz dengesi kontrolü gönderir."""
    if cihaz_ind is None or sys.platform != "linux" or shutil.which("v4l2-ctl") is None:
        return False
    dev = f"/dev/video{cihaz_ind}"
    if not Path(dev).exists():
        return False
    try:
        res = subprocess.run(
            ["v4l2-ctl", "-d", dev, "-c", kontroller],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=1.5,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def _usb_kamera_indeksi_bul() -> int:
    """Linux'ta Wave5 VPU kodlayıcı/çözücülerini atlayıp ilk gerçek USB UVC kamerayı bulur."""
    sys_v4l = Path("/sys/class/video4linux")
    if sys_v4l.is_dir():
        for dev in sorted(sys_v4l.glob("video*"), key=lambda p: int(p.name[5:]) if p.name[5:].isdigit() else 999):
            ad_dosya = dev / "name"
            ad = ad_dosya.read_text(encoding="utf-8", errors="ignore").strip().lower() if ad_dosya.is_file() else ""
            if "wave5" in ad or "vpu" in ad or "codec" in ad:
                continue
            ind = int(dev.name[5:])
            cap = cv2.VideoCapture(ind, cv2.CAP_V4L2)
            if cap.isOpened():
                ok, _ = cap.read()
                cap.release()
                if ok:
                    return ind
            else:
                cap.release()
    return 0


def kamera_kaynagi_ac(kaynak: str) -> cv2.VideoCapture:
    """USB indeks ('0', 'auto'), MIPI CSI ('imx219') veya Ethernet RTSP ('rtsp://...') kaynağını açar."""
    s = str(kaynak).strip()
    if s.lower() == "auto":
        s = str(_usb_kamera_indeksi_bul())
        print(f"Otomatik seçilen USB kamera indeksi: /dev/video{s}", flush=True)
    if s.lower() == "imx219":
        # T3-GEM-O1 (TI AM67A) donanımsal ISP (VPAC VISS) + multi-scaler GStreamer boru hattı
        gst = (
            "v4l2src device=/dev/video-imx219-cam0 io-mode=5 ! "
            "video/x-bayer, width=1920, height=1080, format=rggb ! "
            "queue leaky=2 ! "
            "tiovxisp sensor-name=SENSOR_SONY_IMX219_RPI "
            "dcc-isp-file=/opt/imaging/imx219/linear/dcc_viss.bin "
            "sink_0::dcc-2a-file=/opt/imaging/imx219/linear/dcc_2a.bin "
            "sink_0::device=/dev/v4l-imx219-subdev0 format-msb=7 ! "
            "video/x-raw, format=NV12 ! "
            "tiovxmultiscaler ! "
            "video/x-raw, format=NV12, width=640, height=360 ! "
            "videoconvert ! video/x-raw, format=BGR ! "
            "appsink drop=true max-buffers=1"
        )
        cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)
        if not cap.isOpened():
            raise RuntimeError(
                "IMX219 MIPI CSI kamerası açılamadı. "
                "Önce `/boot/uEnv.txt` overlay'inin ve `sudo gem-camera-setup` komutunun çalıştığından emin olun."
            )
        return cap
    if s.isdigit():
        cap = cv2.VideoCapture(int(s), cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(int(s))
        if not cap.isOpened():
            raise RuntimeError(f"USB kamera açılamadı: indeks {s} (Linux'ta `ls /dev/video*` ile kontrol edin)")
        # Logitech C270 vb. sabit odaklı kameralarda 25-35 cm yükseklikte keskin dijital zoom için 720p MJPG
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    cap = cv2.VideoCapture(s, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap = cv2.VideoCapture(s)
    if not cap.isOpened():
        raise RuntimeError(f"Video/RTSP kaynağı açılamadı: {s}")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class _CanliKonumYumusatici:
    """Anlık baskı çizgisi / bulanıklık kaynaklı 1-2 karelik sıçramaları eler, sürekli hareketi pürüzsüz izler."""

    def __init__(self, sicrama_esigi_px: float = 220.0, onay_karesi: int = 3) -> None:
        self.sicrama_esigi_px = float(sicrama_esigi_px)
        self.onay_karesi = int(onay_karesi)
        self.x: float | None = None
        self.y: float | None = None
        self._aday_sayac = 0
        self._aday_x = 0.0
        self._aday_y = 0.0

    def sifirla(self) -> None:
        self.x = None
        self.y = None
        self._aday_sayac = 0

    def guncelle(self, fx: float, fy: float) -> tuple[float, float]:
        if self.x is None or self.y is None:
            self.x, self.y = fx, fy
            self._aday_sayac = 0
            return self.x, self.y

        mesafe = math.hypot(fx - self.x, fy - self.y)
        if mesafe <= self.sicrama_esigi_px:
            self._aday_sayac = 0
            self.x += 0.35 * (fx - self.x)
            self.y += 0.35 * (fy - self.y)
            return self.x, self.y

        # Uzak sıçrama: yalnızca arka arkaya tutarlı kareler gelirse yeni konuma geç
        if self._aday_sayac > 0 and math.hypot(fx - self._aday_x, fy - self._aday_y) <= self.sicrama_esigi_px:
            self._aday_sayac += 1
        else:
            self._aday_sayac = 1
        self._aday_x, self._aday_y = fx, fy

        if self._aday_sayac >= self.onay_karesi:
            self.x, self.y = fx, fy
            self._aday_sayac = 0
        return self.x, self.y


class _WebDurumu:
    def __init__(self, baslangic_zoom: float = 1.6, renk_dengesi: bool = False, harita_w: int = 2048, harita_h: int = 2048, panel_w: int = 640) -> None:
        self.kilit = threading.Lock()
        self.son_jpeg: bytes | None = None
        self.zoom = baslangic_zoom
        self.renk_dengesi = renk_dengesi
        self.sifirla_istegi = False
        self.v4l2_kilit_istegi = False
        self.v4l2_ae_kilitli = False
        self.mod = "kamera"  # "kamera" | "rota"
        self.harita_w = int(harita_w)
        self.harita_h = int(harita_h)
        self.panel_w = int(panel_w)
        self.noktalar: list[tuple[float, float]] = []
        self.ucus_kareleri: list[tuple[float, float]] = []
        self.ucus_indis: int = 0
        self.ucus_aktif: bool = False


def _rota_ornekle(noktalar: list[tuple[float, float]], adim_px: float = 18.0) -> list[tuple[float, float]]:
    if len(noktalar) < 2:
        return list(noktalar)
    kareler: list[tuple[float, float]] = []
    for i in range(len(noktalar) - 1):
        x1, y1 = noktalar[i]
        x2, y2 = noktalar[i + 1]
        mes = math.hypot(x2 - x1, y2 - y1)
        n = max(2, int(round(mes / max(adim_px, 4.0))))
        for k in range(n):
            t = k / n
            kareler.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))
    kareler.append(noktalar[-1])
    return kareler


def web_sunucusu_baslat(durum: _WebDurumu, port: int) -> ThreadingHTTPServer:
    """Minimal OS (ekransız) üzerinde canlı kamera + tıklamalı kamerasız NPU rota testi sunar."""
    sol_oran = 380.0 / (380.0 + float(durum.panel_w))
    html_sayfa = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>T3-GEM-O1 GPS-Denied Geoloc</title>"
        "<style>body{background:#111;color:#eee;font-family:sans-serif;text-align:center;margin:10px}"
        ".bar{margin:6px 0}button{padding:7px 14px;margin:4px;font-size:14px;border-radius:6px;border:none;cursor:pointer;"
        "background:#0ea5e9;color:#fff}button.m1{background:#16a34a}button.m2{background:#d97706}button.go{background:#2563eb}"
        "button.clr{background:#475569}#info{font-size:13px;color:#cbd5e1;margin:4px}"
        "img{max-width:98vw;max-height:80vh;border:2px solid #333;border-radius:8px;cursor:crosshair}"
        "</style></head><body>"
        "<h3>T3-GEM-O1 Canli Gorsel Konumlandirma</h3>"
        "<div class='bar'>"
        "<button class='m1' onclick=\"setMode('kamera')\">Mod 1: Canli Kamera</button>"
        "<button class='m2' onclick=\"setMode('rota')\">Mod 2: Kamerasiz Rota Ciz (NPU)</button>"
        "<button class='go' onclick=\"fetch('/cmd/fly')\">Rotayi Ucur</button>"
        "<button class='clr' onclick=\"fetch('/cmd/clear_wp')\">Rota Temizle</button>"
        "</div><div class='bar'>"
        "<button onclick=\"fetch('/cmd/zoom_in')\">Zoom +</button>"
        "<button onclick=\"fetch('/cmd/zoom_out')\">Zoom -</button>"
        "<button onclick=\"fetch('/cmd/color')\">Renk Dengesi Ac/Kapat</button>"
        "<button onclick=\"fetch('/cmd/v4l2_lock')\">Pozlama/WB Kilitle</button>"
        "<button onclick=\"fetch('/cmd/reset')\">Filtreyi Sifirla</button>"
        "</div><div id='info'>Aktif Mod: Canli Kamera | Kamerasiz test icin 'Mod 2' secip haritaya tiklayarak rota cizin ve 'Rotayi Ucur' basin.</div>"
        "<img id='view' src='/stream.mjpg'/>"
        f"<script>const SOL={sol_oran:.6f};"
        "function setMode(m){fetch('/cmd/mode?m='+m);document.getElementById('info').innerText="
        "(m==='kamera'?'Aktif Mod: Canli Kamera (USB / NPU)':'Aktif Mod: Kamerasiz Rota Ciz (NPU) -> Sagdaki haritaya tiklayip nokta ekleyin, sonra Rotayi Ucur basin!');}"
        "document.getElementById('view').addEventListener('click',function(e){"
        "const r=this.getBoundingClientRect();const rx=(e.clientX-r.left)/r.width;const ry=(e.clientY-r.top)/r.height;"
        "if(rx>SOL){const mx=(rx-SOL)/(1.0-SOL);fetch('/cmd/add_wp?nx='+mx.toFixed(4)+'&ny='+ry.toFixed(4));}"
        "});</script></body></html>"
    ).encode("utf-8")

    class Isleyici(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            u = urlparse(self.path)
            yol = u.path
            qs = parse_qs(u.query)
            if yol == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(html_sayfa)
            elif yol == "/cmd/mode":
                m = (qs.get("m", ["kamera"])[0]).strip().lower()
                if m in ("kamera", "rota"):
                    with durum.kilit:
                        durum.mod = m
                        durum.ucus_aktif = False
                        durum.sifirla_istegi = True
                self.send_response(204)
                self.end_headers()
            elif yol == "/cmd/add_wp":
                try:
                    nx = float(qs["nx"][0])
                    ny = float(qs["ny"][0])
                    if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
                        with durum.kilit:
                            durum.mod = "rota"
                            durum.ucus_aktif = False
                            px = max(120.0, min(durum.harita_w - 120.0, nx * durum.harita_w))
                            py = max(120.0, min(durum.harita_h - 120.0, ny * durum.harita_h))
                            durum.noktalar.append((px, py))
                except (KeyError, ValueError):
                    pass
                self.send_response(204)
                self.end_headers()
            elif yol == "/cmd/clear_wp":
                with durum.kilit:
                    durum.noktalar.clear()
                    durum.ucus_kareleri.clear()
                    durum.ucus_indis = 0
                    durum.ucus_aktif = False
                    durum.sifirla_istegi = True
                self.send_response(204)
                self.end_headers()
            elif yol == "/cmd/fly":
                with durum.kilit:
                    if len(durum.noktalar) >= 2:
                        durum.mod = "rota"
                        durum.ucus_kareleri = _rota_ornekle(durum.noktalar, adim_px=18.0)
                        durum.ucus_indis = 0
                        durum.ucus_aktif = True
                        durum.sifirla_istegi = True
                self.send_response(204)
                self.end_headers()
            elif yol == "/cmd/zoom_in":
                with durum.kilit:
                    durum.zoom = min(3.5, round(durum.zoom + 0.15, 2))
                self.send_response(204)
                self.end_headers()
            elif yol == "/cmd/zoom_out":
                with durum.kilit:
                    durum.zoom = max(1.0, round(durum.zoom - 0.15, 2))
                self.send_response(204)
                self.end_headers()
            elif yol == "/cmd/color":
                with durum.kilit:
                    durum.renk_dengesi = not durum.renk_dengesi
                self.send_response(204)
                self.end_headers()
            elif yol == "/cmd/v4l2_lock":
                with durum.kilit:
                    durum.v4l2_kilit_istegi = True
                self.send_response(204)
                self.end_headers()
            elif yol == "/cmd/reset":
                with durum.kilit:
                    durum.sifirla_istegi = True
                self.send_response(204)
                self.end_headers()
            elif yol == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                self.end_headers()
                try:
                    while True:
                        with durum.kilit:
                            veri = durum.son_jpeg
                        if veri is not None:
                            self.wfile.write(b"--FRAME\r\nContent-Type: image/jpeg\r\n")
                            self.wfile.write(f"Content-Length: {len(veri)}\r\n\r\n".encode("ascii"))
                            self.wfile.write(veri)
                            self.wfile.write(b"\r\n")
                        time.sleep(0.03)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_response(404)
                self.end_headers()

    sunucu = ThreadingHTTPServer(("0.0.0.0", port), Isleyici)
    t = threading.Thread(target=sunucu.serve_forever, daemon=True)
    t.start()
    return sunucu


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="Canlı GPS-Denied Görsel Konumlandırma Demosu.")
    ayristirici.add_argument("--model", type=Path, default=Path("model/student_geoloc.onnx"))
    ayristirici.add_argument("--indeks", type=Path, default=Path("model/harita_indeksi.npz"))
    ayristirici.add_argument("--artefakt", type=Path, default=Path("model/tidl_artifacts"))
    ayristirici.add_argument("--harita", type=Path, required=True, help="Görselleştirme / simülasyon haritası")
    ayristirici.add_argument("--kamera", type=str, default="0", help="USB indeks ('0'), 'imx219' (CSI) veya 'rtsp://...'")
    ayristirici.add_argument("--zoom", type=float, default=1.6, help="Başlangıç dijital yakınlaştırma (1.0 - 3.5)")
    ayristirici.add_argument("--simulasyon", action="store_true", help="Kamera yerine harita üstünde İHA uçuşu simüle et")
    ayristirici.add_argument("--kare-sayisi", type=int, default=120, help="Simülasyonda üretilecek kare sayısı")
    ayristirici.add_argument("--video", type=Path, default=None, help="Çıktı MP4 video kaydı yolu")
    ayristirici.add_argument("--tam-ekran", action="store_true", help="HDMI monitörde tam ekran aç")
    ayristirici.add_argument("--web", action="store_true", help="Minimal OS için ekransız yerel MJPEG web yayını aç")
    ayristirici.add_argument("--port", type=int, default=8080, help="--web için HTTP port numarası")
    ayristirici.add_argument("--basliksiz", action="store_true", help="Ekran penceresi açmadan (headless) çalıştır")
    ayristirici.add_argument("--sadece-cpu", action="store_true")
    ayarlar = ayristirici.parse_args()

    harita = cv2.imread(str(ayarlar.harita), cv2.IMREAD_COLOR)
    if harita is None:
        raise FileNotFoundError(f"Harita okunamadı: {ayarlar.harita}")

    indeks = HaritaIndeksi.yukle(ayarlar.indeks)
    kodlayici = GoruntuKodlayici(
        onnx_yolu=ayarlar.model,
        artefakt_dizini=ayarlar.artefakt,
        sadece_cpu=ayarlar.sadece_cpu,
        girdi_boyutu=indeks.karo_boyutu,
    )
    kodlayici.isin(3)
    print(f"Aktif sağlayıcı: {kodlayici.aktif_saglayici}", flush=True)
    filtre = ZamansalKonumFiltresi(
        indeks=indeks,
        sigma_px=max(180.0, indeks.adim * 2.0),
        olabilirlik_beta=2.2,
        yeniden_kilit_eps=0.03,
    )
    takipci = CiftHipotezliTakipci(
        indeks=indeks,
        yerel_yaricap=max(240.0, indeks.adim * 2.2),
        sigma_px=max(115.0, indeks.adim * 1.05),
        maks_adim_px=48.0,
    )
    iz_parcalari: list[deque[tuple[float, float]]] = [deque(maxlen=250)]

    panel_h = 640
    harita_h, harita_w = harita.shape[:2]
    harita_ort = harita.astype(np.float32).mean(axis=(0, 1))
    harita_std = np.maximum(harita.astype(np.float32).std(axis=(0, 1)), 12.0)
    panel_w = int(round(harita_w * (panel_h / harita_h)))
    harita_onizleme = cv2.resize(harita, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    olcek_x = panel_w / harita_w
    olcek_y = panel_h / harita_h

    filtre_izi: deque[tuple[float, float]] = deque(maxlen=150)
    gercek_izi: deque[tuple[float, float]] | None = deque(maxlen=150) if ayarlar.simulasyon else None

    video_yazici = None
    if ayarlar.video:
        ayarlar.video.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_yazici = cv2.VideoWriter(str(ayarlar.video), fourcc, 15.0, (380 + panel_w, panel_h))

    web_durumu = _WebDurumu(baslangic_zoom=ayarlar.zoom, renk_dengesi=False, harita_w=harita_w, harita_h=harita_h, panel_w=panel_w)
    web_sunucu = None
    ekran_yok = ayarlar.basliksiz or ayarlar.web
    if ayarlar.web:
        web_sunucu = web_sunucusu_baslat(web_durumu, ayarlar.port)
        print(f"Canlı izleme arayüzü hazır -> http://192.168.7.2:{ayarlar.port} (Durdurmak için Ctrl+C)", flush=True)

    pencere_adi = "T3-GEM-O1 GPS-Denied Edge Geoloc (Cikis: q | Sifirla: r | Zoom: +/-)"
    if (not ekran_yok) and ayarlar.tam_ekran:
        cv2.namedWindow(pencere_adi, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(pencere_adi, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    if ayarlar.simulasyon:
        cx, cy = harita_w * 0.5, harita_h * 0.5
        rx, ry = harita_w * 0.30, harita_h * 0.30
        hatalar: list[float] = []
        for i in range(ayarlar.kare_sayisi):
            t = 2.0 * math.pi * (i / ayarlar.kare_sayisi)
            gx = cx + rx * math.cos(t)
            gy = cy + ry * math.sin(2.0 * t) * 0.7
            aci = (i * 4.5) % 360.0
            olcek = 1.0 + 0.08 * math.sin(t * 2.0)

            kare = haritadan_iha_karesi_uret(harita, gx, gy, aci, olcek, indeks.karo_boyutu)
            vektor, ms = kodlayici.kodla(kare)
            t_f = time.perf_counter()
            sonuc = filtre.guncelle(vektor)
            toplam_ms = ms + (time.perf_counter() - t_f) * 1000.0
            hata = math.hypot(sonuc.x - gx, sonuc.y - gy)
            hatalar.append(hata)

            filtre_izi.append((sonuc.x, sonuc.y))
            assert gercek_izi is not None
            gercek_izi.append((gx, gy))

            panel = gorsel_panel_olustur(
                kamera_karesi=kare,
                harita_onizleme=harita_onizleme,
                olcek_x=olcek_x,
                olcek_y=olcek_y,
                filtre_izi=filtre_izi,
                ham_xy=(sonuc.ham_x, sonuc.ham_y),
                gercek_izi=gercek_izi,
                bilgi={
                    "saglayici": kodlayici.aktif_saglayici,
                    "fps": 1000.0 / max(toplam_ms, 0.1),
                    "ms": toplam_ms,
                    "fx": sonuc.x,
                    "fy": sonuc.y,
                    "benzerlik": sonuc.benzerlik,
                    "hata_px": hata,
                    "zoom": 1.0,
                },
            )
            if video_yazici is not None:
                video_yazici.write(panel)
            if ayarlar.web:
                ok_jpg, buf = cv2.imencode(".jpg", panel, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok_jpg:
                    with web_durumu.kilit:
                        web_durumu.son_jpeg = buf.tobytes()
            if not ekran_yok:
                cv2.imshow(pencere_adi, panel)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
        print(
            f"Simulasyon tamamlandi ({len(hatalar)} kare) | "
            f"Ort. Hata: {np.mean(hatalar):.1f} px | Medyan Hata: {np.median(hatalar):.1f} px"
        )
    else:
        cap = None
        usb_ind: int | None = None
        try:
            k_str = str(ayarlar.kamera).strip()
            if k_str.lower() == "auto":
                usb_ind = _usb_kamera_indeksi_bul()
                print(f"Otomatik seçilen USB kamera indeksi: /dev/video{usb_ind}", flush=True)
                cap = kamera_kaynagi_ac(str(usb_ind))
            else:
                if k_str.isdigit():
                    usb_ind = int(k_str)
                cap = kamera_kaynagi_ac(k_str)
            if usb_ind is not None:
                # 50Hz şebeke titremesini ve düşük ışıkta hareket bulanıklığını (dinamik FPS düşüşünü) önle
                _v4l2_ayarla(
                    usb_ind,
                    "power_line_frequency=1,exposure_dynamic_framerate=0,sharpness=24,white_balance_automatic=1,auto_exposure=3",
                )
        except Exception as err:
            if ayarlar.web:
                print(f"UYARI: Kamera açılamadı ({err}); doğrudan Kamerasız Rota Çiz (NPU) modunda açılıyor.", flush=True)
                web_durumu.mod = "rota"
            else:
                raise

        rota_gercek_izi: deque[tuple[float, float]] = deque(maxlen=400)
        onceki_gri128: np.ndarray | None = None
        hann_pencere = cv2.createHanningWindow((128, 128), cv2.CV_32F)
        kamera_kare_sayac = 0
        wb_kilitlendi = False
        try:
            while True:
                with web_durumu.kilit:
                    if web_durumu.sifirla_istegi:
                        takipci.sifirla()
                        filtre_izi.clear()
                        iz_parcalari.clear()
                        iz_parcalari.append(deque(maxlen=180))
                        rota_gercek_izi.clear()
                        onceki_gri128 = None
                        web_durumu.sifirla_istegi = False
                    if web_durumu.v4l2_kilit_istegi:
                        web_durumu.v4l2_kilit_istegi = False
                        if usb_ind is not None:
                            if not web_durumu.v4l2_ae_kilitli:
                                _v4l2_ayarla(usb_ind, "white_balance_automatic=0,auto_exposure=1")
                                web_durumu.v4l2_ae_kilitli = True
                                wb_kilitlendi = True
                                print("V4L2: Beyaz dengesi ve pozlama mevcut harita ışığında kilitlendi.", flush=True)
                            else:
                                _v4l2_ayarla(usb_ind, "white_balance_automatic=1,auto_exposure=3")
                                web_durumu.v4l2_ae_kilitli = False
                                wb_kilitlendi = False
                                kamera_kare_sayac = 0
                                print("V4L2: Otomatik pozlama/WB açıldı (20 kare sonra WB yeniden kilitlenecek).", flush=True)
                    aktif_mod = web_durumu.mod
                    aktif_zoom = web_durumu.zoom
                    renk_aktif = web_durumu.renk_dengesi
                    noktalar_kopya = list(web_durumu.noktalar)
                    ucus_aktif = web_durumu.ucus_aktif
                    ucus_kare = None
                    ucus_indis = web_durumu.ucus_indis
                    if aktif_mod == "rota" and ucus_aktif and web_durumu.ucus_kareleri:
                        ucus_kare = web_durumu.ucus_kareleri[ucus_indis]
                        if ucus_indis + 1 < len(web_durumu.ucus_kareleri):
                            web_durumu.ucus_indis += 1
                        else:
                            web_durumu.ucus_aktif = False

                if aktif_mod == "rota":
                    harita_cizim = harita_onizleme.copy()
                    if len(noktalar_kopya) >= 2:
                        pts_wp = np.array([[int(x * olcek_x), int(y * olcek_y)] for x, y in noktalar_kopya], dtype=np.int32)
                        cv2.polylines(harita_cizim, [pts_wp], False, (0, 215, 255), 2, cv2.LINE_AA)
                    for wi, (wx, wy) in enumerate(noktalar_kopya, start=1):
                        px_i, py_i = int(wx * olcek_x), int(wy * olcek_y)
                        cv2.circle(harita_cizim, (px_i, py_i), 6, (0, 215, 255), -1, cv2.LINE_AA)
                        cv2.putText(harita_cizim, str(wi), (px_i + 7, py_i - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

                    if ucus_kare is not None:
                        gx, gy = ucus_kare
                        aci = (ucus_indis * 4.0) % 360.0
                        olcek = 1.0 + 0.05 * math.sin(ucus_indis * 0.15)
                        kare_sim = haritadan_iha_karesi_uret(harita, gx, gy, aci, olcek, indeks.karo_boyutu)
                        vektor, ms = kodlayici.kodla(kare_sim)
                        t_f = time.perf_counter()
                        dur = takipci.guncelle(vektor)
                        toplam_ms = ms + (time.perf_counter() - t_f) * 1000.0
                        hata_px = math.hypot(dur.x - gx, dur.y - gy)
                        if dur.yeniden_kilitlendi and iz_parcalari[-1]:
                            iz_parcalari.append(deque(maxlen=250))
                            if len(iz_parcalari) > 8:
                                iz_parcalari.pop(0)
                        iz_parcalari[-1].append((dur.x, dur.y))
                        filtre_izi.append((dur.x, dur.y))
                        rota_gercek_izi.append((gx, gy))
                        panel = gorsel_panel_olustur(
                            kamera_karesi=kare_sim,
                            harita_onizleme=harita_cizim,
                            olcek_x=olcek_x,
                            olcek_y=olcek_y,
                            filtre_izi=filtre_izi,
                            ham_xy=(dur.ham_x, dur.ham_y),
                            gercek_izi=rota_gercek_izi,
                            bilgi={
                                "saglayici": kodlayici.aktif_saglayici,
                                "fps": 1000.0 / max(toplam_ms, 0.1),
                                "ms": toplam_ms,
                                "fx": dur.x,
                                "fy": dur.y,
                                "benzerlik": dur.benzerlik,
                                "hata_px": hata_px,
                                "iz_parcalari": iz_parcalari,
                                "golge_xy": dur.golge_xy,
                                "golge_agirlik": dur.golge_agirlik,
                                "zoom": 1.0,
                            },
                        )
                        time.sleep(0.03)
                    else:
                        if noktalar_kopya:
                            lx, ly = noktalar_kopya[-1]
                            kare_oniz = haritadan_iha_karesi_uret(harita, lx, ly, 0.0, 1.0, indeks.karo_boyutu)
                        else:
                            kare_oniz = np.full((224, 224, 3), 30, dtype=np.uint8)
                            cv2.putText(kare_oniz, "Haritaya tikla", (22, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 230, 255), 2, cv2.LINE_AA)
                        son_x, son_y = filtre_izi[-1] if filtre_izi else (harita_w * 0.5, harita_h * 0.5)
                        panel = gorsel_panel_olustur(
                            kamera_karesi=kare_oniz,
                            harita_onizleme=harita_cizim,
                            olcek_x=olcek_x,
                            olcek_y=olcek_y,
                            filtre_izi=filtre_izi,
                            ham_xy=(son_x, son_y),
                            gercek_izi=rota_gercek_izi if rota_gercek_izi else None,
                            bilgi={
                                "saglayici": kodlayici.aktif_saglayici,
                                "fps": 0.0,
                                "ms": 0.0,
                                "fx": son_x,
                                "fy": son_y,
                                "benzerlik": 0.0,
                                "zoom": 1.0,
                            },
                        )
                        time.sleep(0.08)
                else:
                    if cap is None:
                        time.sleep(0.05)
                        continue
                    ok, kare = cap.read()
                    if not ok:
                        break
                    kamera_kare_sayac += 1
                    if usb_ind is not None and (not wb_kilitlendi) and kamera_kare_sayac == 20:
                        # Oda ışığı beyaz dengesi oturduktan sonra AWB'yi kilitle (renk pompalamasını keser)
                        if _v4l2_ayarla(usb_ind, "white_balance_automatic=0"):
                            wb_kilitlendi = True
                            print("V4L2: Oda ışığı beyaz dengesi (AWB) otomatik kilitlendi.", flush=True)
                    kare_kirp = kare_ortadan_kirp(kare, zoom=aktif_zoom)
                    kare_model = renk_dengesi_uygula(kare_kirp, harita_ort, harita_std) if renk_aktif else kare_kirp
                    # Hareket bulanıklığı (Laplacian), boş duvar/masa reddi (merkez kontrast) ve yönlü optik akış (<0.5 ms CPU)
                    gri = cv2.cvtColor(cv2.resize(kare_model, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                    merkez_gri = gri[32:192, 32:192]
                    netlik = float(cv2.Laplacian(merkez_gri, cv2.CV_64F).var())
                    doku_std = float(merkez_gri.std())
                    gri128 = cv2.resize(gri, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
                    hareket_px = 5.0
                    optik_delta_xy: tuple[float, float] | None = None
                    if onceki_gri128 is not None:
                        (dx_opt, dy_opt), resp_opt = cv2.phaseCorrelate(onceki_gri128, gri128, hann_pencere)
                        if resp_opt > 0.12:
                            hareket_px = float(math.hypot(dx_opt, dy_opt))
                        if resp_opt > 0.22:
                            olcek_224 = float(indeks.karo_boyutu) / 128.0
                            optik_delta_xy = (float(dx_opt) * olcek_224, float(dy_opt) * olcek_224)
                    onceki_gri128 = gri128

                    vektor, ms = kodlayici.kodla(kare_model)
                    t_f = time.perf_counter()
                    if doku_std >= 24.0 and netlik >= 18.0:
                        dur = takipci.guncelle(vektor, hareket_px=hareket_px, optik_delta_xy=optik_delta_xy)
                        toplam_ms = ms + (time.perf_counter() - t_f) * 1000.0
                        if dur.kilitli:
                            if dur.yeniden_kilitlendi and iz_parcalari[-1]:
                                iz_parcalari.append(deque(maxlen=180))
                                if len(iz_parcalari) > 2:
                                    iz_parcalari.pop(0)
                            iz_parcalari[-1].append((dur.x, dur.y))
                            filtre_izi.append((dur.x, dur.y))
                        son_fx, son_fy = dur.x, dur.y
                        son_hx, son_hy = dur.ham_x, dur.ham_y
                        son_benz = dur.benzerlik
                        son_ak, son_ga, son_gxy = dur.aktif_agirlik, dur.golge_agirlik, dur.golge_xy
                        son_z = dur.z_skor
                    else:
                        # Bulanık / A4 birleşim çizgisi karesinde VPR yerine yönlü optik akışla akıcı ilerle (HOP)
                        hold_xy = takipci.optik_akis_ile_ilerlet(optik_delta_xy) if doku_std >= 18.0 else None
                        toplam_ms = ms + (time.perf_counter() - t_f) * 1000.0
                        if hold_xy is not None:
                            son_fx, son_fy = hold_xy
                            iz_parcalari[-1].append((son_fx, son_fy))
                            filtre_izi.append((son_fx, son_fy))
                        else:
                            son_fx, son_fy = filtre_izi[-1] if filtre_izi else (harita_w * 0.5, harita_h * 0.5)
                        son_hx, son_hy = son_fx, son_fy
                        son_benz = 0.0
                        son_ak, son_ga, son_gxy = takipci.aktif_agirlik, takipci.golge_agirlik, None
                        son_z = 0.0

                    panel = gorsel_panel_olustur(
                        kamera_karesi=kare_model,
                        harita_onizleme=harita_onizleme,
                        olcek_x=olcek_x,
                        olcek_y=olcek_y,
                        filtre_izi=filtre_izi,
                        ham_xy=(son_hx, son_hy),
                        gercek_izi=None,
                        bilgi={
                            "saglayici": kodlayici.aktif_saglayici,
                            "fps": 1000.0 / max(toplam_ms, 0.1),
                            "ms": toplam_ms,
                            "fx": son_fx,
                            "fy": son_fy,
                            "benzerlik": son_benz,
                            "aktif_agirlik": son_ak,
                            "golge_agirlik": son_ga,
                            "golge_xy": son_gxy,
                            "z_skor": son_z,
                            "iz_parcalari": iz_parcalari,
                            "zoom": aktif_zoom,
                        },
                    )
                if video_yazici is not None:
                    video_yazici.write(panel)
                if ayarlar.web:
                    ok_jpg, buf = cv2.imencode(".jpg", panel, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if ok_jpg:
                        with web_durumu.kilit:
                            web_durumu.son_jpeg = buf.tobytes()
                elif ayarlar.basliksiz:
                    print(
                        f"X={filtre_izi[-1][0]:.1f} Y={filtre_izi[-1][1]:.1f}",
                        flush=True,
                    )
                else:
                    cv2.imshow(pencere_adi, panel)
                    tus = cv2.waitKey(1) & 0xFF
                    if tus in (ord("q"), 27):
                        break
                    elif tus == ord("c"):
                        with web_durumu.kilit:
                            web_durumu.renk_dengesi = not web_durumu.renk_dengesi
                    elif tus == ord("r"):
                        takipci.sifirla()
                        filtre_izi.clear()
                        iz_parcalari.clear()
                        iz_parcalari.append(deque(maxlen=250))
                        onceki_gri128 = None
                    elif tus in (ord("+"), ord("=")):
                        with web_durumu.kilit:
                            web_durumu.zoom = min(3.5, round(web_durumu.zoom + 0.15, 2))
                    elif tus in (ord("-"), ord("_")):
                        with web_durumu.kilit:
                            web_durumu.zoom = max(1.0, round(web_durumu.zoom - 0.15, 2))
        except KeyboardInterrupt:
            pass
        finally:
            if cap is not None:
                cap.release()

    if web_sunucu is not None:
        web_sunucu.shutdown()
    if video_yazici is not None:
        video_yazici.release()
    if not ekran_yok:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
