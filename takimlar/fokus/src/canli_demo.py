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
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parent.parent
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from src.cikarim import GoruntuKodlayici
from src.eslestirme import HaritaIndeksi
from src.zamansal_filtre import ZamansalKonumFiltresi


def kare_ortadan_kirp(bgr: np.ndarray, zoom: float = 1.0) -> np.ndarray:
    """Dikdörtgen kamera karesinden zoom oranına göre kare merkez kırpımı alır."""
    h, w = bgr.shape[:2]
    zoom = max(1.0, min(float(zoom), 3.0))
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

    if len(filtre_izi) >= 2:
        pts = np.array([[int(x * olcek_x), int(y * olcek_y)] for x, y in filtre_izi], dtype=np.int32)
        cv2.polylines(sag, [pts], False, (255, 220, 40), 3, cv2.LINE_AA)

    hx, hy = int(ham_xy[0] * olcek_x), int(ham_xy[1] * olcek_y)
    cv2.drawMarker(sag, (hx, hy), (50, 70, 255), cv2.MARKER_TILTED_CROSS, 14, 2, cv2.LINE_AA)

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
        f"T3-GEM-O1 OFFLINE | {bilgi['saglayici']} | {bilgi['fps']:.1f} FPS ({bilgi['ms']:.1f} ms) | GPS: YOK",
        (12, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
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
        (f"Benzerlik: {bilgi['benzerlik']:.3f}  |  Zoom: {bilgi.get('zoom', 1.0):.2f}x", (230, 235, 240), 0.48, 1),
        ("Baglanti: GPS YOK / INTERNET YOK", (120, 240, 160), 0.48, 1),
    ]
    if "hata_px" in bilgi:
        satirlar.append((f"Anlik Hata: {bilgi['hata_px']:.1f} px", (255, 200, 90), 0.48, 1))
    satirlar.append(("Camgobegi: Bayesci Filtre | Kirmizi: Ham", (200, 210, 220), 0.43, 1))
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


class _WebDurumu:
    def __init__(self, baslangic_zoom: float = 1.0, renk_dengesi: bool = True) -> None:
        self.kilit = threading.Lock()
        self.son_jpeg: bytes | None = None
        self.zoom = baslangic_zoom
        self.renk_dengesi = renk_dengesi
        self.sifirla_istegi = False


def web_sunucusu_baslat(durum: _WebDurumu, port: int) -> ThreadingHTTPServer:
    """Minimal OS (ekransız) üzerinde sıfır ek paketle canlı MJPEG izleme sunucusu açar."""
    html_sayfa = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>T3-GEM-O1 GPS-Denied Geoloc</title>"
        "<style>body{background:#111;color:#eee;font-family:sans-serif;text-align:center;margin:12px}"
        "button{padding:8px 16px;margin:6px;font-size:15px;border-radius:6px;border:none;cursor:pointer;"
        "background:#0ea5e9;color:#fff}img{max-width:98vw;max-height:85vh;border:2px solid #333;border-radius:8px}"
        "</style></head><body>"
        "<h3>T3-GEM-O1 Canli Gorsel Konumlandirma (100% Kart Uzerinde / Offline)</h3>"
        "<div>"
        "<button onclick=\"fetch('/cmd/zoom_in')\">Zoom +</button>"
        "<button onclick=\"fetch('/cmd/zoom_out')\">Zoom -</button>"
        "<button onclick=\"fetch('/cmd/color')\">Renk Dengesi Ac/Kapat</button>"
        "<button onclick=\"fetch('/cmd/reset')\">Filtreyi Sifirla</button>"
        "</div><img src='/stream.mjpg'/></body></html>"
    ).encode("utf-8")

    class Isleyici(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(html_sayfa)
            elif self.path == "/cmd/zoom_in":
                with durum.kilit:
                    durum.zoom = min(3.0, round(durum.zoom + 0.15, 2))
                self.send_response(204)
                self.end_headers()
            elif self.path == "/cmd/zoom_out":
                with durum.kilit:
                    durum.zoom = max(1.0, round(durum.zoom - 0.15, 2))
                self.send_response(204)
                self.end_headers()
            elif self.path == "/cmd/color":
                with durum.kilit:
                    durum.renk_dengesi = not durum.renk_dengesi
                self.send_response(204)
                self.end_headers()
            elif self.path == "/cmd/reset":
                with durum.kilit:
                    durum.sifirla_istegi = True
                self.send_response(204)
                self.end_headers()
            elif self.path == "/stream.mjpg":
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
    ayristirici.add_argument("--kamera", type=int, default=0, help="USB/CSI kamera indeksi (/dev/video0 -> 0)")
    ayristirici.add_argument("--zoom", type=float, default=1.0, help="Başlangıç dijital yakınlaştırma (1.0 - 3.0)")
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
    filtre = ZamansalKonumFiltresi(indeks=indeks, sigma_px=max(180.0, indeks.adim * 2.0))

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

    web_durumu = _WebDurumu(baslangic_zoom=ayarlar.zoom)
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
        cap = cv2.VideoCapture(ayarlar.kamera)
        if not cap.isOpened():
            raise RuntimeError(f"Kamera açılamadı: indeks {ayarlar.kamera} (Linux'ta `ls /dev/video*` ile kontrol edin)")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        try:
            while True:
                ok, kare = cap.read()
                if not ok:
                    break
                with web_durumu.kilit:
                    if web_durumu.sifirla_istegi:
                        filtre.sifirla()
                        filtre_izi.clear()
                        web_durumu.sifirla_istegi = False
                    aktif_zoom = web_durumu.zoom
                    renk_aktif = web_durumu.renk_dengesi

                kare_kirp = kare_ortadan_kirp(kare, zoom=aktif_zoom)
                kare_model = renk_dengesi_uygula(kare_kirp, harita_ort, harita_std) if renk_aktif else kare_kirp
                vektor, ms = kodlayici.kodla(kare_model)
                t_f = time.perf_counter()
                sonuc = filtre.guncelle(vektor)
                toplam_ms = ms + (time.perf_counter() - t_f) * 1000.0
                filtre_izi.append((sonuc.x, sonuc.y))

                panel = gorsel_panel_olustur(
                    kamera_karesi=kare_model,
                    harita_onizleme=harita_onizleme,
                    olcek_x=olcek_x,
                    olcek_y=olcek_y,
                    filtre_izi=filtre_izi,
                    ham_xy=(sonuc.ham_x, sonuc.ham_y),
                    gercek_izi=None,
                    bilgi={
                        "saglayici": kodlayici.aktif_saglayici,
                        "fps": 1000.0 / max(toplam_ms, 0.1),
                        "ms": toplam_ms,
                        "fx": sonuc.x,
                        "fy": sonuc.y,
                        "benzerlik": sonuc.benzerlik,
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
                        f"X={sonuc.x:.1f} Y={sonuc.y:.1f} benz={sonuc.benzerlik:.3f} ms={toplam_ms:.1f}",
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
                        filtre.sifirla()
                        filtre_izi.clear()
                    elif tus in (ord("+"), ord("=")):
                        with web_durumu.kilit:
                            web_durumu.zoom = min(3.0, round(web_durumu.zoom + 0.15, 2))
                    elif tus in (ord("-"), ord("_")):
                        with web_durumu.kilit:
                            web_durumu.zoom = max(1.0, round(web_durumu.zoom - 0.15, 2))
        except KeyboardInterrupt:
            pass
        finally:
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
