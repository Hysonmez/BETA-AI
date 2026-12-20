"""Kart üzerinde YOLOX-Nano-Lite tespitlerini tarayıcıya canlı MJPEG akışı olarak yayınlar."""
from __future__ import annotations

import argparse
import json
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from yolox_algilayici import ARAC_SINIFLARI, YoloxAlgilayici, cv2, model_yollari_coz

VARSAYILAN_MODEL = Path("/opt/model_zoo/ONR-OD-8200-yolox-nano-lite-mmdet-coco-416x416")
GORUNTU_UZANTILARI = {".jpg", ".jpeg", ".png", ".bmp"}

SINIF_RENKLERI_BGR = {
    "cukur": (0, 0, 255),
    "kasis": (0, 215, 255),
}


def kaynak_turunu_coz(kaynak: str) -> tuple[str, Any]:
    """Kamera indeksi, aygıt yolu, video dosyası veya görüntü klasörünü ayırt eder."""
    if kaynak.isdigit():
        return "kamera", int(kaynak)
    yol = Path(kaynak)
    if kaynak.startswith("/dev/video"):
        return "kamera", kaynak
    if yol.is_dir():
        dosyalar = sorted(
            p for p in yol.iterdir()
            if p.is_file() and p.suffix.lower() in GORUNTU_UZANTILARI
        )
        if not dosyalar:
            raise FileNotFoundError(f"Klasörde görüntü bulunamadı: {yol}")
        return "klasor", dosyalar
    if yol.is_file():
        return "video", str(yol)
    raise FileNotFoundError(f"Kaynak bulunamadı: {kaynak}")


def kare_uzerine_ciz(kare, sonuc: dict[str, Any], motor: str, kaynak_etiketi: str) -> None:
    """Tespit kutularını ve gerçek zamanlı gecikme/sayım şeridini kare üzerine çizer."""
    for t in sonuc["tespitler"]:
        x1, y1, x2, y2 = (int(round(v)) for v in t["kutu"])
        sinif = t["sinif"]
        if sinif in SINIF_RENKLERI_BGR:
            renk = SINIF_RENKLERI_BGR[sinif]
        elif sinif in ARAC_SINIFLARI:
            renk = (80, 220, 60)
        else:
            renk = (0, 165, 255)
        cv2.rectangle(kare, (x1, y1), (x2, y2), renk, 2)
        etiket = f"{sinif} {t['skor']:.2f}"
        cv2.putText(kare, etiket, (x1 + 3, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, renk, 2)

    h, w = kare.shape[:2]
    cv2.rectangle(kare, (0, 0), (w, 30), (20, 20, 20), -1)
    tidl_ms = sonuc["tidl"]["tidl_islem_ns"] / 1e6 if sonuc["tidl"] else 0.0
    fps = 1000.0 / max(sonuc["toplam_ms"], 1e-3)
    bilgi = (
        f"{motor.upper()} | Cikarim {sonuc['cikarim_ms']:.1f}ms | "
        f"TIDL {tidl_ms:.1f}ms | Top {sonuc['toplam_ms']:.1f}ms ({fps:.1f} FPS) | "
        f"Arac:{sonuc['arac_sayisi']} | {kaynak_etiketi}"
    )
    font_olcek = 0.42 if w < 800 else 0.50
    cv2.putText(kare, bilgi, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, font_olcek, (240, 240, 240), 1)


class AkisDurumu:
    """Çıkarım döngüsü ile HTTP istekleri arasında son JPEG kareyi paylaşır."""

    def __init__(self) -> None:
        self.kilit = threading.Condition()
        self.jpeg_baytlari: bytes | None = None
        self.son_durum: dict[str, Any] = {"durum": "baslatiliyor"}
        self.kare_sayaci = 0
        self.dur = False

    def guncelle(self, jpeg_baytlari: bytes, durum: dict[str, Any]) -> None:
        with self.kilit:
            self.jpeg_baytlari = jpeg_baytlari
            self.son_durum = durum
            self.kare_sayaci += 1
            self.kilit.notify_all()


def cikarim_dongusu(
    durum: AkisDurumu,
    algilayici: YoloxAlgilayici,
    kaynak_turu: str,
    kaynak_degeri: Any,
    motor: str,
    esik: float,
    hedef_fps: float,
    jpeg_kalite: int,
    kayit_yolu: Path | None,
) -> None:
    """Kareleri okur, modelden geçirir, çizer ve MJPEG tamponunu günceller."""
    kare_araligi = 1.0 / max(hedef_fps, 0.1)
    cap = None
    yazici = None
    dosya_indeksi = 0

    try:
        if kaynak_turu in ("kamera", "video"):
            cap = cv2.VideoCapture(kaynak_degeri)
            if not cap.isOpened():
                raise RuntimeError(f"Video/kamera açılamadı: {kaynak_degeri}")

        while not durum.dur:
            baslangic = time.monotonic()

            if kaynak_turu == "klasor":
                yol = kaynak_degeri[dosya_indeksi % len(kaynak_degeri)]
                dosya_indeksi += 1
                kare = cv2.imread(str(yol), cv2.IMREAD_COLOR)
                if kare is None:
                    continue
                etiket = yol.name
            else:
                ok, kare = cap.read()
                if not ok:
                    if kaynak_turu == "video":
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    time.sleep(0.05)
                    continue
                etiket = "canli" if kaynak_turu == "kamera" else Path(str(kaynak_degeri)).name

            sonuc = algilayici.tahmin_et(kare, skor_esigi=esik, renk_duzeni="BGR")
            kare_uzerine_ciz(kare, sonuc, motor, etiket)

            if kayit_yolu is not None:
                if yazici is None:
                    kayit_yolu.parent.mkdir(parents=True, exist_ok=True)
                    h, w = kare.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    yazici = cv2.VideoWriter(str(kayit_yolu), fourcc, min(hedef_fps, 30.0), (w, h))
                yazici.write(kare)

            ok_jpg, tampon = cv2.imencode(".jpg", kare, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_kalite])
            if ok_jpg:
                ozet = {
                    "motor": motor,
                    "kaynak": etiket,
                    "cikarim_ms": round(sonuc["cikarim_ms"], 2),
                    "uc_uca_ms": round(sonuc["toplam_ms"], 2),
                    "tidl_ms": round(sonuc["tidl"]["tidl_islem_ns"] / 1e6, 2) if sonuc["tidl"] else 0.0,
                    "arac_sayisi": sonuc["arac_sayisi"],
                    "tespitler": sonuc["tespitler"][:8],
                }
                durum.guncelle(tampon.tobytes(), ozet)

            gecen = time.monotonic() - baslangic
            bekleme = kare_araligi - gecen
            if bekleme > 0:
                time.sleep(bekleme)
    finally:
        if cap is not None:
            cap.release()
        if yazici is not None:
            yazici.release()


def handler_olustur(durum: AkisDurumu):
    html_sayfa = """<!doctype html>
<html lang="tr">
<head>
  <meta charset="utf-8">
  <title>MediMotion Canlı YOLOX-TIDL Önizleme</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #111; color: #eee; margin: 20px; text-align: center; }
    img { max-width: 95vw; max-height: 82vh; border: 1px solid #333; border-radius: 6px; background: #000; }
    .bilgi { color: #aaa; font-size: 14px; margin-top: 8px; }
  </style>
</head>
<body>
  <h2>MediMotion · O1 Canlı TIDL Önizleme</h2>
  <img src="/akis" alt="Canlı Akış">
  <p class="bilgi">Durdurmak için terminalde Ctrl+C kullanın · JSON durum: <a href="/durum.json" style="color:#6cf">/durum.json</a></p>
</body>
</html>
""".encode("utf-8")

    class AkisHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_sayfa)))
                self.end_headers()
                self.wfile.write(html_sayfa)
                return

            if self.path == "/durum.json":
                with durum.kilit:
                    govde = json.dumps(durum.son_durum, ensure_ascii=False, indent=2).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(govde)))
                self.end_headers()
                self.wfile.write(govde)
                return

            if self.path == "/akis":
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
                self.end_headers()

                son_gorulen = -1
                try:
                    while not durum.dur:
                        with durum.kilit:
                            while not durum.dur and (durum.jpeg_baytlari is None or durum.kare_sayaci == son_gorulen):
                                durum.kilit.wait(timeout=1.0)
                            if durum.dur or durum.jpeg_baytlari is None:
                                continue
                            baytlar = durum.jpeg_baytlari
                            son_gorulen = durum.kare_sayaci
                        baslik = (
                            f"--kare\r\nContent-Type: image/jpeg\r\n"
                            f"Content-Length: {len(baytlar)}\r\n\r\n"
                        ).encode("ascii")
                        self.wfile.write(baslik + baytlar + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    return
                return

            self.send_error(404)

    return AkisHandler


class TekrarKullanilabilirSunucu(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    if cv2 is None:
        raise RuntimeError("Canlı MJPEG sunucusu için OpenCV (cv2) gerekli.")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=VARSAYILAN_MODEL)
    parser.add_argument("--kaynak", default="/opt/edgeai-test-data/images",
                        help="Görüntü klasörü, video dosyası, kamera indeksi (0) veya /dev/video0")
    parser.add_argument("--motor", choices=["tidl", "cpu"], default="tidl")
    parser.add_argument("--esik", type=float, default=0.30)
    parser.add_argument("--fps", type=float, default=2.0,
                        help="Klasör döngüsünde saniyedeki kare hızı (kamera/video için üst sınır)")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--kalite", type=int, default=80)
    parser.add_argument("--kayit", type=Path, default=None, help="İsteğe bağlı MP4 çıktı yolu")
    args = parser.parse_args()

    ayarlar = model_yollari_coz(args.model_dir)
    algilayici = YoloxAlgilayici(
        model_yolu=ayarlar["model_yolu"],
        artifacts_dizini=ayarlar["artifacts_dizini"],
        tidl=(args.motor == "tidl"),
        reverse_channels=ayarlar["reverse_channels"],
        pad_degeri=ayarlar["pad_degeri"],
        siniflar=ayarlar["siniflar"],
    )
    kaynak_turu, kaynak_degeri = kaynak_turunu_coz(args.kaynak)

    durum = AkisDurumu()
    sunucu = TekrarKullanilabilirSunucu((args.host, args.port), handler_olustur(durum))

    def durdur(*_args) -> None:
        durum.dur = True
        with durum.kilit:
            durum.kilit.notify_all()
        threading.Thread(target=sunucu.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, durdur)
    signal.signal(signal.SIGTERM, durdur)

    isci = threading.Thread(
        target=cikarim_dongusu,
        args=(durum, algilayici, kaynak_turu, kaynak_degeri, args.motor, args.esik, args.fps, args.kalite, args.kayit),
        daemon=True,
    )
    isci.start()

    print(f"Canlı akış hazır: http://192.168.7.2:{args.port}/ (Kapatmak için Ctrl+C)", flush=True)
    try:
        sunucu.serve_forever()
    finally:
        durum.dur = True
        with durum.kilit:
            durum.kilit.notify_all()
        isci.join(timeout=2.0)
        sunucu.server_close()


if __name__ == "__main__":
    main()
