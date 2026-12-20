#!/usr/bin/env python3
"""Canlı uygulama: kameradan ya da ağ akışından görüntü alır, kartta (TIDL) insan tespiti yapar.

Görüntü kaynağı:
  --kamera 0                          USB/UVC kamera (V4L2)
  --kamera "v4l2src ... ! appsink"    GStreamer hattı (ör. MIPI CSI kamera)
  --kamera http://localhost:8081/video
                                      ağ akışı: MJPEG (ör. telefon kamerası uygulaması; SSH ters tüneliyle
                                      karta aktarılır) ya da OpenCV'nin açabildiği RTSP/HTTP akışı
  --video demo.mp4 | --video kareler/ video dosyası ya da sıralı görüntü klasörü (kamerası olmayan kartta)
Canlı kaynaklarda her çıkarım en güncel kareyi kullanır; çıkarım kameradan yavaş olduğunda eski kareler
tamponda birikip görüntüyü geciktirmez. --gercek-zaman ile video da kamera gibi davranır: çıkarım sürerken
geçen zamana denk gelen kareler atlanır, video kendi hızında akar.

Sonuç:
  --yayin 8080    tarayıcıdan http://<kart-ip>:8080 açılır; yalın MJPEG akışı /akis, ölçümler /durum (JSON)
  --kaydet a.mp4  işlenmiş görüntüyü dosyaya yazar
  --goster        kartta masaüstü varsa pencerede gösterir
Konsola saniyede bir: FPS, çıkarım süresi ve görülen insan sayısı yazılır.

Örnekler (kartta, root, /opt/t3-edgeai-env yüklü):
  python3 src/canli.py --kamera 0 --yayin 8080
  python3 src/canli.py --kamera http://localhost:8081/video --yayin 8080
  python3 src/canli.py --video demo.mp4 --gercek-zaman --dongu --yayin 8080
  python3 src/canli.py --video ornek.mp4 --kaydet cikti.mp4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tespit import InsanDedektoru  # noqa: E402

GORUNTU_UZANTILARI = (".jpg", ".jpeg", ".png", ".bmp")
KLASOR_KARE_HIZI = 6.0  # görüntü klasörü için varsayılan kare hızı (--kare-hizi ile değişir)


# --------------------------------------------------------------------------- görüntü kaynakları


class KlasorKaynagi:
    """Sıralı görüntü dosyalarını video gibi okur (ör. VisDrone-VID dizisi). cv2.VideoCapture arayüzü."""

    def __init__(self, klasor: Path, kare_hizi: float):
        self.dosyalar = sorted(p for p in klasor.iterdir() if p.suffix.lower() in GORUNTU_UZANTILARI)
        self.kare_hizi = kare_hizi
        self.sira = 0

    def isOpened(self) -> bool:  # noqa: N802
        return bool(self.dosyalar)

    def grab(self) -> bool:
        if self.sira >= len(self.dosyalar):
            return False
        self.sira += 1
        return True

    def read(self):
        while self.sira < len(self.dosyalar):
            img = cv2.imread(str(self.dosyalar[self.sira]), cv2.IMREAD_COLOR)
            self.sira += 1
            if img is not None:
                return True, img
        return False, None

    def get(self, ozellik: int) -> float:
        return self.kare_hizi if ozellik == cv2.CAP_PROP_FPS else 0.0

    def release(self) -> None:
        pass


class MjpegAkisi:
    """HTTP üzerinden MJPEG (multipart/x-mixed-replace) akışı okur; OpenCV'nin FFmpeg/GStreamer desteği gerekmez.

    Telefon kamerası uygulamalarının çoğu görüntüyü bu biçimde yayınlar. Kareler JPEG başlangıç (FFD8) ve
    bitiş (FFD9) işaretlerinden ayrılır.
    """

    EN_BUYUK_TAMPON = 8 * 1024 * 1024

    def __init__(self, yanit):
        self.yanit = yanit
        self.tampon = b""
        self._oku = getattr(yanit, "read1", yanit.read)

    def isOpened(self) -> bool:  # noqa: N802
        return True

    def read(self):
        while True:
            bas = self.tampon.find(b"\xff\xd8")
            if bas >= 0:
                son = self.tampon.find(b"\xff\xd9", bas + 2)
                if son >= 0:
                    jpg, self.tampon = self.tampon[bas:son + 2], self.tampon[son + 2:]
                    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                    if img is not None:
                        return True, img
                    continue
                self.tampon = self.tampon[bas:]
            else:
                self.tampon = self.tampon[-1:]
            if len(self.tampon) > self.EN_BUYUK_TAMPON:
                self.tampon = b""
            try:
                parca = self._oku(1 << 16)
            except OSError:
                return False, None
            if not parca:
                return False, None
            self.tampon += parca

    def get(self, ozellik: int) -> float:
        return 0.0

    def release(self) -> None:
        try:
            self.yanit.close()
        except OSError:
            pass


class SonKareOkuyucu:
    """Canlı kaynağı arka planda okur ve yalnızca en son kareyi tutar.

    Çıkarım (TIDL ile ~6 FPS) kameradan (15-30 FPS) yavaş olduğu için kareler tamponda birikir ve görüntü
    giderek gecikir; bu sınıf her çıkarımda en güncel kareyi verir.
    """

    def __init__(self, kaynak, zaman_asimi: float = 10.0):
        self.kaynak, self.zaman_asimi = kaynak, zaman_asimi
        self._kare, self._sayac, self._verilen = None, 0, 0
        self._bitti = self._dur = False
        self._kosul = threading.Condition()
        self._is = threading.Thread(target=self._oku, daemon=True)
        self._is.start()

    def _oku(self) -> None:
        while not self._dur:
            ok, img = self.kaynak.read()
            with self._kosul:
                if not ok:
                    self._bitti = True
                    self._kosul.notify_all()
                    return
                self._kare, self._sayac = img, self._sayac + 1
                self._kosul.notify_all()

    def isOpened(self) -> bool:  # noqa: N802
        return True

    def read(self):
        with self._kosul:
            self._kosul.wait_for(lambda: self._sayac > self._verilen or self._bitti, self.zaman_asimi)
            if self._sayac == self._verilen:  # akış bitti ya da zaman aşımı
                return False, None
            self._verilen = self._sayac
            return True, self._kare

    def get(self, ozellik: int) -> float:
        return 0.0

    def release(self) -> None:
        self._dur = True
        self._is.join(timeout=2.0)
        self.kaynak.release()


def ag_akisi_ac(adres: str):
    """http(s) MJPEG akışını kendi okuyucumuzla, diğerlerini (RTSP, HLS...) OpenCV ile açar."""
    if adres.startswith(("http://", "https://")):
        try:
            yanit = urllib.request.urlopen(adres, timeout=10)
        except OSError as hata:
            raise SystemExit(f"akış açılamadı: {adres} ({hata})")
        if "multipart" in yanit.headers.get("Content-Type", "").lower():
            return MjpegAkisi(yanit)
        yanit.close()
    return cv2.VideoCapture(adres, cv2.CAP_FFMPEG)


def kaynak_ac(a: argparse.Namespace):
    """Dönüş: (kaynak, canlı mı, açıklama). Kaynak cv2.VideoCapture arayüzündedir."""
    if a.video:
        yol = Path(a.video)
        if yol.is_dir():
            return KlasorKaynagi(yol, a.kare_hizi or KLASOR_KARE_HIZI), False, f"görüntü klasörü {yol}"
        return cv2.VideoCapture(str(yol)), False, f"video {yol}"
    kamera = a.kamera
    if kamera.isdigit():
        cap = cv2.VideoCapture(int(kamera), cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.genislik)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.yukseklik)
        return cap, True, f"kamera /dev/video{kamera}"
    if "://" in kamera:
        return ag_akisi_ac(kamera), True, f"ağ akışı {kamera}"
    return cv2.VideoCapture(kamera, cv2.CAP_GSTREAMER), True, "GStreamer hattı"


# --------------------------------------------------------------------------- yayın (MJPEG + sayfa)

SAYFA = """<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><title>AutoTrace Edge</title>
<style>
body{margin:0;background:#111;color:#eee;font:16px system-ui,sans-serif;text-align:center}
header{padding:8px;font-size:20px}
img{max-width:100vw;max-height:calc(100vh - 84px)}
#durum{padding:6px;font-family:monospace;font-size:15px}
</style></head><body>
<header>AutoTrace Edge &middot; T3-GEM-O1 kartında dron görüntüsünden insan tespiti</header>
<img src="/akis" alt="tespit akışı">
<div id="durum">bağlanıyor...</div>
<script>
async function guncelle() {
  try {
    const d = await (await fetch('/durum')).json();
    document.getElementById('durum').textContent =
      `sağlayıcı: ${d.saglayici} | FPS: ${d.fps.toFixed(1)} | çıkarım: ${d.gecikme_ms.toFixed(0)} ms` +
      ` | insan: ${d.insan} | kaynak: ${d.kaynak}`;
  } catch (e) {}
}
setInterval(guncelle, 1000); guncelle();
</script></body></html>
""".encode("utf-8")


class Yayin:
    """Son işlenmiş kareyi (JPEG) ve ölçümleri iş parçacıkları arasında paylaşır."""

    def __init__(self):
        self.kosul = threading.Condition()
        self.kare: bytes | None = None
        self.no = 0
        self.durum: dict = {}

    def koy(self, jpg: bytes, durum: dict) -> None:
        with self.kosul:
            self.kare, self.no, self.durum = jpg, self.no + 1, durum
            self.kosul.notify_all()


class _Isleyici(BaseHTTPRequestHandler):
    yayin: Yayin  # sunucu başlatılırken atanır

    def _gonder(self, tur: str, govde: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", tur)
        self.send_header("Content-Length", str(len(govde)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(govde)

    def do_GET(self):  # noqa: N802
        yol = self.path.split("?", 1)[0]
        if yol in ("/", "/index.html"):
            self._gonder("text/html; charset=utf-8", SAYFA)
        elif yol == "/durum":
            with self.yayin.kosul:
                durum = dict(self.yayin.durum)
            self._gonder("application/json; charset=utf-8", json.dumps(durum, ensure_ascii=False).encode("utf-8"))
        elif yol == "/akis":
            self._akis()
        else:
            self.send_error(404)

    def _akis(self) -> None:
        """Yalnızca yeni kare geldiğinde gönderir (SSH tünelinde bant genişliğini boşa harcamaz)."""
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        son = 0
        try:
            while True:
                with self.yayin.kosul:
                    self.yayin.kosul.wait_for(lambda: self.yayin.no > son, timeout=1.0)
                    kare, no = self.yayin.kare, self.yayin.no
                if kare is None or no == son:
                    continue
                son = no
                self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(kare)).encode() + b"\r\n\r\n" + kare + b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def log_message(self, *a):
        pass


def ciz(img, kutular, fps: float, saglayici: str):
    for x1, y1, x2, y2, s in kutular:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        cv2.putText(img, f"{s:.2f}", (int(x1), max(12, int(y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    yazi = f"insan: {len(kutular)}  FPS: {fps:.1f}  {saglayici}"
    cv2.rectangle(img, (0, 0), (10 + 11 * len(yazi), 30), (0, 0, 0), -1)
    cv2.putText(img, yazi, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


# --------------------------------------------------------------------------- ana akış


def main() -> int:
    ap = argparse.ArgumentParser(description="Kartta canlı insan tespiti (AutoTrace Edge).")
    kaynak_grubu = ap.add_mutually_exclusive_group()
    kaynak_grubu.add_argument("--kamera", default="0",
                              help="kamera numarası, GStreamer hattı ya da akış adresi (http://, rtsp://)")
    kaynak_grubu.add_argument("--video", help="kamera yerine video dosyası ya da sıralı görüntü klasörü")
    ap.add_argument("--gercek-zaman", action="store_true",
                    help="videoyu kendi hızında akıt: çıkarım sürerken geçen kareleri atla (kamera gibi)")
    ap.add_argument("--dongu", action="store_true", help="video bitince baştan başla")
    ap.add_argument("--kare-hizi", type=float, help="video/klasör kare hızı (varsayılan: dosyadan; klasörde 6)")
    ap.add_argument("--model-dizini", type=Path, default=Path(__file__).resolve().parent.parent / "model")
    ap.add_argument("--esik", type=float, default=0.3)
    ap.add_argument("--parca", default=os.environ.get("AUTOTRACE_PARCA", "3x2"), help="ör. 3x2; 1x1 = parçalama yok")
    ap.add_argument("--genislik", type=int, default=1280)
    ap.add_argument("--yukseklik", type=int, default=720)
    ap.add_argument("--yayin", type=int, help="yayın portu (tarayıcı sayfası + MJPEG)")
    ap.add_argument("--kaydet", type=Path)
    ap.add_argument("--goster", action="store_true")
    ap.add_argument("--sure", type=float, default=0, help="saniye; 0 = sınırsız")
    a = ap.parse_args()

    kaynak, canli, aciklama = kaynak_ac(a)
    if not kaynak.isOpened():
        raise SystemExit(f"görüntü kaynağı açılamadı: {aciklama}")
    if canli:
        kaynak = SonKareOkuyucu(kaynak)
    kare_hizi = a.kare_hizi or kaynak.get(cv2.CAP_PROP_FPS) or KLASOR_KARE_HIZI

    model = InsanDedektoru(a.model_dizini, esik=a.esik, parca=a.parca)
    print(f"model: {model.model_yolu.name} | sağlayıcı: {model.saglayici} | parça: {a.parca} | kaynak: {aciklama}",
          flush=True)

    yayin = Yayin()
    if a.yayin:
        _Isleyici.yayin = yayin
        sunucu = ThreadingHTTPServer(("0.0.0.0", a.yayin), _Isleyici)
        threading.Thread(target=sunucu.serve_forever, daemon=True).start()
        print(f"yayın: http://<kart-ip>:{a.yayin}", flush=True)

    yazici = None
    fps, sayac, t_rapor, t_bas = 0.0, 0, time.perf_counter(), time.perf_counter()
    gecikmeler: list[float] = []
    t_video, kare_no, bos_tur = time.perf_counter(), 0, False
    try:
        while True:
            if a.gercek_zaman and not canli:
                # Geride kalındıysa geçen kareleri atla, öndeyse sıradaki karenin zamanını bekle.
                gecen = time.perf_counter() - t_video
                hedef = int(gecen * kare_hizi)
                while kare_no < hedef and kaynak.grab():
                    kare_no += 1
                bekleme = kare_no / kare_hizi - gecen
                if bekleme > 0:
                    time.sleep(bekleme)
            ok, img = kaynak.read()
            if not ok:
                if a.dongu and not canli and not bos_tur:
                    kaynak.release()
                    kaynak, _, _ = kaynak_ac(a)
                    t_video, kare_no, bos_tur = time.perf_counter(), 0, True
                    print("video baştan başlıyor", flush=True)
                    continue
                break
            kare_no, bos_tur = kare_no + 1, False

            t0 = time.perf_counter()
            kutular = model.tespit_et(img)
            gecikme = (time.perf_counter() - t0) * 1000
            gecikmeler.append(gecikme)
            sayac += 1
            simdi = time.perf_counter()
            if simdi - t_rapor >= 1.0:
                fps = sayac / (simdi - t_rapor)
                print(f"FPS {fps:5.1f} | çıkarım {sum(gecikmeler)/len(gecikmeler):6.1f} ms | insan {len(kutular)}",
                      flush=True)
                sayac, t_rapor, gecikmeler = 0, simdi, []
            cikti = ciz(img, kutular, fps, model.saglayici)
            if a.yayin:
                ok_j, jpg = cv2.imencode(".jpg", cikti, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok_j:
                    yayin.koy(jpg.tobytes(), {"saglayici": model.saglayici, "fps": round(fps, 2),
                                              "gecikme_ms": round(gecikme, 1), "insan": len(kutular),
                                              "kaynak": aciklama})
            if a.kaydet:
                if yazici is None:
                    h, w = cikti.shape[:2]
                    kayit_hizi = kare_hizi if (a.video and not a.gercek_zaman) else 6.0
                    yazici = cv2.VideoWriter(str(a.kaydet), cv2.VideoWriter_fourcc(*"mp4v"), kayit_hizi, (w, h))
                    kayit_boyutu = (w, h)
                if (cikti.shape[1], cikti.shape[0]) != kayit_boyutu:  # klasörde farklı boyutlu görüntüler
                    cikti = cv2.resize(cikti, kayit_boyutu)
                yazici.write(cikti)
            if a.goster:
                cv2.imshow("AutoTrace Edge", cikti)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if a.sure and simdi - t_bas >= a.sure:
                break
    except KeyboardInterrupt:
        pass
    finally:
        kaynak.release()
        if yazici is not None:
            yazici.release()
        if a.goster:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
