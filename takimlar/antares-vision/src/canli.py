"""Kartta canlı insan tespiti (kamera ya da ağ akışı); sonucu tarayıcıdan izlenir.

Kaynaktan hep en güncel kare alınır (işlenemeyen kareler atlanır), ham görüntüde tespit yapılır.
İşaretli son kare http://<adres>:<port>/ adresinde yayımlanır; işlenen her kare --kayit altında,
her çalıştırma için ayrı bir klasöre yazılır.

Kartta (root ve Edge AI ortamı gerekir):
    sudo bash -c 'source /opt/t3-edgeai-env; python3 src/canli.py'
    (ağ akışı için: --kaynak rtsp://127.0.0.1:8554/drone)
"""
import argparse
import os
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from pipeline import EN_BUYUK_KUTU, KESIN_ESIGI, OLCEKLER, TESPIT_ESIGI, Hat, ciz, gosterim_hazirla

AYGIT = "/dev/video-imx708-cam0"
# IMX708 -> donanım ISP'si -> BGR. Renk dönüşümü CPU'da olduğu için önce kare hızı düşürülür.
KAMERA = (
    "v4l2src device=" + AYGIT + " io-mode=dmabuf-import ! queue leaky=2 ! "
    "video/x-bayer,width=1536,height=864,format=rggb10,framerate=60/1 ! "
    "tiovxisp sensor-name=imx708 dcc-isp-file=/opt/imaging/imx708/linear/dcc_viss.bin format-msb=9 "
    "sink_0::dcc-2a-file=/opt/imaging/imx708/linear/dcc_2a.bin sink_0::device=/dev/v4l-imx708-subdev0 ! "
    "video/x-raw,format=NV12 ! videorate drop-only=true ! video/x-raw,framerate=10/1 ! "
    "videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false"
)

SAYFA = (b"<!doctype html><meta charset=utf-8><title>ANTARES Vision</title>"
         b"<body style='margin:0;background:#000'><img src=/akis style='width:100%'>")


class Mjpeg:
    """HTTP MJPEG akışı (telefon kamerası uygulamaları). OpenCV bu akışlarda açılışta takılabildiği
    için JPEG kareleri bayt akışından doğrudan ayıklanır. cv2.VideoCapture gibi kullanılır."""

    def __init__(self, adres):
        try:
            self.yanit = urllib.request.urlopen(adres, timeout=10)
        except OSError:
            self.yanit = None
        self.tampon = b""

    def isOpened(self):
        # Uygulama meşgulken akış yerine HTML sayfası döner.
        return self.yanit is not None and "multipart" in self.yanit.headers.get("Content-Type", "")

    def read(self):
        while True:
            bas = self.tampon.find(b"\xff\xd8")
            son = self.tampon.find(b"\xff\xd9", bas + 2) if bas >= 0 else -1
            if son >= 0:
                veri, self.tampon = self.tampon[bas:son + 2], self.tampon[son + 2:]
                kare = cv2.imdecode(np.frombuffer(veri, np.uint8), cv2.IMREAD_COLOR)
                if kare is not None:
                    return True, kare
                continue
            try:
                parca = self.yanit.read1(65536)
            except OSError:
                parca = b""
            if not parca or len(self.tampon) > 20_000_000:
                return False, None
            self.tampon += parca


class SonKare:
    """Bir iş parçacığı kaynağı sürekli okur; işleyen taraf yalnızca en yeni kareyi alır."""

    def __init__(self, kaynak):
        if kaynak.startswith("http"):
            self.akis = Mjpeg(kaynak)
        elif kaynak.startswith("rtsp"):     # FFmpeg ve TCP: kayıp paketten bozulan kare olmaz
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay")
            self.akis = cv2.VideoCapture(kaynak, cv2.CAP_FFMPEG)
        else:
            self.akis = cv2.VideoCapture(kaynak)
        if not self.akis.isOpened():
            raise SystemExit("Kaynak açılamadı: " + kaynak)
        self.kare, self.bitti, self.yeni = None, False, threading.Event()
        threading.Thread(target=self._oku, daemon=True).start()

    def _oku(self):
        while True:
            tamam, kare = self.akis.read()
            if not tamam:
                break
            self.kare = kare
            self.yeni.set()
        self.bitti = True
        self.yeni.set()

    def al(self):
        """Yeni kare gelene kadar bekler; kaynak bittiyse ya da 10 sn kare gelmezse None."""
        if not self.yeni.wait(10) or self.bitti:
            return None
        self.yeni.clear()
        return self.kare


class Yayin:
    def __init__(self, adres, port):
        self.jpg, self.sira = None, 0
        self.kosul = threading.Condition()
        yayin = self

        class Istek(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(200)
                if self.path != "/akis":
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(SAYFA)
                    return
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
                self.end_headers()
                gorulen = 0
                try:
                    while True:
                        with yayin.kosul:
                            yayin.kosul.wait_for(lambda: yayin.sira != gorulen)
                            jpg, gorulen = yayin.jpg, yayin.sira
                        self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                                         % len(jpg) + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionError):
                    pass

        sunucu = ThreadingHTTPServer((adres, port), Istek)
        sunucu.daemon_threads = True
        threading.Thread(target=sunucu.serve_forever, daemon=True).start()

    def gonder(self, jpg):
        with self.kosul:
            self.jpg, self.sira = jpg, self.sira + 1
            self.kosul.notify_all()


def main():
    kok = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kaynak", help="kamera yerine video dosyası ya da akış adresi (deneme için)")
    ap.add_argument("--model", default=os.path.join(kok, "model", "model.onnx"))
    ap.add_argument("--tidl", default=os.path.join(kok, "model", "tidl"))
    ap.add_argument("--esik", type=float, default=TESPIT_ESIGI)
    ap.add_argument("--olcek", type=float, nargs="+", default=list(OLCEKLER),
                    help="tespit ölçekleri (insanlar küçük görünüyorsa 1.0)")
    ap.add_argument("--en-buyuk", type=float, default=EN_BUYUK_KUTU,
                    help="en büyük kutu boyu / görüntü genişliği (yakın çekimde 0: kapalı)")
    ap.add_argument("--adres", default="192.168.7.2", help="yayın adresi (varsayılan: yalnızca USB ağı)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--kayit", default=os.path.join(kok, "cikti", "kayit"), help="işlenen karelerin klasörü")
    a = ap.parse_args()

    if not a.kaynak and not os.path.exists(AYGIT):
        raise SystemExit("Kamera bulunamadı (%s). Kart kapalıyken CSI0'a takıp yeniden açın." % AYGIT)

    hat = Hat(a.model, a.tidl, "yok", a.esik, a.olcek, en_buyuk=a.en_buyuk)
    print("sağlayıcı:", hat.tespitci.saglayici)
    kaynak = SonKare(a.kaynak or KAMERA)
    yayin = Yayin(a.adres, a.port)
    klasor = os.path.join(a.kayit, time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(klasor, exist_ok=True)
    print("kareler:", klasor)
    print("izlemek için: http://%s:%d/   (durdurmak için Ctrl+C)" % (a.adres, a.port))

    sira = 0
    while True:
        kare = kaynak.al()
        if kare is None:
            break
        kutular, skorlar, bilgi = hat.isle(kare)
        ekran = gosterim_hazirla(kare, bilgi, "ham", 1280)
        cikti = ciz(ekran, kutular * (ekran.shape[1] / kare.shape[1]), skorlar, bilgi)
        jpg = cv2.imencode(".jpg", cikti)[1]
        yayin.gonder(jpg.tobytes())
        insan = int((skorlar >= KESIN_ESIGI).sum())
        jpg.tofile(os.path.join(klasor, "%06d_%dinsan.jpg" % (sira, insan)))
        sira += 1
        print("insan=%2d supheli=%2d %6.0f ms" % (insan, len(skorlar) - insan, bilgi["sure_ms"]), flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
