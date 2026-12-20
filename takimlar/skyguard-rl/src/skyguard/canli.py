"""SkyGuard-RL canlı İHA/kuş tespiti.

Kaynak olarak USB kamera, IMX219 MIPI CSI kamera ya da video dosyası kullanılabilir.
Sonuç görüntüsü tarayıcıdan izlenir: http://<kart-ip>:8080/  (USB bağlantısında 192.168.7.2)

Örnekler (root olarak, `source /opt/t3-edgeai-env` sonrası):
  python3 src/skyguard/canli.py --kaynak usb                 # /dev/video-usb-cam0
  python3 src/skyguard/canli.py --kaynak /dev/video2         # başka bir V4L2 aygıtı
  python3 src/skyguard/canli.py --kaynak imx219              # Raspberry Pi kamera v2
  python3 src/skyguard/canli.py --kaynak videolar/ucus.mp4 --kaydet cikti.mp4
  python3 src/skyguard/canli.py --kaynak kus.mp4 --hizli --ozellik-csv kus.csv   # eşik ayarı için

Varsayılan olarak her nesne takip edilir (kimlik + iz) ve son karar, dedektörün iz boyunca
ortalanmış olasılığı ile hareket kanıtının (kanat çırpma, havada asılı kalma, ani dönüş,
dikey iniş-çıkış) birleşimidir. Bkz. takip.py.
"""

from __future__ import annotations

import argparse
from collections import deque
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from takip import Takipci, ayar_yukle, csv_yaz  # noqa: E402
from tespit import Dedektor  # noqa: E402

KOK = Path(__file__).resolve().parents[2]
RENKLER = {0: (0, 0, 255), 1: (0, 200, 0)}  # drone: kırmızı, bird: yeşil (BGR)
GORUNEN_AD = {"drone": "IHA", "bird": "KUS"}


def gst_usb(aygit: str, w: int, h: int) -> str:
    return (f"v4l2src device={aygit} ! image/jpeg,width={w},height={h} ! jpegdec ! "
            "videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false")


def gst_usb_yuyv(aygit: str, w: int, h: int) -> str:
    return (f"v4l2src device={aygit} ! video/x-raw,format=YUY2,width={w},height={h} ! "
            "videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false")


def gst_imx219(w: int, h: int) -> str:
    return (
        "v4l2src device=/dev/video-imx219-cam0 io-mode=dmabuf-import ! "
        "video/x-bayer,width=1920,height=1080,format=rggb ! "
        "tiovxisp sink_0::device=/dev/v4l-subdev2 sensor-name=SENSOR_SONY_IMX219_RPI "
        "dcc-isp-file=/opt/imaging/imx219/linear/dcc_viss_1920x1080.bin "
        "sink_0::dcc-2a-file=/opt/imaging/imx219/linear/dcc_2a_1920x1080.bin format-msb=7 ! "
        f"tiovxmultiscaler ! video/x-raw,format=NV12,width={w},height={h} ! "
        "videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false")


def gst_dosya_h265(yol: str) -> str:
    """H.265 dosyası için çok iş parçacıklı yazılım çözücü (Wave5 10 bit H.265'i açamıyor;
    OpenCV'nin FFmpeg çözücüsü kartta ~5 kare/sn, bu boru ~15 kare/sn). videoflip telefon
    videolarındaki dönüş bilgisini uygular."""
    return (f"filesrc location={yol} ! qtdemux ! h265parse ! avdec_h265 max-threads=4 ! "
            "videoflip method=automatic ! videoconvert n-threads=2 ! video/x-raw,format=BGR ! "
            "appsink sync=false")


def _dortlu_kod(cap) -> str:
    v = int(cap.get(cv2.CAP_PROP_FOURCC))
    return "".join(chr((v >> 8 * i) & 0xFF) for i in range(4)).strip("\x00 ").lower()


class Kaynak:
    """Kamera için son kareyi tutan iş parçacığı. Video dosyası için kareleri önden çözen
    iş parçacığı: çözme ile çıkarım aynı anda yürür, sıra korunur."""

    ON_TAMPON = 8

    def __init__(self, tanim: str, w: int, h: int, dongu: bool):
        self.dosya = os.path.isfile(tanim)
        self.dongu = dongu
        self.tanim = tanim
        self.cozucu = "kamera"
        if self.dosya:
            self.cap = self._dosya_ac(tanim)
        else:
            self.cap = self._kamera_ac(tanim, w, h)
            self.fps = 30.0
        if not self.cap.isOpened():
            raise RuntimeError(f"Kaynak açılamadı: {tanim}")
        self.kare = None
        self.kilit = threading.Lock()
        self.calisiyor = True
        if self.dosya:
            self._kuyruk: deque = deque()
            self._kosul = threading.Condition()
            self._bitti = False
            self._is = threading.Thread(target=self._dosya_dongu, daemon=True)
        else:
            self._is = threading.Thread(target=self._dongu, daemon=True)
        self._is.start()

    def _dosya_ac(self, yol: str):
        cap = cv2.VideoCapture(yol, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap = cv2.VideoCapture(yol)
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.cozucu = "ffmpeg"
        if cap.isOpened() and _dortlu_kod(cap) in ("hev1", "hvc1", "hevc", "h265"):
            g = cv2.VideoCapture(gst_dosya_h265(yol), cv2.CAP_GSTREAMER)
            if g.isOpened():
                cap.release()
                self.cozucu = "gstreamer-h265"
                return g
            g.release()
        return cap

    @staticmethod
    def _kamera_ac(tanim: str, w: int, h: int):
        if tanim == "imx219":
            return cv2.VideoCapture(gst_imx219(w, h), cv2.CAP_GSTREAMER)
        aygit = "/dev/video-usb-cam0" if tanim == "usb" else tanim
        for boru in (gst_usb(aygit, w, h), gst_usb_yuyv(aygit, w, h)):
            cap = cv2.VideoCapture(boru, cv2.CAP_GSTREAMER)
            if cap.isOpened():
                return cap
        cap = cv2.VideoCapture(aygit, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        return cap

    # cap nesnesine yalnız okuma iş parçacığı dokunur: başka iş parçacığından release()
    # okuma sürerken çağrılırsa GStreamer çöküyor. kapat() iş parçacığının bitmesini bekler.
    def _dongu(self):
        try:
            while self.calisiyor:
                ok, kare = self.cap.read()
                if ok:
                    with self.kilit:
                        self.kare = kare
                else:
                    time.sleep(0.005)
        finally:
            self.cap.release()

    def _dosya_dongu(self):
        try:
            while self.calisiyor:
                ok, kare = self.cap.read()
                if not ok and self.dongu and self.calisiyor:
                    self.cap.release()
                    self.cap = self._dosya_ac(self.tanim)
                    ok, kare = self.cap.read()
                with self._kosul:
                    if not ok:
                        return
                    while len(self._kuyruk) >= self.ON_TAMPON and self.calisiyor:
                        self._kosul.wait(0.1)
                    self._kuyruk.append(kare)
                    self._kosul.notify_all()
        finally:
            with self._kosul:
                self._bitti = True
                self._kosul.notify_all()
            self.cap.release()

    def oku(self):
        """Dosya: sıradaki kare, bitince False. Kamera: son kare ya da None."""
        if self.dosya:
            with self._kosul:
                while not self._kuyruk and not self._bitti and self.calisiyor:
                    self._kosul.wait(0.1)
                if not self._kuyruk:
                    return False
                kare = self._kuyruk.popleft()
                self._kosul.notify_all()
                return kare
        with self.kilit:
            k, self.kare = self.kare, None
        return k

    def son_hazir(self):
        """Dosyada önden çözülmüş kareleri, sonuncusu hariç atar; yeni kare çözülmesini
        beklemez. (son kare ya da None, atılan sayısı) döndürür."""
        with self._kosul:
            if not self._kuyruk:
                return None, 0
            atilan = len(self._kuyruk) - 1
            kare = self._kuyruk[-1]
            self._kuyruk.clear()
            self._kosul.notify_all()
            return kare, atilan

    def atla(self, adet: int) -> int:
        """Dosyada sıradaki en çok `adet` kareyi işlemeden atar (gerçek zamanı korumak için).
        Atılan kare sayısını döndürür; video biterse daha az olabilir."""
        atilan = 0
        while atilan < adet:
            if self.oku() is False:
                break
            atilan += 1
        return atilan

    def kapat(self):
        self.calisiyor = False
        if self.dosya:
            with self._kosul:
                self._kuyruk.clear()
                self._kosul.notify_all()
        if self._is is not threading.current_thread():
            self._is.join(timeout=5)


class Yayin:
    """Tarayıcı için MJPEG yayını."""

    def __init__(self, port: int):
        self.jpeg = None
        self.kosul = threading.Condition()
        yayin = self

        class Isleyici(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    govde = (b"<html><head><title>SkyGuard-RL</title></head>"
                             b"<body style='margin:0;background:#111'>"
                             b"<img src='/video' style='width:100%;height:auto'></body></html>")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(govde)))
                    self.end_headers()
                    self.wfile.write(govde)
                    return
                if self.path != "/video":
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
                self.end_headers()
                try:
                    while True:
                        with yayin.kosul:
                            yayin.kosul.wait(timeout=2.0)
                            j = yayin.jpeg
                        if j is None:
                            continue
                        self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(j)).encode() + b"\r\n\r\n" + j + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.sunucu = ThreadingHTTPServer(("0.0.0.0", port), Isleyici)
        self.sunucu.daemon_threads = True
        threading.Thread(target=self.sunucu.serve_forever, daemon=True).start()

    def gonder(self, kare: np.ndarray):
        ok, buf = cv2.imencode(".jpg", kare, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self.kosul:
                self.jpeg = buf.tobytes()
                self.kosul.notify_all()


def ciz(kare, tespitler, siniflar, fps, model_ms, saglayici, renkler=None, kalinlik=2,
        ust_bilgi=True, uyari=True, yazi_rengi=(255, 255, 255)):
    renkler = renkler or RENKLER
    ince = kalinlik < 2
    iha_var = False
    for t in tespitler:
        ad = siniflar[t.sinif] if t.sinif < len(siniflar) else str(t.sinif)
        renk = renkler.get(t.sinif, (255, 200, 0))
        iha_var |= ad == "drone"
        p1, p2 = (int(t.x1), int(t.y1)), (int(t.x2), int(t.y2))
        cv2.rectangle(kare, p1, p2, renk, kalinlik)
        etiket = f"{GORUNEN_AD.get(ad, ad)} {t.skor:.2f}"
        olcek, kal = (0.5, 1) if ince else (0.6, 2)
        (tw, th), _ = cv2.getTextSize(etiket, cv2.FONT_HERSHEY_SIMPLEX, olcek, kal)
        y = max(p1[1], th + 6)
        cv2.rectangle(kare, (p1[0], y - th - 6), (p1[0] + tw + 4, y), renk, -1)
        cv2.putText(kare, etiket, (p1[0] + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, olcek, yazi_rengi, kal,
                    cv2.LINE_AA if ince else cv2.LINE_8)
    if not ust_bilgi:
        return iha_var
    bilgi = f"FPS {fps:5.1f} | model {model_ms:5.1f} ms | {'TIDL' if 'TIDL' in saglayici else 'CPU'}"
    cv2.rectangle(kare, (0, 0), (kare.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(kare, "SkyGuard-RL  " + bilgi, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if iha_var and uyari:
        cv2.rectangle(kare, (0, kare.shape[0] - 36), (kare.shape[1], kare.shape[0]), (0, 0, 200), -1)
        cv2.putText(kare, "UYARI: IHA TESPIT EDILDI", (10, kare.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return iha_var


def ciz_izler(kare, izler, siniflar, fps, model_ms, saglayici, renkler=None, kalinlik=2,
              ust_bilgi=True, uyari=True, yazi_rengi=(255, 255, 255)):
    """İzleri çizer. Varsayılanlar komut satırı görünümüdür; web arayüzü (arayuz/) aynı
    çizimi kendi paleti, ince çizgi ve üst bilgi/uyarı şeritleri kapalı olarak kullanır."""
    renkler = renkler or RENKLER
    iha_var = False
    for iz in izler:
        ad = siniflar[iz.sinif]
        renk = renkler.get(iz.sinif, (255, 200, 0))
        iha_var |= ad == "drone"
        noktalar = np.array([(p[1], p[2]) for p in iz.gecmis], dtype=np.int32)
        if len(noktalar) > 1:
            cv2.polylines(kare, [noktalar.reshape(-1, 1, 2)], False, renk, 1, cv2.LINE_AA)
        x1, y1, x2, y2 = (int(v) for v in iz.kutu)
        cv2.rectangle(kare, (x1, y1), (x2, y2), renk, kalinlik)
        olasilik = iz.p_son if iz.sinif == 0 else 1 - iz.p_son
        satirlar = [f"{GORUNEN_AD.get(ad, ad)} #{iz.kimlik} {olasilik:.2f}"]
        if iz.nedenler:
            satirlar.append(", ".join(iz.nedenler))
        y = max(y1, 8 + 20 * len(satirlar))
        for k, metin in enumerate(reversed(satirlar)):
            (tw, th), _ = cv2.getTextSize(metin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            yy = y - 4 - k * 20
            cv2.rectangle(kare, (x1, yy - th - 5), (x1 + tw + 4, yy + 3), renk, -1)
            cv2.putText(kare, metin, (x1 + 2, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, yazi_rengi, 1, cv2.LINE_AA)
    if not ust_bilgi:
        return iha_var
    bilgi = f"FPS {fps:5.1f} | model {model_ms:5.1f} ms | {'TIDL' if 'TIDL' in saglayici else 'CPU'} | takip"
    cv2.rectangle(kare, (0, 0), (kare.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(kare, "SkyGuard-RL  " + bilgi, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if iha_var and uyari:
        cv2.rectangle(kare, (0, kare.shape[0] - 36), (kare.shape[1], kare.shape[0]), (0, 0, 200), -1)
        cv2.putText(kare, "UYARI: IHA TESPIT EDILDI", (10, kare.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return iha_var


def main() -> int:
    ap = argparse.ArgumentParser(description="SkyGuard-RL canlı İHA/kuş tespiti")
    ap.add_argument("--kaynak", default="usb", help="usb | imx219 | /dev/videoN | video dosyası")
    ap.add_argument("--model", default=str(KOK / "model"))
    ap.add_argument("--genislik", type=int, default=1280)
    ap.add_argument("--yukseklik", type=int, default=720)
    ap.add_argument("--esik", type=float, default=0.35)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--kaydet", default=None, help="çıktı videosu (.mp4/.avi)")
    ap.add_argument("--dongu", action="store_true", help="video dosyasını başa sararak tekrarla")
    ap.add_argument("--cpu", action="store_true", help="TIDL yerine yalnız CPU")
    ap.add_argument("--hizli", action="store_true",
                    help="video dosyasını kendi FPS'ine sabitlemeden olabildiğince hızlı işle")
    ap.add_argument("--takipsiz", action="store_true",
                    help="takip ve hareket analizini kapat, yalnız tek kare tespiti göster")
    ap.add_argument("--hareket-ayar", default=None,
                    help="hareket eşikleri (JSON); varsayılan model/hareket_ayar.json varsa o")
    ap.add_argument("--ozellik-csv", default=None,
                    help="çıkışta her izin hareket özelliklerini bu CSV'ye yaz (eşik ayarı için)")
    ap.add_argument("--sessiz", action="store_true", help="kare başına konsol çıktısı verme")
    a = ap.parse_args()

    det = Dedektor(a.model, tidl=not a.cpu)
    print(f"Model: {det.onnx_yolu.name} | sağlayıcı: {det.saglayici} | sınıflar: {det.siniflar}")
    takipci = None
    if not a.takipsiz:
        ayar_yolu = a.hareket_ayar or str(Path(a.model) / "hareket_ayar.json")
        takipci = Takipci(ayar_yukle(ayar_yolu), drone_sinif=det.siniflar.index("drone"))
        print("Takip ve hareket analizi açık" + (f" (ayar: {ayar_yolu})" if Path(ayar_yolu).exists() else ""))
    kaynak = Kaynak(a.kaynak, a.genislik, a.yukseklik, a.dongu)
    yayin = Yayin(a.port)
    print(f"Yayın: http://<kart-ip>:{a.port}/   (USB ile bağlıysanız http://192.168.7.2:{a.port}/)")

    yazici = None
    fps, son = 0.0, time.perf_counter()
    n = 0
    baslangic = time.perf_counter()
    try:
        while True:
            kare = kaynak.oku()
            if kare is False:
                print("Video bitti.")
                break
            if kare is None:
                time.sleep(0.002)
                continue
            if kaynak.dosya and not a.hizli:  # videoyu gerçek hızında oynat
                bekle = n / kaynak.fps - (time.perf_counter() - baslangic)
                if bekle > 0:
                    time.sleep(bekle)
            z: dict = {}
            tes = det.tespit_et(kare, esik=a.esik, iou=a.iou, zamanlar=z, sinif_bagimsiz=takipci is not None)
            simdi = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(simdi - son, 1e-6)) if n else 1.0 / max(simdi - son, 1e-6)
            son = simdi
            if takipci is not None:
                # video dosyasında zamanı kare numarasından al: işleme hızından bağımsız analiz
                t = n / kaynak.fps if kaynak.dosya else simdi
                izler = takipci.guncelle(tes, t)
                iha = ciz_izler(kare, izler, det.siniflar, fps, z["model_ms"], det.saglayici)
            else:
                izler = tes
                iha = ciz(kare, tes, det.siniflar, fps, z["model_ms"], det.saglayici)
            yayin.gonder(kare)
            if a.kaydet:
                if yazici is None:
                    fourcc = cv2.VideoWriter_fourcc(*("mp4v" if a.kaydet.endswith(".mp4") else "MJPG"))
                    yazici = cv2.VideoWriter(a.kaydet, fourcc, kaynak.fps, (kare.shape[1], kare.shape[0]))
                yazici.write(kare)
            n += 1
            if not a.sessiz and n % 30 == 0:
                print(f"kare {n:6d} | FPS {fps:5.1f} | model {z['model_ms']:5.1f} ms | "
                      f"{'iz' if takipci else 'tespit'} {len(izler)}{' | IHA!' if iha else ''}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        kaynak.kapat()
        if takipci is not None and a.ozellik_csv:
            csv_yaz(a.ozellik_csv, takipci.tum_izler(), det.siniflar)
            print("Hareket özellikleri yazıldı:", a.ozellik_csv)
        if yazici is not None:
            yazici.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
