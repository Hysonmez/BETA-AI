"""GeceGor-SAR canlı gösterimi. Çıkmak için Esc, q veya Ctrl+C kullanın."""
import os
import signal
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from boru import akis
from kamera import Kontroller, kameradan
from ortak import SINIFLAR, Komut, Uygulama, baslat, goruntuler, oku


class SonKare:
    """Yavaş tüketiciler birikmiş kareleri beklemeden en yenisini alır."""
    def __init__(self):
        self.kosul = threading.Condition()
        self.no = 0
        self.veri = None

    def koy(self, veri):
        with self.kosul:
            self.no += 1
            self.veri = veri
            self.kosul.notify_all()

    def al(self, no):
        with self.kosul:
            self.kosul.wait_for(lambda: self.no != no, timeout=0.2)
            return self.no, self.veri


def sunucu(adres, yayin, dur):
    yer = threading.BoundedSemaphore(4)

    class Sunucu(ThreadingHTTPServer):
        izleyen = 0

        def get_request(self):
            soket, istemci = super().get_request()
            soket.settimeout(2)
            return soket, istemci

        def process_request(self, soket, istemci):
            if yer.acquire(False):
                super().process_request(soket, istemci)
            else:
                self.shutdown_request(soket)

        def process_request_thread(self, *args):
            try:
                super().process_request_thread(*args)
            finally:
                yer.release()

    class Istek(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path not in ("/", "/stream.mjpg"):
                self.send_response(404, "Yok")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with yayin.kosul:
                self.server.izleyen += 1
                no = yayin.no
            try:
                while not dur.is_set():
                    yeni, veri = yayin.al(no)
                    if yeni == no:
                        continue
                    no = yeni
                    self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(veri)).encode() + b"\r\n\r\n" + veri + b"\r\n")
            except OSError:
                pass
            finally:
                with yayin.kosul:
                    self.server.izleyen -= 1

    ana, _, port = adres.rpartition(":")
    if not ana or not port.isdecimal() or int(port) > 65535:
        raise ValueError("--web için SUNUCU:PORT verin.")
    http = Sunucu((ana, int(port)), Istek)
    if not http.server_address[0].startswith("127."):
        print("UYARI: Kamera yayını ağdan erişilebilir. Şifreleme ve kimlik doğrulama yok.",
              flush=True)
    threading.Thread(target=http.serve_forever, args=(0.1,), daemon=True).start()
    print(f"Yayın http://{ana}:{http.server_port}/", flush=True)
    return http


def sikistir(panolar, yayin, dur, hatalar):
    """JPEG sıkıştırma çıkarımı bekletmesin diye yalnız en son panoyu işler."""
    no = 0
    try:
        while not dur.is_set():
            yeni, pano = panolar.al(no)
            if yeni != no:
                no = yeni
                ok, veri = cv2.imencode(".jpg", pano, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if not ok:
                    raise RuntimeError("Yayın karesi JPEG'e çevrilemedi.")
                yayin.koy(veri.tobytes())
    except Exception as hata:
        hatalar.append(hata)
        dur.set()


def dosyadan(yol, dur, tekrarla):
    resimler = goruntuler(yol) if yol.is_dir() else None
    if not resimler and not yol.is_file():
        raise ValueError(f"Kaynak bulunamadı: {yol}")
    while not dur.is_set():
        if resimler:
            for p in resimler:
                yield oku(p)
                if dur.wait(0.25):
                    return
        else:
            video = cv2.VideoCapture(str(yol))
            try:
                hiz = video.get(cv2.CAP_PROP_FPS)
                aralik = 1 / hiz if 0 < hiz <= 240 else 1 / 25
                ilk = True
                while not dur.is_set():
                    ok, kare = video.read()
                    if not ok:
                        if ilk:
                            raise ValueError(f"Video okunamadı: {yol}")
                        break
                    ilk = False
                    yield kare
                    dur.wait(aralik)
            finally:
                video.release()
        if not tekrarla:
            return


def goster(bgr, kazanc, boyut, kutular, bilgi):
    w, h = boyut
    pano = np.zeros((h + 40, 2 * w, 3), np.uint8)
    pano[40:, :w] = bgr[:h, :w]
    sag = pano[40:, w:]
    # Dört kat ölçeği ve sınırdaki komşu örneği koru.
    kucuk = cv2.merge(list(kazanc[0, ::-1, :(h+5)//4, :(w+5)//4]))
    carpan = cv2.resize(kucuk, None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR)
    cv2.multiply(bgr[:h, :w], carpan[:h, :w], dst=sag, dtype=cv2.CV_8U)
    for x1, y1, x2, y2, puan, c in kutular:
        renk = [(68, 245, 155), (0, 191, 255)][int(c)]
        x, y = int(x1*w), int(y1*h)
        cv2.rectangle(sag, (x, y), (int(x2*w), int(y2*h)), renk, 2)
        cv2.putText(sag, f"{SINIFLAR[int(c)]} {puan:.2f}", (x, max(17, y-4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, renk, 1, cv2.LINE_AA)
    for x, yazi in [(0, "Ham"), (w, f"GeceGor | {bilgi}")]:
        genislik = cv2.getTextSize(yazi, cv2.FONT_HERSHEY_SIMPLEX, 1, 1)[0][0]
        olcek = min(0.55, (w - 12) / genislik)
        if olcek > 0:
            cv2.putText(pano, yazi, (x+5, 26), cv2.FONT_HERSHEY_SIMPLEX,
                        olcek, (255, 255, 255), 1, cv2.LINE_AA)
    return pano


def main():
    p = Komut(__doc__)
    p.add_argument("--source", type=Path, metavar="YOL", help="Görüntü dizini veya video. Varsayılan USB kamera")
    p.add_argument("--web", metavar="SUNUCU:PORT", help="MJPEG yayınla. Dosya kaynağı döngüde oynar")
    p.add_argument("--low-light-lock", action="store_true", help="Pozlamayı ve kazancı elle ayarla")
    p.add_argument("--poz", type=int, default=50, help="Pozlama (100 mikrosaniye biriminde)")
    p.add_argument("--kazanc", type=int, default=16, help="Kameranın kazanç değeri")
    p.add_argument("--kamera", type=Path, help="Sabit /dev/v4l/by-id/ aygıt yolu")
    p.add_argument("--genislik", type=int, default=640)
    p.add_argument("--yukseklik", type=int, default=480)
    p.add_argument("--fps", type=int, default=30, help="Kameradan istenen kare hızı")
    p.add_argument("--esik", type=float, default=.40, help="Canlı gösterim güven eşiği")
    p.add_argument("--ardisik", action="store_true", help="Çıkarım boru hattını kapat")
    a = p.parse_args()
    if a.kamera and (a.source or a.kamera.parent != Path("/dev/v4l/by-id")):
        raise ValueError("--kamera için tek başına /dev/v4l/by-id/ altında bir aygıt belirtin.")
    if min(a.genislik, a.yukseklik, a.fps) <= 0 or not 0 <= a.esik <= 1:
        raise ValueError("Boyut ve kare hızı pozitif, eşik 0 ile 1 arasında olmalı.")
    uygulama = Uygulama(a.model, a.cpu, is_parcacigi=4 if a.ardisik else 1,
                        cift=not (a.cpu or a.ardisik))
    dur, bitti = threading.Event(), threading.Event()
    ham, yayin = SonKare(), SonKare()
    hatalar = []
    kontroller = Kontroller()

    def yakala():
        try:
            kaynak = (dosyadan(a.source, dur, bool(a.web)) if a.source else kameradan(dur, a, kontroller))
            for kare in kaynak:
                ham.koy((kare, monotonic()))
        except Exception as hata:
            hatalar.append(hata)
        finally:
            bitti.set()

    def durdur(*_):
        if not signal.getitimer(signal.ITIMER_REAL)[0]:
            signal.alarm(3)  # Sürücü kapanışta da takılırsa son sınır.
        dur.set()

    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, durdur)
    pencere = not a.web and bool(os.getenv("DISPLAY"))
    http = sunucu(a.web, yayin, dur) if a.web else None
    panolar = SonKare()
    if http:
        jpeg = threading.Thread(target=sikistir, args=(panolar, yayin, dur, hatalar), daemon=True)
        jpeg.start()
    isci = threading.Thread(target=yakala, daemon=True)
    isci.start()
    zamanlar = deque()
    son_uyari = float("-inf")
    bayat = max(1.0, 3 / a.fps)

    sayac = dict(kamera=0, ilk=0, son=0) if os.getenv("PUHU_SAYAC") == "1" else None

    def kareler():
        no = 0
        while not dur.is_set():
            yeni, veri = ham.al(no)
            if yeni == no and bitti.is_set():
                return
            kare, zaman = veri or (None, 0)
            if yeni != no:
                if sayac is not None:
                    sayac["kamera"] += yeni - no - 1
                no = yeni
                yield kare, zaman
            elif not a.source and monotonic() - zaman >= bayat:
                yield None, zaman

    akim = akis(uygulama, kareler(), a.esik, dur, a.ardisik, sayac=sayac)
    gecikme = None
    try:
        for tampon, zaman, boyut, kutular in akim:
            if dur.is_set() or (pencere and cv2.waitKey(1) in (27, ord("q"))):
                break
            izleniyor = pencere or (http and http.izleyen)
            simdi = monotonic()
            if tampon is None or (not a.source and simdi - zaman >= bayat):
                if simdi - son_uyari < 1:
                    continue
                if zamanlar or (not zaman and son_uyari < 0):
                    print("Goruntu yok", flush=True)
                son_uyari = simdi
                zamanlar.clear()
                gecikme = None
                if not izleniyor:
                    continue
                pano = np.zeros((240, 640, 3), np.uint8)
                cv2.putText(pano, "Goruntu yok", (185, 130), 0, 1.2, (255, 255, 255), 2)
            else:
                while zamanlar and zamanlar[0] <= simdi - 1:
                    zamanlar.popleft()
                if not izleniyor:
                    zamanlar.append(simdi)
                bilgi = f"{uygulama.etiket} | {len(zamanlar)} FPS (son 1 sn)"
                if sayac is not None:
                    bilgi += " | atilan kamera={kamera} ilk={ilk} son={son}".format(**sayac)
                if not izleniyor:
                    if not http:
                        print(f"{bilgi} | gecikme {(simdi-zaman)*1000:.1f} ms | "
                              f"{len(kutular)} kutu", flush=True)
                    continue
                if gecikme is not None:
                    bilgi += f" | onceki gecikme {gecikme:.1f} ms"
                pano = goster(tampon.bgr, tampon.kazanc, boyut, kutular, bilgi)
            if http:
                panolar.koy(pano)
            else:
                cv2.imshow("GeceGor-SAR", pano)
            if kutular is not None:
                # Alımdan gösterime kadar, kuyruklar dahil. Yayında JPEG sıkıştırma hariç.
                zamanlar.append(monotonic())
                gecikme = (zamanlar[-1] - zaman) * 1000
        if hatalar:
            raise hatalar[0]
    finally:
        durdur()
        akim.close()
        kontroller.geri_al()
        if http:
            jpeg.join()
            http.shutdown()
            http.server_close()
        isci.join(timeout=1.5)
        if isci.is_alive():
            print("Kaynak zamanında kapanmadı.", flush=True)
            os._exit(1)
        if pencere:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    baslat(main)
