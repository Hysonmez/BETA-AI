"""Canlı gösterim: İHA'yı kartta takip eder, sonucu tarayıcıya MJPEG olarak yayınlar.

Kaynak: kamera numarası (0), video dosyası ya da ağ akışı (ör. telefondan RTSP/HTTP).
Yayın: http://<kart-ip>:8766/  (kartın ekranı olmadığı için sonuç dizüstünde izlenir)

Hedef ilk karede --kutu (ya da test videosunda --hedef) ile verilir; verilmezse dedektör tüm kareyi
arar ve en güvenli tespiti hedef olarak alır. Kutu rengi: yeşil takip / doğrulandı, pembe kurtarıldı,
sarı doğrulanamadı (dedektör o kontrolde hedefi teyit etmedi; takip sürer). Alt köşedeki pencere küçük
hedefin çevresini büyütür. Test videosunda --gercek, etiketteki gerçek kutuyu ve IoU'yu da gösterir.

Örnek:
  sudo su; source /opt/t3-edgeai-env
  python3 src/canli.py --kaynak test-seti/girdi/uav_000019.mp4 --hedef test-seti/hedef/uav_000019.txt --kaynak-hizinda
  python3 src/canli.py --kaynak 0 --kutu 300,200,40,24
"""
import argparse
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kurtarma import ADIM, Kurtarma, Secici, iou_dizi  # noqa: E402
from takipci import VitTakipci  # noqa: E402
from tespit import Dedektor  # noqa: E402

YESIL, PEMBE, SARI, GRI, BEYAZ = (80, 230, 80), (255, 80, 255), (0, 220, 255), (150, 150, 150), (235, 235, 235)
MAVI = (255, 200, 0)
son_jpeg = None
kilit = threading.Lock()


class Yayin(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
        self.end_headers()
        try:
            while True:
                with kilit:
                    veri = son_jpeg
                if veri:
                    self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\n\r\n" + veri + b"\r\n")
                time.sleep(0.04)
        except (BrokenPipeError, ConnectionResetError):
            pass


def kutu_ciz(k, kutu, renk, kalin=2, yazi=None):
    x, y, g, h = (int(round(v)) for v in kutu)
    pay = 4 if max(g, h) < 24 else 0          # küçük hedef görünsün diye kutu biraz büyütülür
    cv2.rectangle(k, (x - pay, y - pay), (x + g + pay, y + h + pay), renk, kalin)
    if yazi:
        cv2.putText(k, yazi, (x - pay, max(14, y - pay - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, renk, 1)


def serit(k, ust, alt=None):
    H, W = k.shape[:2]
    for metin, y0 in ((ust, 0), (alt, H - 26)):
        if not metin:
            continue
        tw = cv2.getTextSize(metin, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)[0][0]
        cv2.rectangle(k, (0, y0), (W, y0 + 26), (20, 20, 20), -1)
        cv2.putText(k, metin, (8, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, min(0.52, 0.52 * (W - 16) / tw), BEYAZ, 1)


def buyutec(cikti, kare, kutu, renk, gercek, pencere):
    """Hedefin çevresini büyütüp alt köşeye koyar (küçük hedef tam karede seçilmiyor).

    pencere = {"sol", "acik"}: hedefin üstüne gelirse öbür köşeye geçer; hedef büyüyünce kapanır."""
    H, W = kare.shape[:2]
    b = min(H, W) // 3                                 # pencerenin kenarı
    x, y, g, h = kutu
    s = int(min(max(48, 3 * max(g, h)), H, W))         # büyütülen bölgenin kenarı
    olc = b / s
    pencere["acik"] = olc >= (1.25 if pencere["acik"] else 1.5)   # eşik farkı: sınırda yanıp sönmesin
    if not pencere["acik"]:
        return
    x0 = int(np.clip(x + g / 2 - s / 2, 0, W - s))
    y0 = int(np.clip(y + h / 2 - s / 2, 0, H - s))
    v = H - 34 - b
    u = 8 if pencere["sol"] else W - 8 - b
    if x < u + b + 10 and x + g > u - 10 and y < v + b + 10 and y + h > v - 10:
        pencere["sol"] = not pencere["sol"]
        u = 8 if pencere["sol"] else W - 8 - b
    pen = cv2.resize(kare[y0:y0 + s, x0:x0 + s], (b, b), interpolation=cv2.INTER_CUBIC)
    for k, r, kalin in ((gercek, MAVI, 1), (kutu, renk, 2)):
        if k is not None:
            cv2.rectangle(pen, (int((k[0] - x0) * olc), int((k[1] - y0) * olc)),
                          (int((k[0] + k[2] - x0) * olc), int((k[1] + k[3] - y0) * olc)), r, kalin)
    cv2.rectangle(pen, (0, 0), (b, 18), (20, 20, 20), -1)
    cv2.putText(pen, "yakin gorunum x%.1f" % olc, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, BEYAZ, 1)
    cikti[v:v + b, u:u + b] = pen
    cv2.rectangle(cikti, (u - 1, v - 1), (u + b, v + b), BEYAZ, 1)


def hedef_bul(dedektor, kare, esik):
    kutular, guven = dedektor.ara(kare)
    if not len(guven) or guven.max() < esik:
        return None
    return kutular[int(np.argmax(guven))]


def _durdur(*_):
    # SIGTERM'de de finally çalışsın: TIDL oturumu kapanmazsa C7x kaynakları açık kalır
    raise KeyboardInterrupt


def main():
    global son_jpeg
    signal.signal(signal.SIGTERM, _durdur)
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", default="0")
    ap.add_argument("--model-dizini", default=str(Path(__file__).resolve().parent.parent / "model"))
    ap.add_argument("--kutu", default=None, help="ilk karedeki hedef: x,y,g,h (verilmezse dedektör bulur)")
    ap.add_argument("--hedef", default=None,
                    help="test-seti/hedef/<ad>.txt: hedef bu dosyanın ilk satırından alınır (değerlendirmedeki gibi)")
    ap.add_argument("--gercek", action="store_true",
                    help="--hedef dosyasındaki gerçek kutuyu her karede çiz ve IoU'yu yaz (test videoları için)")
    ap.add_argument("--bulma-esigi", type=float, default=0.5)
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--kayit", default=None, help="çıktıyı ayrıca bu video dosyasına yaz")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--dongu", action="store_true", help="video bitince başa sar")
    ap.add_argument("--kaynak-hizinda", action="store_true", help="video dosyasını kendi kare hızında oynat")
    ap.add_argument("--gercek-zamanli", action="store_true",
                    help="video dosyasını kamera gibi oynat: işlem yetişmezse aradaki kareleri atla")
    a = ap.parse_args()

    # --kaynak ve --hedef virgülle ayrılmış liste olabilir: videolar sırayla oynatılır
    kaynaklar = [int(k) if k.isdigit() else k for k in a.kaynak.split(",")]
    hedefler = a.hedef.split(",") if a.hedef else [None] * len(kaynaklar)
    if len(hedefler) != len(kaynaklar):
        sys.exit("--hedef, --kaynak ile aynı sayıda dosya içermeli")

    def video_ac(i):
        cap = cv2.VideoCapture(kaynaklar[i])
        if not cap.isOpened():
            sys.exit(f"kaynak açılamadı: {kaynaklar[i]}")
        h = hedefler[i]
        kutu = a.kutu if i == 0 and a.kutu else (",".join(open(h).readline().split(",")[:4]) if h else None)
        gercek = np.loadtxt(h, delimiter=",", ndmin=2) if h and a.gercek else None
        return cap, kutu, gercek, cap.get(cv2.CAP_PROP_FPS) or 30.0

    vi = 0
    cap, ilk_kutu, gercek, kaynak_fps = video_ac(vi)
    model = Path(a.model_dizini)
    dedektor = Dedektor(model / "dedektor", cpu_zorla=a.cpu)
    ag = VitTakipci.oturum_ac(model / "takipci" / "vittrack.onnx", 4)
    secici = Secici(model / "secici" / "secici.npz")
    sunucu = ThreadingHTTPServer(("0.0.0.0", a.port), Yayin)
    threading.Thread(target=sunucu.serve_forever, daemon=True).start()
    birim = "C7x/TIDL" if dedektor.tidl else "CPU"
    print(f"yayın: http://<kart-ip>:{a.port}/  | dedektör: {birim}", flush=True)

    yazici, tk, modul = None, None, None
    j, kurtarma, durum, sureler = 0, 0, "HEDEF ARANIYOR", []
    n, pencere = -1, {"sol": False, "acik": True}              # n: videodaki kare sırası
    son_kare, baslangic = 0.0, None
    try:
        while True:
            dosya = isinstance(kaynaklar[vi], str)
            kare_araligi = 1.0 / kaynak_fps if a.kaynak_hizinda or a.gercek_zamanli else 0.0
            if a.gercek_zamanli and dosya:                     # kamera gibi: geride kalınan kareler atlanır
                if baslangic is None:
                    baslangic = time.time()
                hedef_n = int((time.time() - baslangic) * kaynak_fps)
                while n + 1 < hedef_n and cap.grab():
                    n += 1
            ok, kare = cap.read()
            if not ok:
                if dosya and (vi + 1 < len(kaynaklar) or a.dongu):   # sıradaki video (ya da başa sar)
                    cap.release()
                    vi = (vi + 1) % len(kaynaklar)
                    cap, ilk_kutu, gercek, kaynak_fps = video_ac(vi)
                    tk, n, baslangic, pencere = None, -1, None, {"sol": False, "acik": True}
                    continue
                break
            n += 1
            bas = time.perf_counter()
            adaylar = None
            if tk is None:                                     # başlatma
                kutu = (np.array([float(v) for v in ilk_kutu.split(",")]) if ilk_kutu
                        else hedef_bul(dedektor, kare, a.bulma_esigi))
                ilk_kutu = None
                if kutu is not None:
                    kt = tuple(int(round(v)) for v in kutu)
                    tk = VitTakipci(ag)
                    tk.init(kare, kt)
                    modul = Kurtarma(secici, kare, kutu)
                    kutu, j, durum = np.array(kt, float), 0, "TAKIP"
            else:
                j += 1
                b, k = tk.update(kare)
                if b:
                    kutu = np.array(k, float)
                if j % ADIM == 0:
                    kutular, guven = dedektor.ara(kare)
                    adaylar = kutular[guven >= 0.10]
                    once = modul.dogrulama
                    kutu, degisti, g = modul.karar(kare, j // ADIM, kutu, kutular, guven)
                    if degisti:
                        kurtarma += 1
                        durum = "KURTARILDI"
                        if g >= secici.kutu_en_az:
                            tk = VitTakipci(ag)
                            tk.init(kare, tuple(int(round(v)) for v in kutu))
                    elif modul.dogrulama > once:
                        durum = "DOGRULANDI"
                    else:
                        durum = "DOGRULANAMADI"
            sureler = (sureler + [time.perf_counter() - bas])[-30:]
            fps = len(sureler) / max(sum(sureler), 1e-6)

            cikti = kare.copy()
            if adaylar is not None:
                for k in adaylar:
                    kutu_ciz(cikti, k, GRI, 1)
            gk = gercek[n, :4] if gercek is not None and n < len(gercek) and gercek[n, 4] > 0 else None
            if gk is not None:
                kutu_ciz(cikti, gk, MAVI, 1)
            alt = f"durum: {durum} | kurtarma: {kurtarma}"
            if tk is not None:
                renk = PEMBE if durum == "KURTARILDI" else (SARI if durum == "DOGRULANAMADI" else YESIL)
                kutu_ciz(cikti, kutu, renk, 2, "IHA")
                if gercek is not None and n < len(gercek):
                    alt += (" | IoU %.2f (gercek: mavi)" % iou_dizi(np.asarray(kutu, float)[None], gk[None])[0]
                            if gk is not None else " | hedef gorunmuyor")
            ded_ms = float(np.mean(dedektor.sureler[-20:])) if dedektor.sureler else 0.0
            ad = Path(kaynaklar[vi]).stem + " | " if dosya else ""
            serit(cikti, f"IHA takibi | {ad}dedektor {birim} {ded_ms:.0f} ms/parca | {fps:.1f} FPS", alt)
            if tk is not None:
                buyutec(cikti, kare, kutu, renk, gk, pencere)
            jpeg = cv2.imencode(".jpg", cikti, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            with kilit:
                son_jpeg = jpeg
            if a.kayit:
                if yazici is None:
                    yazici = cv2.VideoWriter(a.kayit, cv2.VideoWriter_fourcc(*"mp4v"), 30,
                                             (cikti.shape[1], cikti.shape[0]))
                yazici.write(cikti)
            if kare_araligi:
                bekle = kare_araligi - (time.time() - son_kare)
                if bekle > 0:
                    time.sleep(bekle)
                son_kare = time.time()
    except KeyboardInterrupt:
        print("durduruldu", flush=True)
    finally:
        if yazici is not None:
            yazici.release()
        dedektor.kapat()
        sunucu.shutdown()


if __name__ == "__main__":
    main()
