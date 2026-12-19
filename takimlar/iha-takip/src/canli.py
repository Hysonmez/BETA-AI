"""Canlı gösterim: İHA'yı kartta takip eder, sonucu tarayıcıya MJPEG olarak yayınlar.

Kaynak: kamera numarası (0), video dosyası ya da ağ akışı (ör. telefondan RTSP/HTTP).
Yayın: http://<kart-ip>:8766/  (kartın ekranı olmadığı için sonuç dizüstünde izlenir)

Hedef ilk karede --kutu (ya da test videosunda --hedef) ile verilir; verilmezse dedektör tüm kareyi
arar ve en güvenli tespiti hedef olarak alır. --yan-yana ile takipçinin tek başına davranışı da sağda gösterilir: aynı
kare, aynı takipçi, yalnız kurtarma modülü yok.

Örnek:
  sudo su; source /opt/t3-edgeai-env
  python3 src/canli.py --kaynak test-seti/girdi/uav_000019.mp4 --hedef test-seti/hedef/uav_000019.txt --yan-yana --kaynak-hizinda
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
from kurtarma import ADIM, Kurtarma, Secici  # noqa: E402
from takipci import VitTakipci  # noqa: E402
from tespit import Dedektor  # noqa: E402

YESIL, TURUNCU, KIRMIZI, GRI, BEYAZ = (80, 230, 80), (0, 165, 255), (60, 60, 255), (150, 150, 150), (235, 235, 235)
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
    W = k.shape[1]
    cv2.rectangle(k, (0, 0), (W, 26), (20, 20, 20), -1)
    cv2.putText(k, ust, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, BEYAZ, 1)
    if alt:
        H = k.shape[0]
        cv2.rectangle(k, (0, H - 26), (W, H), (20, 20, 20), -1)
        cv2.putText(k, alt, (8, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.52, BEYAZ, 1)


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
    ap.add_argument("--bulma-esigi", type=float, default=0.5)
    ap.add_argument("--yan-yana", action="store_true", help="sağda takipçinin tek başına halini de göster")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--kayit", default=None, help="çıktıyı ayrıca bu video dosyasına yaz")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--dongu", action="store_true", help="video bitince başa sar")
    ap.add_argument("--kaynak-hizinda", action="store_true", help="video dosyasını kendi kare hızında oynat")
    a = ap.parse_args()

    if a.hedef and not a.kutu:
        a.kutu = ",".join(open(a.hedef).readline().split(",")[:4])
    kaynak = int(a.kaynak) if a.kaynak.isdigit() else a.kaynak
    cap = cv2.VideoCapture(kaynak)
    if not cap.isOpened():
        sys.exit(f"kaynak açılamadı: {a.kaynak}")
    model = Path(a.model_dizini)
    dedektor = Dedektor(model / "dedektor", cpu_zorla=a.cpu)
    ag = VitTakipci.oturum_ac(model / "takipci" / "vittrack.onnx", 4)
    secici = Secici(model / "secici" / "secici.npz")
    sunucu = ThreadingHTTPServer(("0.0.0.0", a.port), Yayin)
    threading.Thread(target=sunucu.serve_forever, daemon=True).start()
    birim = "C7x/TIDL" if dedektor.tidl else "CPU"
    print(f"yayın: http://<kart-ip>:{a.port}/  | dedektör: {birim}", flush=True)

    kare_araligi = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 30.0) if a.kaynak_hizinda else 0.0
    yazici, b_tk, a_tk, modul = None, None, None, None
    j, kurtarma, durum, sureler = 0, 0, "HEDEF ARANIYOR", []
    son_kare = 0.0
    try:
        while True:
            ok, kare = cap.read()
            if not ok:
                if a.dongu and isinstance(kaynak, str):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    b_tk = a_tk = None
                    continue
                break
            bas = time.perf_counter()
            adaylar = None
            if b_tk is None:                                   # başlatma
                kutu = (np.array([float(v) for v in a.kutu.split(",")]) if a.kutu and j == 0
                        else hedef_bul(dedektor, kare, a.bulma_esigi))
                if kutu is not None:
                    kt = tuple(int(round(v)) for v in kutu)
                    b_tk, a_tk = VitTakipci(ag), VitTakipci(ag)
                    b_tk.init(kare, kt)
                    a_tk.init(kare, kt)
                    modul = Kurtarma(secici, kare, kutu)
                    b_kutu, a_kutu, j, durum = np.array(kt, float), np.array(kt, float), 0, "TAKIP"
            else:
                j += 1
                ok_b, k = b_tk.update(kare)
                if ok_b:
                    b_kutu = np.array(k, float)
                if a.yan_yana:
                    ok_a, k = a_tk.update(kare)
                    if ok_a:
                        a_kutu = np.array(k, float)
                if j % ADIM == 0:
                    kutular, guven = dedektor.ara(kare)
                    adaylar = kutular[guven >= 0.10]
                    once = modul.dogrulama
                    b_kutu, degisti, g = modul.karar(kare, j // ADIM, b_kutu, kutular, guven)
                    if degisti:
                        kurtarma += 1
                        durum = "KURTARILDI"
                        if g >= secici.kutu_en_az:
                            b_tk = VitTakipci(ag)
                            b_tk.init(kare, tuple(int(round(v)) for v in b_kutu))
                    elif modul.dogrulama > once:
                        durum = "DOGRULANDI"
                    else:
                        durum = "DOGRULANAMADI"
            sureler = (sureler + [time.perf_counter() - bas])[-30:]
            fps = len(sureler) / max(sum(sureler), 1e-6)

            sol = kare.copy()
            if adaylar is not None:
                for k in adaylar:
                    kutu_ciz(sol, k, GRI, 1)
            if b_tk is not None:
                renk = TURUNCU if durum == "KURTARILDI" else (YESIL if durum != "DOGRULANAMADI" else KIRMIZI)
                kutu_ciz(sol, b_kutu, renk, 2, "IHA")
            ded_ms = float(np.mean(dedektor.sureler[-20:])) if dedektor.sureler else 0.0
            serit(sol, f"Takipci + kurtarma | {birim} | {fps:.1f} FPS | dedektor {ded_ms:.0f} ms/parca",
                  f"durum: {durum} | kurtarma: {kurtarma}")
            cikti = sol
            if a.yan_yana:
                sag = kare.copy()
                if a_tk is not None:
                    kutu_ciz(sag, a_kutu, (255, 200, 80), 2, "IHA")
                serit(sag, "Takipci tek basina (VitTrack)", "kurtarma modulu yok")
                cikti = np.hstack([sol, sag])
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
