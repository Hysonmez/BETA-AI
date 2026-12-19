"""Bilgisayar tarafı: telefondan (ya da video/klasör/web kamerasından) kare alır, tünelden karta yollar, dönen kutuları canlı çizer.

Önce tünel:   ssh -p 2222 -N -L 19000:127.0.0.1:19000 <kullanıcı>@<kart>
Telefon:      python istemci.py http://<telefon-ip>:8080/video      (IP Webcam uygulaması)
Dosya/klasör: python istemci.py video.mp4 | python istemci.py kareler/    Web kamerası: python istemci.py 0
Ekranda q = çık. --kaydet cikti.mp4 çizilmiş görüntüyü yazar; --ekransiz pencere açmaz.
Canlı kaynakta hep en yeni kare yollanır (gecikme birikmez); dosya/klasörde hiçbir kare atlanmaz.
"""
import argparse, collections, json, os, socket, sys, threading, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alici import paket_oku, paket_yaz


class Kaynak:
    """Kareleri ayrı iş parçacığında okur. Canlıda yalnız son kareyi tutar ve kopunca yeniden bağlanır."""
    def __init__(self, yol):
        self.yol, self.canli = yol, yol.isdigit() or "://" in yol
        self.kuyruk = collections.deque(maxlen=1 if self.canli else None)
        self.kosul, self.bitti, self.dur = threading.Condition(), False, False
        threading.Thread(target=self._oku, daemon=True).start()

    def _kareler(self):
        if os.path.isdir(self.yol):
            for f in sorted(Path(self.yol).iterdir()):
                if f.suffix.lower() in (".jpg", ".jpeg", ".png") and (k := cv2.imread(str(f))) is not None:
                    yield k
            return
        while not self.dur:
            v = cv2.VideoCapture(int(self.yol) if self.yol.isdigit() else self.yol)
            while not self.dur:
                ok, k = v.read()
                if not ok:
                    break
                yield k
            v.release()
            if not self.canli:
                return
            print("kaynak koptu, yeniden bağlanılıyor…", flush=True); time.sleep(1)

    def _oku(self):
        for k in self._kareler():
            with self.kosul:
                while not self.canli and len(self.kuyruk) >= 4 and not self.dur:
                    self.kosul.wait(.1)
                self.kuyruk.append(k); self.kosul.notify_all()
            if self.dur:
                break
        with self.kosul:
            self.bitti = True; self.kosul.notify_all()

    def al(self):
        with self.kosul:
            while not self.kuyruk and not self.bitti:
                self.kosul.wait(.1)
            k = self.kuyruk.popleft() if self.kuyruk else None
            self.kosul.notify_all(); return k


def ciz(k, r, fps, gecikme):
    for x1, y1, x2, y2, s in r["kutular"]:
        cv2.rectangle(k, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        cv2.putText(k, f"dron {s:.2f}", (int(x1), max(int(y1) - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 1, cv2.LINE_AA)
    y = f"{fps:.1f} FPS | ag {r['ag_ms']:.1f} ms | gecikme {gecikme:.0f} ms | {r['saglayici'].upper()}"
    for renk, kal in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(k, y, (8, k.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, .5, renk, kal, cv2.LINE_AA)
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kaynak"); ap.add_argument("--adres", default="127.0.0.1:19000")
    ap.add_argument("--en", type=int, default=640, help="karta yollanan kare eni; oran korunur")
    ap.add_argument("--kalite", type=int, default=90, help="JPEG kalitesi; 70 küçük dronlarda başarıyı belirgin düşürüyor"); ap.add_argument("--havada", type=int, default=2, help="yanıtı beklenen en çok kare")
    ap.add_argument("--kaydet"); ap.add_argument("--kayit", help="kare başına JSON satırı"); ap.add_argument("--ekransiz", action="store_true")
    ap.add_argument("--pencere", help="pencere boyu ve konumu: GENxYUK+X+Y (ör. 1600x1200+40+40)")
    a = ap.parse_args()
    h, p = a.adres.rsplit(":", 1); s = socket.create_connection((h, int(p)), 10); s.settimeout(30)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    kay, bekleyen, yer = Kaynak(a.kaynak), collections.deque(), threading.Semaphore(a.havada)
    bit = threading.Event(); bayt = [0]

    def yolla():
        try:
            while not bit.is_set():
                if not yer.acquire(timeout=.2):
                    continue
                k = kay.al()
                if k is None:
                    break
                if k.shape[1] > a.en:
                    k = cv2.resize(k, (a.en, round(k.shape[0] * a.en / k.shape[1])), interpolation=cv2.INTER_AREA)
                j = cv2.imencode(".jpg", k, [cv2.IMWRITE_JPEG_QUALITY, a.kalite])[1].tobytes()
                bekleyen.append((k, time.perf_counter())); bayt[0] += len(j); paket_yaz(s, j)
            s.shutdown(socket.SHUT_WR)  # alıcı kalan yanıtları bitirip kapatır
        except OSError as e:
            if not bit.is_set(): print("yollama hatası:", e, flush=True)

    threading.Thread(target=yolla, daemon=True).start()
    zam, gec, n, kutu, vid, t0 = collections.deque(maxlen=30), [], 0, 0, None, time.perf_counter()
    kf = open(a.kayit, "w") if a.kayit else None
    try:
        while (c := paket_oku(s)) is not None:
            r = json.loads(c); k, t = bekleyen.popleft(); yer.release(); simdi = time.perf_counter()
            if "hata" in r:
                print(r["hata"]); continue
            zam.append(simdi); gec.append((simdi - t) * 1e3); n += 1; kutu += len(r["kutular"])
            if kf: kf.write(json.dumps(r) + "\n")
            fps = (len(zam) - 1) / (zam[-1] - zam[0]) if len(zam) > 1 else 0.
            if a.kaydet or not a.ekransiz:
                ciz(k, r, fps, gec[-1])
            if a.kaydet:
                if vid is None:
                    vid, boy = cv2.VideoWriter(a.kaydet, cv2.VideoWriter_fourcc(*"mp4v"), 15, k.shape[1::-1]), k.shape
                vid.write(k if k.shape == boy else cv2.resize(k, boy[1::-1]))
            if not a.ekransiz:
                if a.pencere and not getattr(a, "_pencere_kuruldu", False):
                    import re
                    g, y, x0, y0 = map(int, re.match(r"(\d+)x(\d+)\+(-?\d+)\+(-?\d+)", a.pencere).groups())
                    cv2.namedWindow("tamga - dron tespiti", cv2.WINDOW_NORMAL); cv2.resizeWindow("tamga - dron tespiti", g, y); cv2.moveWindow("tamga - dron tespiti", x0, y0)
                    a._pencere_kuruldu = True
                cv2.imshow("tamga - dron tespiti", k)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except (OSError, KeyboardInterrupt) as e:
        print("durdu:", e or "kullanıcı", flush=True)
    finally:
        bit.set(); kay.dur = True; s.close()
        if vid is not None: vid.release()
        if kf: kf.close()
        if not a.ekransiz: cv2.destroyAllWindows()
    if n:
        sn = time.perf_counter() - t0
        print(f"{n} kare, {kutu} kutu, {n / sn:.1f} FPS, gecikme ortanca {np.median(gec):.0f} ms / p95 {np.percentile(gec, 95):.0f} ms, {bayt[0] / n / 1e3:.1f} kB/kare, {bayt[0] / sn / 1e3:.0f} kB/s")


if __name__ == "__main__":
    main()
