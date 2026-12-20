#!/usr/bin/env python3
"""VİRA Edge canlı uygulama: kameradan araç tipi tespiti ve sayımı, sonuç tarayıcıda.

Kartta root olarak (TIDL hızlandırıcısı için):
  sudo su
  source /opt/t3-edgeai-env
  python3 src/canli.py --kaynak 0                                  # USB kamera (/dev/video0)
  python3 src/canli.py --kaynak http://127.0.0.1:9000/video        # SSH tüneliyle gelen telefon kamerası
  python3 src/canli.py --kaynak trafik.mp4                         # video dosyası
  python3 src/canli.py --kaynak 0 --akis-yok --kayit demo.mp4      # yayın yerine işlenmiş görüntüyü dosyaya yaz

Sonuç akışı: http://<kart>:8080 (uzaktan erişimde: ssh -L 8080:localhost:8080 ...)
Görüntü karttan dışarı çıkmak zorunda değildir: --akis-yok ile yalnızca sayımlar (olaylar.jsonl) üretilir.
"""
import argparse
import json
import signal
import sys
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arac_tipi import AracTipiModeli, SINIFLAR  # noqa: E402

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
# Ekrandaki cihaz adı: yalnızca Edge AI ortamı kurulu kartta "T3-GEM-O1" yazar, bilgisayarda "PC"
CIHAZ = "T3-GEM-O1" if Path("/opt/t3-edgeai-env").exists() else "PC"
RENKLER = [(66, 135, 245), (60, 60, 230), (60, 180, 75), (0, 165, 255), (200, 80, 200), (240, 200, 0), (0, 210, 210)]


class SonKare:
    """Kaynaktan sürekli okur, yalnızca en son kareyi tutar (gecikme birikmez)."""

    def __init__(self, kaynak):
        k = int(kaynak) if str(kaynak).isdigit() else kaynak
        self.cap = cv2.VideoCapture(k)
        if not self.cap.isOpened():
            raise SystemExit(f"kaynak açılamadı: {kaynak}")
        self.dosya = isinstance(k, str) and Path(k).exists()
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.kare, self.bitti, self.kilit = None, False, threading.Lock()
        threading.Thread(target=self._oku, daemon=True).start()

    def _oku(self):
        while not self.bitti:
            ok, kare = self.cap.read()
            if not ok:
                self.bitti = True
                break
            with self.kilit:
                self.kare = kare
            if self.dosya:
                time.sleep(1.0 / self.fps)  # dosyayı gerçek zamanlı hızda oynat

    def al(self):
        with self.kilit:
            k, self.kare = self.kare, None
            return k


class Izleyici:
    """IoU tabanlı basit takip: her araca kimlik verir, tipini oylar, bir kez sayar."""

    def __init__(self, iou_esik=0.3, kayip_limiti=15, min_gorulme=3):
        self.izler, self.sonraki = {}, 1
        self.iou_esik, self.kayip_limiti, self.min_gorulme = iou_esik, kayip_limiti, min_gorulme
        self.sayim = Counter()

    @staticmethod
    def _iou(a, b):
        x1, y1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
        x2, y2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
        k = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        return k / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - k + 1e-9)

    def guncelle(self, tespitler, tam=None):
        """Döndürür: [(kimlik, kutu, tip, skor)], yeni sayılan [(kimlik, tip)].

        tam: her tespit için aracın kadraja yatayda tamamen girip girmediği. Tip oyu ve sayım yalnızca
        tam görünen karelerden yapılır; kadrajın kenarında yarım kalan araçlar en sık yanlış sınıflanır.
        Henüz hiç tam görünmemiş araçların tipi None döner (ekranda etiketsiz gösterilir).
        """
        atanmis, sonuc, yeni = set(), [], []
        kimlikler = list(self.izler)
        sira = np.argsort(-tespitler[:, 4]) if len(tespitler) else []
        for t in sira:
            d = tespitler[t]
            tam_mi = True if tam is None else bool(tam[t])
            en_iyi, en_iou = None, self.iou_esik
            if kimlikler:
                kutular = np.array([self.izler[i]["kutu"] for i in kimlikler])
                ious = self._iou(d[:4], kutular)
                for j in np.argsort(-ious):
                    if kimlikler[j] not in atanmis and ious[j] >= en_iou:
                        en_iyi = kimlikler[j]
                        break
            if en_iyi is None:
                en_iyi = self.sonraki
                self.sonraki += 1
                self.izler[en_iyi] = {"oylar": Counter(), "gorulme": 0, "sayildi": False}
            iz = self.izler[en_iyi]
            iz.update(kutu=d[:4], kayip=0)
            atanmis.add(en_iyi)
            if tam_mi:
                iz["gorulme"] += 1
                iz["oylar"][int(d[5])] += float(d[4])
            if not iz["oylar"]:
                sonuc.append((en_iyi, d[:4], None, float(d[4])))
                continue
            tip = SINIFLAR[iz["oylar"].most_common(1)[0][0]]
            if not iz["sayildi"] and iz["gorulme"] >= self.min_gorulme:
                iz["sayildi"] = True
                self.sayim[tip] += 1
                yeni.append((en_iyi, tip))
            sonuc.append((en_iyi, d[:4], tip, float(d[4])))
        for i in kimlikler:
            if i not in atanmis:
                self.izler[i]["kayip"] += 1
                if self.izler[i]["kayip"] > self.kayip_limiti:
                    del self.izler[i]
        return sonuc, yeni


class Yayin:
    jpeg, durum, kilit = None, {}, threading.Lock()


class Isleyici(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.startswith("/video"):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
            self.end_headers()
            try:
                while True:
                    with Yayin.kilit:
                        jpeg = Yayin.jpeg
                    if jpeg is not None:
                        self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                    time.sleep(0.04)
            except (BrokenPipeError, ConnectionResetError):
                return
        elif self.path.startswith("/durum"):
            with Yayin.kilit:
                govde = json.dumps(Yayin.durum, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(govde)
        else:
            sayfa = ("<!doctype html><meta charset=utf-8><title>VİRA Edge</title>"
                     "<body style='margin:0;background:#111;color:#eee;font-family:sans-serif'>"
                     "<img src='/video' style='width:100%;max-height:92vh;object-fit:contain'>"
                     "<pre id=d style='margin:8px'></pre><script>setInterval(()=>fetch('/durum')"
                     ".then(r=>r.json()).then(j=>d.textContent=JSON.stringify(j,null,1)),1000)</script>")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(sayfa.encode())


def ciz(kare, izler, sayim, fps, cikarim_ms, yer, plaka_bulanik):
    for kimlik, k, tip, skor in izler:
        x1, y1, x2, y2 = [int(v) for v in k]
        if plaka_bulanik and y2 > y1 and x2 > x1:
            # kaba gizlilik: plakanın bulunduğu alt bölgeyi bulanıklaştır
            yb = y1 + int((y2 - y1) * 0.62)
            bolge = kare[yb:y2, x1:x2]
            if bolge.size:
                kare[yb:y2, x1:x2] = cv2.GaussianBlur(bolge, (0, 0), 12)
        if tip is None:  # kadraja henüz tam girmemiş araç: tip oyu yok, etiketsiz gri çerçeve
            cv2.rectangle(kare, (x1, y1), (x2, y2), (150, 150, 150), 1)
            continue
        renk = RENKLER[SINIFLAR.index(tip)]
        cv2.rectangle(kare, (x1, y1), (x2, y2), renk, 2)
        etiket = f"#{kimlik} {tip} {skor:.2f}"
        (tw, th), _ = cv2.getTextSize(etiket, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(kare, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), renk, -1)
        cv2.putText(kare, etiket, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    satirlar = [f"{CIHAZ} | {yer} | {fps:.1f} FPS | cikarim {cikarim_ms:.0f} ms"]
    satirlar += [f"{t}: {sayim.get(t, 0)}" for t in SINIFLAR]
    satirlar.append(f"toplam: {sum(sayim.values())}")
    y = 24
    for s in satirlar:
        cv2.putText(kare, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(kare, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        y += 22
    return kare


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kaynak", required=True, help="kamera numarası, video dosyası ya da akış adresi")
    ap.add_argument("--model", default=str(TAKIM_DIZINI / "model" / "arac_tipi_yolo26m_640_tidl.onnx"))
    ap.add_argument("--artifacts", default=str(TAKIM_DIZINI / "model" / "artifacts"))
    ap.add_argument("--cpu", action="store_true", help="hızlandırıcı yerine yalnız CPU")
    ap.add_argument("--guven", type=float, default=None,
                    help="güven eşiği; varsayılan hızlandırıcıda (INT8) 0.25, CPU'da (float) 0.35. "
                         "INT8 modelin skorları float modele göre ~%%30 düşük çıkıyor (gece görüntüleriyle ölçüldü)")
    ap.add_argument("--kenar-payi", type=float, default=0.01,
                    help="sol/sağ kenara bu oranda (görüntü genişliğine göre) yakın kutular yarım sayılır: "
                         "tip oyuna ve sayıma katılmaz (0: kapalı)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--akis-yok", action="store_true", help="görüntü yayınlama, yalnızca sayım ve olaylar")
    ap.add_argument("--plaka-bulanik", action="store_true", help="yayında araçların alt bölgesini bulanıklaştır")
    ap.add_argument("--olaylar", default="olaylar.jsonl", help="sayılan araçların yazıldığı dosya")
    ap.add_argument("--genislik", type=int, default=960, help="yayın görüntüsünün genişliği")
    ap.add_argument("--kayit", default=None,
                    help="işlenmiş görüntüyü bu video dosyasına da yaz (ör. demo.mp4); Ctrl+C ile durdurulabilir")
    ap.add_argument("--kayit-fps", type=float, default=10.0, help="kayıt videosunun kare hızı")
    a = ap.parse_args()

    model = AracTipiModeli(a.model, artifacts=a.artifacts, yalniz_cpu=a.cpu)
    if a.guven is None:
        a.guven = 0.25 if "TIDL" in model.hizlandirici else 0.35
    print(f"model hazır: {model.hizlandirici} | güven eşiği {a.guven:g}", flush=True)
    kaynak = SonKare(a.kaynak)
    izleyici = Izleyici()
    if not a.akis_yok:
        threading.Thread(target=ThreadingHTTPServer(("0.0.0.0", a.port), Isleyici).serve_forever, daemon=True).start()
        print(f"yayın: http://0.0.0.0:{a.port}", flush=True)

    def _durdur(*_):  # timeout/kill ile durdurulunca da kayıt dosyası düzgün kapansın
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _durdur)
    sureler, son_yazim, baslangic = [], time.time(), time.time()
    yazici = None
    try:
        with open(a.olaylar, "a", encoding="utf-8") as olay_dosyasi:
            while True:
                kare = kaynak.al()
                if kare is None:
                    if kaynak.bitti:
                        break
                    time.sleep(0.002)
                    continue
                t0 = time.perf_counter()
                zaman = []
                tespitler = model.tespit_et(kare, guven=a.guven, zaman=zaman)
                pay = a.kenar_payi * kare.shape[1]
                tam = None
                if a.kenar_payi > 0 and len(tespitler):
                    tam = (tespitler[:, 0] > pay) & (tespitler[:, 2] < kare.shape[1] - pay)
                izler, yeni = izleyici.guncelle(tespitler, tam)
                sureler.append(time.perf_counter() - t0)
                sureler = sureler[-30:]
                fps = len(sureler) / sum(sureler)
                for kimlik, tip in yeni:
                    olay = {"zaman": round(time.time() - baslangic, 2), "kimlik": kimlik, "tip": tip}
                    olay_dosyasi.write(json.dumps(olay, ensure_ascii=False) + "\n")
                    olay_dosyasi.flush()
                    print(f"[{olay['zaman']:8.2f} s] yeni araç #{kimlik}: {tip}", flush=True)
                durum = {"fps": round(fps, 1), "cikarim_ms": round(zaman[0][1] * 1e3, 1),
                         "hizlandirici": model.hizlandirici, "sayim": dict(izleyici.sayim),
                         "toplam": sum(izleyici.sayim.values()), "anlik_arac": len(izler)}
                if not a.akis_yok or a.kayit:
                    cizili = ciz(kare, izler, izleyici.sayim, fps, zaman[0][1] * 1e3, model.hizlandirici,
                                 a.plaka_bulanik)
                    if cizili.shape[1] > a.genislik:
                        o = a.genislik / cizili.shape[1]
                        cizili = cv2.resize(cizili, (a.genislik, int(cizili.shape[0] * o)))
                    if not a.akis_yok:
                        ok, jpeg = cv2.imencode(".jpg", cizili, [cv2.IMWRITE_JPEG_QUALITY, 80])
                        with Yayin.kilit:
                            Yayin.jpeg, Yayin.durum = jpeg.tobytes() if ok else Yayin.jpeg, durum
                    if a.kayit:
                        if yazici is None:
                            h, w = cizili.shape[:2]
                            kod = "mp4v" if a.kayit.lower().endswith(".mp4") else "MJPG"
                            yazici = cv2.VideoWriter(a.kayit, cv2.VideoWriter_fourcc(*kod), a.kayit_fps, (w, h))
                            if not yazici.isOpened():
                                raise SystemExit(f"kayıt dosyası açılamadı: {a.kayit}")
                            print(f"kayıt: {a.kayit} ({w}x{h}, {a.kayit_fps:g} FPS)", flush=True)
                        yazici.write(cizili)
                if time.time() - son_yazim > 2:
                    print(f"FPS {durum['fps']:5.1f} | çıkarım {durum['cikarim_ms']:6.1f} ms | sayım {durum['sayim']}",
                          flush=True)
                    son_yazim = time.time()
    except KeyboardInterrupt:
        print("durduruldu.")
    finally:
        if yazici is not None:
            yazici.release()  # mp4 dosyasının düzgün kapanması için
    print("Toplam sayım:", dict(izleyici.sayim))


if __name__ == "__main__":
    main()
