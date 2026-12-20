"""Kameradan canlı güvenli iniş alanı gösterimi.
  python src/canli.py --kisitla --sure 85 --kaydet gosterim.mp4    bilgisayar (4 çekirdek, 4 GB)
Kaynak: kamera numarası ya da video dosyası (fotoğraflar için fotograf.py). Çıkmak için q."""
import argparse, sys, threading, time
from collections import deque
from pathlib import Path
import cv2
import numpy as np
from cikarim import Model
from inis import InisSecici, ciz
from ortak import GUVENLI, on_isle

EN, BOY, KAYIT_FPS = 1280, 720, 20
PENCERE = "5STONE - Guvenli Inis (q: cikis)"


class Kaynak:
    """Ayrı iş parçacığında okur, hep en yeni kareyi verir; model yavaşsa görüntü geriden gelmez."""

    def __init__(self, ad, basla=0):
        self.no, self.kare, self.bitti, self.ad = 0, None, False, ad
        self.kilit, self.durdur = threading.Lock(), threading.Event()
        if ad.isdigit():
            self.tur = "KAMERA"
            self.k = cv2.VideoCapture(int(ad), cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
            self.k.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.k.set(cv2.CAP_PROP_FRAME_WIDTH, EN); self.k.set(cv2.CAP_PROP_FRAME_HEIGHT, BOY)
            hedef = self._akis
        else:
            self.tur = "KAYITLI VIDEO"
            self.k, hedef = cv2.VideoCapture(ad), self._akis
            self.k.set(cv2.CAP_PROP_POS_MSEC, basla * 1000)
        if not self.k.isOpened():
            raise SystemExit(f"Kaynak açılamadı: {ad}. Kamerayı başka bir program kullanıyor olabilir.")
        self.is_ = threading.Thread(target=hedef, daemon=True)
        self.is_.start()

    def _koy(self, kare):
        with self.kilit:
            self.kare, self.no = kare, self.no + 1

    def _akis(self):
        bekle = 1 / (self.k.get(cv2.CAP_PROP_FPS) or 30) if self.tur == "KAYITLI VIDEO" else 0
        hata, sonraki = 0, time.perf_counter()
        while not self.durdur.is_set():
            tamam, kare = self.k.read()
            if not tamam:
                hata += 1
                if bekle or hata > 100:
                    break
                time.sleep(0.02)
                continue
            hata = 0
            self._koy(kare)
            if bekle:
                sonraki += bekle
                time.sleep(max(0, sonraki - time.perf_counter()))
        self.k.release()
        self.bitti = True

    def al(self, onceki_no):
        with self.kilit:
            return (self.no, self.kare) if self.no != onceki_no else (onceki_no, None)

    def kapat(self):
        self.durdur.set(); self.is_.join(3)


class Kayit:
    """Son ekranı sabit hızda dosyaya yazar; kayıt süresi gerçek süreyle aynı olur."""

    def __init__(self, yol):
        Path(yol).parent.mkdir(parents=True, exist_ok=True)
        self.y = cv2.VideoWriter(str(yol), cv2.VideoWriter_fourcc(*"mp4v"), KAYIT_FPS, (EN, BOY))
        if not self.y.isOpened():
            raise SystemExit(f"Kayıt dosyası açılamadı: {yol}")
        self.ekran, self.yazilan, self.bitis = None, 0, None
        self.is_ = threading.Thread(target=self._yaz, daemon=True)

    def ver(self, ekran):
        self.ekran = ekran
        if not self.is_.is_alive() and self.bitis is None:
            self.t0 = time.perf_counter(); self.is_.start()

    def _yaz(self):
        while True:
            simdi = time.perf_counter() if self.bitis is None else self.bitis
            if self.yazilan < (simdi - self.t0) * KAYIT_FPS:
                self.y.write(self.ekran); self.yazilan += 1
            elif self.bitis is not None:
                return
            else:
                time.sleep(0.005)

    def kapat(self):
        self.bitis = time.perf_counter()
        if self.is_.is_alive():
            self.is_.join()
        self.y.release()


def yazi(s, metin, x, y, boy=0.6, renk=(255, 255, 255)):
    cv2.putText(s, metin, (x, y), cv2.FONT_HERSHEY_SIMPLEX, boy, renk, 2 if boy >= 1 else 1, cv2.LINE_AA)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--kaynak", default="0")
    a.add_argument("--sure", type=float, default=0, help="saniye; 0 = q'ya basana kadar")
    a.add_argument("--basla", type=float, default=0, help="video dosyasında başlanacak saniye")
    a.add_argument("--aday", type=int, default=3, help="en çok kaç iniş adayı gösterilsin")
    a.add_argument("--kunye", default="", help="ekranda gösterilecek video kaynağı/lisansı (yalnızca ASCII; | iki satıra böler)")
    a.add_argument("--kaydet", help="ekranı mp4 olarak yaz")
    a.add_argument("--ekransiz", action="store_true", help="pencere açma")
    a.add_argument("--kisitla", action="store_true", help="bilgisayarda: 4 çekirdek, 4 GB bellek")
    a.add_argument("--kararlilik", type=int, default=3, help="bir yer, son bu kadar karede güvenliyse güvenli sayılır")
    a = a.parse_args()
    if a.kisitla:
        from kisitla import kisitla
        print("Kısıt açık: çekirdekler", kisitla(), "- bellek 4 GB - ekran kartı yok")
    cv2.setNumThreads(4)
    model, secici, son_maskeler = Model(), InisSecici(), deque(maxlen=max(1, a.kararlilik))
    if model.hizlandirici:
        yer = "TIDL HIZLANDIRICI"
    else:
        yer = "PC (KART DEGIL): CPU, 4 cekirdek, 4 GB" if a.kisitla else "CPU (hizlandirici yok)"
    print("Çalıştığı yer:", model.saglayici)
    model(np.zeros((BOY, EN, 3), np.uint8))  # ısınma
    kaynak = Kaynak(a.kaynak, a.basla)
    kayit = Kayit(a.kaydet) if a.kaydet else None
    if not a.ekransiz:
        cv2.namedWindow(PENCERE, cv2.WINDOW_NORMAL); cv2.resizeWindow(PENCERE, EN, BOY)

    no, t0, gecikme, anlar, kare_sayisi, noktali = 0, None, [], deque(maxlen=30), 0, 0
    onceki_renkler, gecis = None, 0
    saniyeler = {}  # saniye -> o saniyedeki karelerde bulunan aday sayıları
    son_kare = time.perf_counter()
    try:
        while True:
            no, kare = kaynak.al(no)
            if kare is None:
                if kaynak.bitti or time.perf_counter() - son_kare > 10:
                    print("Video bitti." if kaynak.tur == "KAYITLI VIDEO" else "Kameradan görüntü gelmiyor, çıkılıyor."); break
                time.sleep(0.002)
                continue
            son_kare = bas = time.perf_counter()
            t0 = t0 or bas
            x = on_isle(kare)
            m0 = time.perf_counter()
            maske = model.calistir(x)
            model_ms = (time.perf_counter() - m0) * 1e3
            # Titremeye karşı: yalnızca son karelerin hepsinde güvenli olan piksel güvenli kalır
            # Sahne aniden değiştiyse eski kareler unutulur ve yeni sahnede yeterli kare birikene kadar aday verilmez
            renkler = cv2.calcHist([cv2.resize(kare, (160, 90), interpolation=cv2.INTER_AREA)], [0, 1, 2], None, [8] * 3,
                                   [0, 256] * 3) / (160 * 90)
            if onceki_renkler is not None and np.minimum(renkler, onceki_renkler).sum() < 0.85:
                son_maskeler.clear(); secici.onceki = []; gecis += 1
            onceki_renkler = renkler
            ham = np.isin(maske, GUVENLI)
            son_maskeler.append(ham)
            maske[ham & ~(np.logical_and.reduce(son_maskeler) & (len(son_maskeler) == son_maskeler.maxlen))] = 0
            adaylar = secici.adaylar(maske, a.aday)
            gecikme.append((time.perf_counter() - bas) * 1e3)
            kare_sayisi += 1; noktali += bool(adaylar); anlar.append(bas)
            fps = (len(anlar) - 1) / (anlar[-1] - anlar[0]) if len(anlar) > 1 else 0

            s = ciz(cv2.resize(kare, (EN, BOY)) if kare.shape[:2] != (BOY, EN) else kare, maske, adaylar)
            s[:145, :660] = s[:145, :660] // 4  # yazıların altı koyu
            s[BOY - 45:, :] = s[BOY - 45:, :] // 4
            yazi(s, f"INILEBILECEK YER: {len(adaylar)}" if adaylar else "INIS NOKTASI YOK", 20, 40, 1,
                 (0, 255, 0) if adaylar else (90, 90, 255))
            gecen = bas - t0
            sure = f"{gecen:4.0f} / {a.sure:.0f} sn" if a.sure else f"{gecen:4.0f} sn"
            yazi(s, f"{yer}  |  {kaynak.tur}", 20, 75)
            yazi(s, f"{fps:4.1f} FPS  |  model {model_ms:3.0f} ms  |  toplam {gecikme[-1]:3.0f} ms  |  {sure}", 20, 102)
            yazi(s, f"Guvenli alan: %{100 * np.isin(maske, GUVENLI).mean():.0f}", 20, 129)
            yazi(s, "YESIL: guvenli (alcak bitki)", 20, BOY - 20, renk=(0, 255, 0))
            yazi(s, "SARI: yol", 330, BOY - 20, renk=(0, 220, 255))
            yazi(s, "KIRMIZI: bina, agac, arac, insan, diger", 450, BOY - 20, renk=(90, 90, 255))
            if a.kunye:
                for i, m in enumerate(a.kunye.split("|")[:2]):
                    yazi(s, m.strip(), 770, BOY - 27 + 18 * i, 0.45)
            saniyeler.setdefault(int(gecen + a.basla), []).append(len(adaylar))
            if kayit:
                kayit.ver(s)
            if not a.ekransiz:
                cv2.imshow(PENCERE, s)
                if cv2.waitKey(1) & 0xFF == ord("q") or cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
                    break
            if a.sure and gecen >= a.sure:
                break
    finally:
        kaynak.kapat()
        if kayit:
            kayit.kapat()
        cv2.destroyAllWindows() if not a.ekransiz else None
    if not gecikme:
        raise SystemExit("Hiç kare işlenmedi.")
    print(f"{kare_sayisi} kare, {gecen:.1f} sn, {kare_sayisi / max(gecen, 1e-9):.1f} FPS, gecikme ort {np.mean(gecikme):.1f} ms, "
          f"p95 {np.percentile(gecikme, 95):.1f} ms, iniş noktası bulunan kare %{100 * noktali / kare_sayisi:.0f}")
    # Adayın karelerin en az yarısında göründüğü saniyeler, aralık olarak
    var, aralik = [sn for sn, n in saniyeler.items() if np.count_nonzero(n) * 2 >= len(n)], []
    for sn in var:
        if aralik and sn == aralik[-1][1] + 1:
            aralik[-1][1] = sn
        else:
            aralik.append([sn, sn])
    print("Algılanan sahne geçişi:", gecis)
    print("İnilebilecek yer görülen saniyeler:", ", ".join(f"{b}-{s + 1}" for b, s in aralik) or "yok")


if __name__ == "__main__":
    main()
