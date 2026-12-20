#!/usr/bin/env python3
"""Çatlak Radarı - canlı uygulama (demo videosunda çalışan kod).

Logitech C920 (ya da C270) kameradan (USB, 1280x720) görüntü alır, çatlakları hızlandırıcıda (TIDL) bölütler,
çatlakları kırmızıyla boyar, her çatlağın uzunluğunu ve en büyük genişliğini yazar,
FPS ve çıkarım süresini gösterir.

Çalıştırma (kartta, takım klasöründen; TIDL root yetkisi ister):
    sudo bash -c "source /opt/t3-edgeai-env && python3 src/canli.py"
Seçenekler:
    --kaynak 0                 kamera numarası ya da /dev/videoX (varsayılan: ilk USB kamera)
    --kaynak uvc               çekirdek sürücüsü yoksa kamerayı libuvc ile oku (otomatik de seçilir)
    --odak 30                  (uvc) otomatik odağı kapat, sabit odak değeri ver
    --kaynak klasor/           klasördeki görüntüleri sırayla işler (kamerasız deneme)
    --kaynak video.mp4         video dosyası
    --cikis ekran|kms|yok      ekran: pencere (masaüstü varsa), kms: doğrudan HDMI, yok: göstermez
    --kayit cikti.mp4          işlenmiş görüntüyü dosyaya da kaydeder
    --mm-per-px 0.35           1 pikselin mm karşılığı (çalışma mesafesinde ölçülür); verilmezse px yazılır
    --sure 60                  bu kadar saniye sonra kapanır (0 = sınırsız)
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ortak  # noqa: E402
from ortak import catlak_olc, onisleme, oturum_ac, tahmin_al  # noqa: E402

KIRMIZI, SARI, BEYAZ, SIYAH, YESIL = (0, 0, 255), (0, 220, 255), (255, 255, 255), (0, 0, 0), (60, 200, 60)


UVC_YARDIMCI = Path(__file__).resolve().parent.parent / "uvc" / "uvc_mjpeg"


class UvcKaynak:
    """Çekirdek sürücüsü olmadan (libuvc) USB kameradan MJPEG okur. Arka planda hep EN SON kareyi tutar,
    böylece model kameradan yavaş olsa bile gecikme birikmez."""
    def __init__(self, w: int, h: int, fps: int = 30, odak: int = -1):
        import subprocess, threading
        if not UVC_YARDIMCI.exists():
            sys.exit(f"HATA: {UVC_YARDIMCI} yok. Önce derleyin: gcc -O2 -o uvc/uvc_mjpeg uvc/uvc_mjpeg.c -luvc")
        self.p = subprocess.Popen([str(UVC_YARDIMCI), str(w), str(h), str(fps), str(odak)],
                                  stdout=subprocess.PIPE, bufsize=0)
        self.son, self.sayac, self.kilit, self.bitti = None, 0, threading.Lock(), False
        self.olay = threading.Event()
        threading.Thread(target=self._oku, daemon=True).start()

    def _tam_oku(self, n: int):
        b = bytearray()
        while len(b) < n:
            parca = self.p.stdout.read(n - len(b))
            if not parca:
                return None
            b += parca
        return bytes(b)

    def _oku(self):
        while True:
            u = self._tam_oku(4)
            if u is None:
                break
            veri = self._tam_oku(int.from_bytes(u, "little"))
            if veri is None:
                break
            with self.kilit:
                self.son, self.sayac = veri, self.sayac + 1
            self.olay.set()
        self.bitti = True
        self.olay.set()

    def oku(self):
        if not self.olay.wait(timeout=5.0):
            print("UYARI: kameradan 5 sn kare gelmedi")
            return None
        with self.kilit:
            veri = self.son
            self.olay.clear()
        if veri is None:
            return None
        return cv2.imdecode(np.frombuffer(veri, np.uint8), cv2.IMREAD_COLOR)

    def kapat(self):
        try:
            self.p.terminate(); self.p.wait(timeout=3)
        except Exception:
            self.p.kill()


def kamera_bul() -> str:
    """USB (UVC) kamerayı bulur: Logitech C920/C270 gibi. Kartın kendi video aygıtları
    (VPU kodlayıcı, CSI yakalama) atlanır; her UVC kameranın yalnızca görüntü düğümü (index 0) seçilir."""
    adaylar = []
    for yol in sorted(glob.glob("/sys/class/video4linux/video*"), key=lambda p: int(p.rsplit("video", 1)[1])):
        p = Path(yol)
        try:
            surucu = (p / "device" / "driver").resolve().name
        except OSError:
            surucu = ""
        indeks = (p / "index").read_text().strip() if (p / "index").exists() else "0"
        ad = (p / "name").read_text().strip() if (p / "name").exists() else ""
        if surucu == "uvcvideo" and indeks == "0":
            print(f"Kamera bulundu: /dev/{p.name} ({ad})")
            return "/dev/" + p.name
        adaylar.append((p.name, ad, surucu))
    if UVC_YARDIMCI.exists():
        print("Bilgi: çekirdekte USB kamera sürücüsü (uvcvideo) yok; kamera libuvc ile doğrudan okunacak.")
        return "uvc"
    print("UYARI: USB kamera bulunamadı. Video aygıtları:", adaylar)
    return "0"


def kamera_sabit_fps(aygit: str):
    """Logitech C920/C270 loş ışıkta pozlamayı uzatmak için kare hızını 30'dan 15'e kadar düşürür
    (video kasması). Otomatik pozlama açık kalır ama kare hızını düşürmesine izin verilmez."""
    import subprocess
    for kontrol in ("exposure_dynamic_framerate=0", "exposure_auto_priority=0"):
        try:
            r = subprocess.run(["v4l2-ctl", "-d", aygit, "-c", kontrol], capture_output=True, text=True, timeout=3)
            if r.returncode == 0:
                print(f"Kamera: sabit 30 FPS ({kontrol})")
                return
        except Exception:
            pass
    print("Bilgi: kameranın dinamik kare hızı kapatılamadı (v4l2-ctl yok ya da kontrol desteklenmiyor)")


class Kaynak:
    def __init__(self, kaynak: str, w: int, h: int):
        self.dosyalar, self.i = None, 0
        if os.path.isdir(kaynak):
            self.dosyalar = sorted(f for f in glob.glob(os.path.join(kaynak, "*"))
                                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
            if not self.dosyalar:
                sys.exit(f"HATA: {kaynak} içinde görüntü yok")
            return
        if kaynak.isdigit() or kaynak.startswith("/dev/video"):
            self.cap = cv2.VideoCapture(int(kaynak) if kaynak.isdigit() else kaynak, cv2.CAP_V4L2)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # C920/C270: 720p30 yalnız MJPG'de
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            kamera_sabit_fps(kaynak if kaynak.startswith("/dev/") else f"/dev/video{kaynak}")
        else:
            self.cap = cv2.VideoCapture(kaynak)
        if not self.cap.isOpened():
            sys.exit(f"HATA: kaynak açılamadı: {kaynak}")
        print(f"Kaynak: {kaynak} | {int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
              f"{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ {self.cap.get(cv2.CAP_PROP_FPS):.0f}")
        # Kamera okuma + MJPEG çözme ayrı iş parçacığında: model çalışırken bir sonraki kare hazırlanır
        import threading
        self.son, self.bitti, self.kilit, self.olay = None, False, threading.Lock(), threading.Event()
        self.is_parcacigi = threading.Thread(target=self._oku_dongu, daemon=True)
        self.is_parcacigi.start()

    def kapat(self):
        self.dur = True
        if hasattr(self, "is_parcacigi"):
            self.is_parcacigi.join(timeout=2)
        if hasattr(self, "cap"):
            self.cap.release()

    def _oku_dongu(self):
        while not getattr(self, "dur", False):
            ok, kare = self.cap.read()
            if not ok:
                break
            with self.kilit:
                self.son = kare
            self.olay.set()
        self.bitti = True
        self.olay.set()

    def oku(self):
        if self.dosyalar is not None:
            f = self.dosyalar[self.i % len(self.dosyalar)]
            self.i += 1
            return cv2.imread(f, cv2.IMREAD_COLOR)
        if self.bitti and self.son is None:
            return None
        if not self.olay.wait(timeout=5.0):
            print("UYARI: kameradan 5 sn kare gelmedi")
            return None
        with self.kilit:
            kare, self.son = self.son, None
            self.olay.clear()
        return kare


class Olcucu:
    """Çatlak uzunluk/genişlik ölçümünü arka planda yapar; ana döngü beklemez, en son sonucu kullanır.
    (Ölçüm kartın ARM çekirdeğinde 30-200 ms sürüyor; modeli ve görüntüyü yavaşlatmasın.)"""
    def __init__(self, mm, en_az):
        import threading
        self.mm, self.en_az = mm, en_az
        self.sonuc, self.ms, self.bekleyen = [], 0.0, None
        self.kosul = threading.Condition()
        threading.Thread(target=self._dongu, daemon=True).start()

    def gonder(self, maske):
        with self.kosul:
            self.bekleyen = maske
            self.kosul.notify()

    def _dongu(self):
        while True:
            with self.kosul:
                while self.bekleyen is None:
                    self.kosul.wait()
                m, self.bekleyen = self.bekleyen, None
            t = time.perf_counter()
            r = catlak_olc(m, self.mm, self.en_az)
            self.sonuc, self.ms = r, (time.perf_counter() - t) * 1000
            time.sleep(max(0.0, 0.4 - (time.perf_counter() - t)))   # en fazla ~2,5 ölçüm/sn: CPU'yu görüntüye bırak


def cikis_ac(tur: str, w: int, h: int):
    if tur == "kms":
        boru = (f"appsrc ! videoconvert ! video/x-raw,format=BGRx,width={w},height={h} ! "
                "kmssink driver-name=tidss sync=false")
        vw = cv2.VideoWriter(boru, cv2.CAP_GSTREAMER, 0, 30.0, (w, h))
        if not vw.isOpened():
            print("UYARI: kmssink açılamadı (OpenCV GStreamer desteği ya da HDMI yok); ekran çıkışı kapatıldı.")
            return None
        return vw
    return tur


_KIRMIZI_KATMAN = None


def ciz(kare: np.ndarray, maske: np.ndarray, parcalar, fps: float, cikarim_ms: float, tur: str, mm_per_px):
    H, W = kare.shape[:2]
    sx, sy = W / ortak.GIRIS_W, H / ortak.GIRIS_H
    piksel = cv2.countNonZero(maske)
    if piksel:
        # Hızlı boyama: tam kare kırmızı katmanla bir kez karıştır, yalnızca çatlak piksellerine kopyala (C içinde)
        global _KIRMIZI_KATMAN
        if _KIRMIZI_KATMAN is None or _KIRMIZI_KATMAN.shape != kare.shape:
            _KIRMIZI_KATMAN = np.full_like(kare, KIRMIZI)
        m = cv2.resize(maske, (W, H), interpolation=cv2.INTER_NEAREST)
        karisim = cv2.addWeighted(kare, 0.45, _KIRMIZI_KATMAN, 0.55, 0)
        cv2.copyTo(karisim, m, kare)
        kont, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)   # model çözünürlüğünde
        kont = [(c * np.array([sx, sy])).astype(np.int32) for c in kont]
        cv2.drawContours(kare, kont, -1, SARI, 1)
    for j, p in enumerate(parcalar[:5]):
        x, y, w, h = p["kutu"]
        x0, y0 = int(x * sx), int(y * sy)
        cv2.rectangle(kare, (x0, y0), (int((x + w) * sx), int((y + h) * sy)), SARI, 2)
        if mm_per_px:
            yazi = f"#{j + 1} L={p['uzunluk_mm'] / 10:.1f} cm  W={p['max_genislik_mm']:.1f} mm"
        else:
            yazi = f"#{j + 1} L={p['uzunluk_px']:.0f} px  W={p['max_genislik_px']:.1f} px"
        (tw, th), _ = cv2.getTextSize(yazi, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(y0 - 6, th + 4)
        cv2.rectangle(kare, (x0, ty - th - 4), (x0 + tw + 6, ty + 4), SIYAH, -1)
        cv2.putText(kare, yazi, (x0 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, SARI, 2, cv2.LINE_AA)
    # Üst bilgi şeridi
    oran = 100.0 * piksel / maske.size
    durum = f"CATLAK: {len(parcalar)} parca  (%{oran:.1f} alan)" if parcalar else "CATLAK YOK"
    cv2.rectangle(kare, (0, 0), (W, 40), SIYAH, -1)
    cv2.putText(kare, f"Catlak Radari | T3-GEM-O1 {'C7x/MMA (TIDL)' if tur == 'TIDL' else 'CPU'}",
                (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, BEYAZ, 2, cv2.LINE_AA)
    cv2.putText(kare, f"{fps:5.1f} FPS | cikarim {cikarim_ms:4.1f} ms", (W - 300, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, YESIL, 2, cv2.LINE_AA)
    cv2.rectangle(kare, (0, H - 36), (W, H), SIYAH, -1)
    cv2.putText(kare, durum, (10, H - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.75, KIRMIZI if parcalar else YESIL, 2, cv2.LINE_AA)
    return kare


def main() -> int:
    kok = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="Çatlak Radarı canlı uygulama")
    p.add_argument("--kaynak", default="")
    p.add_argument("--model", default=str(kok / "model" / "model.onnx"))
    p.add_argument("--artifacts", default=str(kok / "model" / "artifacts"))
    p.add_argument("--genislik", type=int, default=864, help="Kamera genişliği (C920: 864x480 hızlı, 1280x720 daha net)")
    p.add_argument("--yukseklik", type=int, default=480)
    p.add_argument("--cikis", choices=["ekran", "kms", "yok"], default="ekran")
    p.add_argument("--kayit", default="")
    p.add_argument("--mm-per-px", type=float, default=None, help="Kamera karesindeki 1 pikselin mm karşılığı")
    p.add_argument("--en-az-uzunluk", type=int, default=25, help="Bundan kısa (model pikseli) parçalar gösterilmez")
    p.add_argument("--cekirdek", type=int, default=None)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--sure", type=float, default=0)
    p.add_argument("--sessiz", action="store_true", help="Terminale süre dökümü yazma (demo çekimi için)")
    p.add_argument("--esik", type=float, default=0.0,
                   help="Çatlak kararı için skor farkı eşiği (0 = model kararı; 1-3 arası yanlış alarmı azaltır)")
    p.add_argument("--min-alan", type=int, default=0, help="Bundan küçük (model pikseli) lekeler gösterilmez, ör. 40")
    p.add_argument("--odak", type=int, default=-1, help="libuvc kamerada sabit odak (0-250); -1 = otomatik odak")
    a = p.parse_args()

    if a.cikis == "ekran" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("Bilgi: masaüstü oturumu yok; çıktı doğrudan HDMI'ye (kms) veriliyor.")
        a.cikis = "kms"

    oturum, giris, tur = oturum_ac(a.model, a.artifacts, a.cekirdek, a.cpu)
    k = a.kaynak or kamera_bul()
    kaynak = UvcKaynak(a.genislik, a.yukseklik, 30, a.odak) if k == "uvc" else Kaynak(k, a.genislik, a.yukseklik)
    gosterici = None
    kayitci = None
    # mm/px kamera karesinde verilir; ölçüm model çözünürlüğünde yapıldığı için dönüştürülür
    mm_model = a.mm_per_px * (a.genislik / ortak.GIRIS_W) if a.mm_per_px else None

    olcucu = Olcucu(mm_model, a.en_az_uzunluk)
    import threading
    # Boru hattı: [kamera iş parçacığı] → [model iş parçacığı: ön işleme + C7x + maske] → [ana iş parçacığı: çizim + ekran]
    # Üç aşama aynı anda farklı ARM çekirdeklerinde çalışır; FPS en yavaş aşamaya göre belirlenir.
    durum = {"son": None, "sayac": 0, "bitti": False, "dur": False}
    kilit, olay = threading.Lock(), threading.Event()

    def model_dongusu():
        while not durum["dur"]:
            kare = kaynak.oku()
            if kare is None:
                break
            if kare.shape[1] != a.genislik or kare.shape[0] != a.yukseklik:
                kare = cv2.resize(kare, (a.genislik, a.yukseklik), interpolation=cv2.INTER_LINEAR)
            tk = time.perf_counter()
            x = onisleme(kare, hizli=True)
            t0 = time.perf_counter()
            y = oturum.run(None, {giris: x})[0]
            t1 = time.perf_counter()
            maske = tahmin_al(y, a.esik, a.min_alan)
            t2 = time.perf_counter()
            olcucu.gonder(maske)
            with kilit:
                durum["son"] = (kare, maske, (t0 - tk) * 1000, (t1 - t0) * 1000, (t2 - t1) * 1000)
                durum["sayac"] += 1
            olay.set()
        durum["bitti"] = True
        olay.set()

    is_m = threading.Thread(target=model_dongusu, daemon=True)
    is_m.start()
    fps, t_onceki, baslangic, n = 0.0, time.perf_counter(), time.perf_counter(), 0
    son_sayac, model_fps, t_mfps = 0, 0.0, time.perf_counter()
    kare_zamanlari = []
    print(f"Çalıştırıcı: {tur}. Çıkmak için: pencerede 'q' ya da terminalde Ctrl+C")
    try:
        while True:
            if not olay.wait(timeout=10.0):
                print("UYARI: 10 sn yeni kare gelmedi")
                break
            with kilit:
                veri, durum["son"] = durum["son"], None
                sayac = durum["sayac"]
                olay.clear()
            if veri is None:
                if durum["bitti"]:
                    print("Kaynak bitti.")
                    break
                continue
            kare, maske, on_ms, cikarim_ms, son_ms = veri
            parcalar, olcum_ms = olcucu.sonuc, olcucu.ms

            simdi = time.perf_counter()
            anlik = 1.0 / max(simdi - t_onceki, 1e-6)
            t_onceki = simdi
            # Ekranda gösterilen FPS: son 1 saniyede gerçekten çizilen kare sayısı (dalgalanmayan, dürüst ortalama)
            kare_zamanlari.append(simdi)
            while kare_zamanlari and simdi - kare_zamanlari[0] > 1.0:
                kare_zamanlari.pop(0)
            fps = (len(kare_zamanlari) - 1) / max(kare_zamanlari[-1] - kare_zamanlari[0], 1e-6) if len(kare_zamanlari) > 1 else 0.0
            if simdi - t_mfps >= 1.0:
                model_fps, son_sayac, t_mfps = (sayac - son_sayac) / (simdi - t_mfps), sayac, simdi
            n += 1
            tc = time.perf_counter()
            cizim = ciz(kare, maske, parcalar, fps, cikarim_ms, tur, a.mm_per_px)
            ciz_ms = (time.perf_counter() - tc) * 1000

            tg = time.perf_counter()
            if a.kayit:
                if kayitci is None:
                    kayitci = cv2.VideoWriter(a.kayit, cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (a.genislik, a.yukseklik))
                kayitci.write(cizim)
            if a.cikis == "ekran":
                cv2.imshow("Catlak Radari", cizim)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            elif a.cikis == "kms":
                if gosterici is None:
                    gosterici = cikis_ac("kms", a.genislik, a.yukseklik)
                    if gosterici is None:
                        a.cikis = "yok"
                if gosterici is not None:
                    gosterici.write(cizim)
            gos_ms = (time.perf_counter() - tg) * 1000
            if not a.sessiz and n % 60 == 0:      # terminale sık yazmak kartın CPU'sunu yorar
                print(f"{n} kare | ekran {fps:.1f} FPS | model {model_fps:.1f} FPS | ön işleme {on_ms:.0f} | "
                      f"çıkarım {cikarim_ms:.1f} | maske {son_ms:.0f} | çizim {ciz_ms:.0f} | gösterim {gos_ms:.0f} | "
                      f"ölçüm {olcum_ms:.0f} ms | {len(parcalar)} çatlak")
            if a.sure and simdi - baslangic > a.sure:
                break
    except KeyboardInterrupt:
        pass
    finally:
        durum["dur"] = True
        is_m.join(timeout=3)
        if kayitci is not None:
            kayitci.release()
        if hasattr(kaynak, "kapat"):
            kaynak.kapat()
        if gosterici is not None:
            gosterici.release()
        if a.cikis == "ekran":
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
    print(f"Toplam {n} kare, ortalama {n / max(time.perf_counter() - baslangic, 1e-6):.1f} FPS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
