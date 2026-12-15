"""Gerçek zamanlı kumaş denetimi demosu (kartta çalışır, OpenCV gerektirir).

Kaynak olarak video dosyası, kamera ya da görüntü klasörü alır. Video dosyası, uzaktan erişimli kartta
fiziksel kamera bağlanamadığı için "simüle kamera" olarak kullanılır: kareler videonun kendi hızında
(gerçek zamanlı) okunur; model yetişemezse kareler atlanır, video hızlandırılmaz ya da yavaşlatılmaz.

Ekranda: incelenen kare + kusur ısı haritası, NORMAL/ANORMAL kararı, skor çubuğu, FPS, gecikme,
CPU ve RAM kullanımı, hızlandırıcı bilgisi ve (video kaynağında) SIMÜLASYON VERİSİ etiketi.

Örnekler:
    sudo su; source /opt/t3-edgeai-env
    python3 src/demo.py --kaynak demo.mp4                 # simüle kamera (video dosyası)
    python3 src/demo.py --kaynak /dev/video2              # gerçek USB kamera
    python3 src/demo.py --kaynak veri/demo --kare-hizi 0.5 --dongu  # görüntü klasörü (MVTec test görüntüleri)
    python3 src/demo.py --kaynak demo.mp4 --kaydet demo_cikti.mp4 --gosterme
"""

from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import MODEL_DIZINI, GemDenetim, bgr_oku, kare_kirp, tam_boy_harita  # noqa: E402
from sistem import IslemCpuOlcer, islem_bellegi_mb  # noqa: E402

try:
    import cv2
except ImportError:
    sys.exit("demo.py OpenCV gerektirir (pip install opencv-python==4.10.0.84)")

GORUNTU_UZANTILARI = {".jpg", ".jpeg", ".png", ".bmp"}
PANEL = 480       # incelenen karenin ekrandaki boyutu
YAN = 380         # bilgi paneli genişliği
UST = 44          # başlık çubuğu yüksekliği
ASCII_IPUCU = ("\nOpenCV, Windows'ta Türkçe karakterli (ş, İ, ı …) yollardaki videoları açamaz; dosyayı "
               "C:\\gemdenetim\\ gibi ASCII bir klasöre koyun. (Kartta/Linux'ta bu sorun yoktur.)")


class Kaynak:
    """Video / kamera / klasör kaynağını gerçek zamanlı kare akışına çevirir."""

    def __init__(self, kaynak: str, kare_hizi: float | None, dongu: bool):
        self.dongu = dongu
        yol = Path(kaynak)
        self.klasor = sorted(p for p in yol.glob("*") if p.suffix.lower() in GORUNTU_UZANTILARI) if yol.is_dir() else None
        self.simulasyon = self.klasor is not None or yol.is_file()
        if self.klasor is not None:
            if not self.klasor:
                raise SystemExit(f"{kaynak} içinde görüntü yok")
            self.fps = kare_hizi or 2.0
        else:
            hedef = int(kaynak) if kaynak.isdigit() else kaynak
            self.yakala = cv2.VideoCapture(hedef)
            if not self.yakala.isOpened():
                raise SystemExit(f"kaynak açılamadı: {kaynak}" + ASCII_IPUCU * (not kaynak.isascii()))
            self.fps = kare_hizi or self.yakala.get(cv2.CAP_PROP_FPS) or 30.0
        self.baslangic = time.perf_counter()
        self.okunan = 0

    def oku(self) -> np.ndarray | None:
        """Şu anki zamana karşılık gelen kareyi BGR olarak döndürür (geride kalınmışsa kare atlar)."""
        if self.klasor is not None:
            # Klasörde her görüntü ayrı bir örnek: hiçbiri atlanmaz, yalnızca sıra hızına göre beklenir
            if self.okunan >= len(self.klasor) and not self.dongu:
                return None
            gecikme = self.baslangic + self.okunan / self.fps - time.perf_counter()
            if gecikme > 0:
                time.sleep(gecikme)
            elif gecikme < -1.0 / self.fps:  # geride kalındıysa zamanlamayı yeniden kur
                self.baslangic = time.perf_counter() - self.okunan / self.fps
            yol = self.klasor[self.okunan % len(self.klasor)]
            self.okunan += 1
            kare = bgr_oku(yol)
            if kare is None:
                raise SystemExit(f"görüntü okunamadı: {yol}")
            return kare
        hedef_kare = int((time.perf_counter() - self.baslangic) * self.fps)
        if not self.simulasyon:  # canlı kamera zaten gerçek zamanlı
            tamam, kare = self.yakala.read()
            return kare if tamam else None
        while self.okunan < hedef_kare:  # geride kalındıysa kareleri atla
            if not self.yakala.grab():
                return self._basa_sar()
            self.okunan += 1
        while int((time.perf_counter() - self.baslangic) * self.fps) < self.okunan:
            time.sleep(0.002)
        tamam, kare = self.yakala.read()
        self.okunan += 1
        return kare if tamam else self._basa_sar()

    def _basa_sar(self) -> np.ndarray | None:
        if not self.dongu:
            return None
        self.yakala.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.baslangic, self.okunan = time.perf_counter(), 0
        tamam, kare = self.yakala.read()
        return kare if tamam else None


VARSAYILAN_BASLIK = "GemDenetim - tekstil yuzey kusur tespiti | T3-GEM-O1"
VARSAYILAN_ETIKET = "MVTec AD carpet test goruntuleri (egitimde yok)"
_TR = str.maketrans("çğıöşüÇĞİÖŞÜâÂ", "cgiosuCGIOSUaA")


def ascii_yap(metin: str) -> str:
    """OpenCV yazı tipi yalnızca ASCII çizer; Türkçe harfleri en yakın karşılığına çevirir."""
    return metin.translate(_TR).encode("ascii", "replace").decode("ascii")


def yazi(tuval, metin, xy, olcek=0.6, renk=(255, 255, 255), kalinlik=1):
    # Tüm yazılar koyu panelde; gölge çizilmez (OpenCV 5'te kalın gölge yazıdan taşıyor)
    cv2.putText(tuval, metin, xy, cv2.FONT_HERSHEY_SIMPLEX, olcek, renk, kalinlik, cv2.LINE_AA)


def ciz(kare_bgr, harita, skor, esik, anormal, bilgi: dict, simulasyon: bool, etiket: str = VARSAYILAN_ETIKET,
        baslik: str = VARSAYILAN_BASLIK) -> np.ndarray:
    tuval = np.full((UST + PANEL, PANEL + YAN, 3), 24, np.uint8)
    # Başlık
    yazi(tuval, ascii_yap(baslik), (10, 29), 0.65, (255, 255, 255), 1)
    # İncelenen kare + ısı haritası (yalnızca eşiğe yaklaşan bölgeler renklenir)
    kare = cv2.resize(kare_kirp(kare_bgr), (PANEL, PANEL), interpolation=cv2.INTER_AREA)
    buyuk = tam_boy_harita(harita, PANEL)
    oran = np.clip(buyuk / max(esik, 1e-6), 0, 1.5) / 1.5
    renkli = cv2.applyColorMap((oran * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alfa = (np.clip((oran - 0.35) / 0.4, 0, 1) * 0.6)[..., None]
    tuval[UST:, :PANEL] = (kare * (1 - alfa) + renkli * alfa).astype(np.uint8)
    cv2.rectangle(tuval, (0, UST), (PANEL - 1, UST + PANEL - 1), (0, 0, 255) if anormal else (0, 200, 0), 4)

    x = PANEL + 16
    y = UST + 50
    yazi(tuval, "ANORMAL" if anormal else "NORMAL", (x, y), 1.3, (0, 0, 255) if anormal else (0, 220, 0), 3)
    # Skor çubuğu (eşik = çubuğun ortası)
    y += 30
    genislik = YAN - 40
    dolu = int(np.clip(skor / max(2 * esik, 1e-6), 0, 1) * genislik)
    cv2.rectangle(tuval, (x, y), (x + genislik, y + 16), (70, 70, 70), -1)
    cv2.rectangle(tuval, (x, y), (x + dolu, y + 16), (0, 0, 255) if anormal else (0, 200, 0), -1)
    cv2.line(tuval, (x + genislik // 2, y - 4), (x + genislik // 2, y + 20), (255, 255, 255), 2)
    y += 40
    yazi(tuval, f"skor {skor:.3f}  esik {esik:.3f}", (x, y))
    satirlar = [
        f"Islenen FPS: {bilgi['fps']:.1f}" if bilgi["fps"] is not None else "Islenen FPS: -",
        f"Kapasite FPS: {1000.0 / max(bilgi['toplam_ms'], 1e-3):.0f}" if bilgi["toplam_ms"] else "Kapasite FPS: -",
        f"Gecikme model: {bilgi['model_ms']:.1f} ms",
        f"Gecikme toplam: {bilgi['toplam_ms']:.1f} ms",
        f"CPU (islem): {bilgi['cpu']:.0f} %",
        f"RAM: {bilgi['ram']:.0f} MB" if bilgi["ram"] is not None else "RAM: -",
        f"Hizlandirici: {bilgi['saglayici']}",
    ]
    for satir in satirlar:
        y += 30
        yazi(tuval, satir, (x, y))
    if simulasyon:
        y = UST + PANEL - 46
        cv2.rectangle(tuval, (x - 6, y - 22), (x + genislik + 6, y + 30), (0, 140, 255), -1)
        yazi(tuval, "SIMULASYON VERISI", (x, y), 0.65, (255, 255, 255), 2)
        yazi(tuval, ascii_yap(etiket), (x, y + 22), 0.45, (255, 255, 255), 1)
    return tuval


def main() -> int:
    ayristirici = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ayristirici.add_argument("--kaynak", required=True, help="video dosyası, kamera (/dev/videoN ya da sayı) ya da klasör")
    ayristirici.add_argument("--model-dizini", type=Path, default=MODEL_DIZINI)
    ayristirici.add_argument("--mod", choices=("tidl", "cpu"), default="tidl")
    ayristirici.add_argument("--kare-hizi", type=float, help="kaynak kare hızını zorla (klasörde varsayılan 2)")
    ayristirici.add_argument("--yumusatma", type=int,
                             help="karar için son N skorun medyanı (varsayılan: video/kamera 3, klasör 1)")
    ayristirici.add_argument("--etiket", default=VARSAYILAN_ETIKET, help="simülasyon kutusundaki açıklama satırı")
    ayristirici.add_argument("--baslik", default=VARSAYILAN_BASLIK, help="pencerenin üst başlığı")
    ayristirici.add_argument("--dongu", action="store_true", help="kaynak bitince başa sar")
    ayristirici.add_argument("--kaydet", type=Path, help="çıktıyı video olarak kaydet (.mp4)")
    ayristirici.add_argument("--gosterme", action="store_true", help="pencere açma (yalnızca kaydet)")
    ayristirici.add_argument("--tam-ekran", action="store_true")
    a = ayristirici.parse_args()

    model = GemDenetim(a.model_dizini, mod=a.mod)
    kaynak = Kaynak(a.kaynak, a.kare_hizi, a.dongu)
    print(f"Sağlayıcı: {model.saglayici} | kaynak: {a.kaynak} ({kaynak.fps:.1f} FPS) | "
          f"{'SIMÜLASYON' if kaynak.simulasyon else 'CANLI'}", flush=True)

    pencere = "GemDenetim"
    if not a.gosterme:
        cv2.namedWindow(pencere, cv2.WINDOW_NORMAL)
        if a.tam_ekran:
            cv2.setWindowProperty(pencere, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    yazici = None
    # Klasördeki her görüntü ayrı bir örnek: skorları birbirine karıştırmamak için yumuşatma yok
    yumusatma = a.yumusatma if a.yumusatma is not None else (1 if kaynak.klasor is not None else 3)
    son_skorlar = collections.deque(maxlen=max(1, yumusatma))
    son_sureler = collections.deque(maxlen=30)
    cpu = IslemCpuOlcer()
    bilgi = {"fps": None, "model_ms": 0.0, "toplam_ms": 0.0, "cpu": 0.0, "ram": None, "saglayici": model.saglayici}
    onceki, sayac = time.perf_counter(), 0
    toplam_kare = 0

    while True:
        kare = kaynak.oku()
        if kare is None:
            break
        skor, harita, sure = model.skorla(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
        toplam_kare += 1
        son_skorlar.append(skor)
        son_sureler.append(sure)
        karar_skoru = float(np.median(son_skorlar))
        sayac += 1
        simdi = time.perf_counter()
        if len(son_sureler) == 1:  # ilk kareden itibaren anlamlı değer göster
            bilgi.update(model_ms=sure["model"], toplam_ms=sure["toplam"])
        if simdi - onceki >= 1.0:  # ekrandaki ölçümler saniyede bir güncellenir
            bilgi.update(fps=sayac / (simdi - onceki), cpu=cpu.yuzde(), ram=islem_bellegi_mb()["rss_mb"],
                         model_ms=float(np.mean([s["model"] for s in son_sureler])),
                         toplam_ms=float(np.mean([s["toplam"] for s in son_sureler])))
            cpu.sifirla()
            onceki, sayac = simdi, 0
        tuval = ciz(kare, harita, karar_skoru, model.esik, model.karar(karar_skoru), bilgi, kaynak.simulasyon,
                    a.etiket, a.baslik)
        if a.kaydet:
            if yazici is None:
                yazici = cv2.VideoWriter(str(a.kaydet), cv2.VideoWriter_fourcc(*"mp4v"), kaynak.fps,
                                         (tuval.shape[1], tuval.shape[0]))
                if not yazici.isOpened():
                    raise SystemExit(f"video yazılamadı: {a.kaydet}" + ASCII_IPUCU * (not str(a.kaydet).isascii()))
            yazici.write(tuval)
        if not a.gosterme:
            cv2.imshow(pencere, tuval)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    if yazici is not None:
        yazici.release()
    if toplam_kare == 0:
        print("UYARI: kaynaktan hiç kare okunamadı", file=sys.stderr)
    else:
        print(f"Bitti: {toplam_kare} kare işlendi")
    if not a.gosterme:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
