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
    python3 src/demo.py --kaynak veri/demo --kare-hizi 0.5 --dongu --web-port 8765 --gosterme  # ekransız web paneli
    python3 src/demo.py --kaynak demo.mp4 --kaydet demo_cikti.mp4 --gosterme
"""

from __future__ import annotations

import argparse
import collections
import http.server
import json
import socketserver
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import MODEL_DIZINI, GemDenetim, bgr_oku, kare_kirp, kusur_ozeti, tam_boy_harita  # noqa: E402
from sistem import IslemCpuOlcer, islem_bellegi_mb  # noqa: E402

try:
    import cv2
except ImportError:
    sys.exit("demo.py OpenCV gerektirir (pip install opencv-python==4.10.0.84)")

GORUNTU_UZANTILARI = {".jpg", ".jpeg", ".png", ".bmp"}
PANEL = 420       # ham görüntü ve ısı haritası panellerinin boyutu
ARA = 8           # iki görüntü paneli arasındaki boşluk
ALT_BASLIK = 24   # panel alt başlık şeridi yüksekliği
YAN = 390         # bilgi paneli genişliği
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
        baslik: str = VARSAYILAN_BASLIK, ozet: dict | None = None) -> np.ndarray:
    y0_img = UST + ALT_BASLIK
    x_isi = PANEL + ARA
    x_bilgi = PANEL + ARA + PANEL
    tuval = np.full((y0_img + PANEL, x_bilgi + YAN, 3), 24, np.uint8)
    # Üst başlık ve panel etiketleri
    yazi(tuval, ascii_yap(baslik), (10, 29), 0.65, (255, 255, 255), 1)
    yazi(tuval, "HAM GORUNTU", (8, UST + 17), 0.52, (200, 210, 220), 1)
    yazi(tuval, "ANOMALI ISI HARITASI", (x_isi + 8, UST + 17), 0.52, (200, 210, 220), 1)

    # 1) Sol panel: Ham görüntü (hasarın kendisi renk kaplaması olmadan net görünür)
    kare = cv2.resize(kare_kirp(kare_bgr), (PANEL, PANEL), interpolation=cv2.INTER_AREA)
    tuval[y0_img:, :PANEL] = kare

    # 2) Orta panel: Isı haritası bindirmesi (yalnızca eşiğe yaklaşan bölgeler renklenir)
    buyuk = tam_boy_harita(harita, PANEL)
    oran = np.clip(buyuk / max(esik, 1e-6), 0, 1.5) / 1.5
    renkli = cv2.applyColorMap((oran * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alfa = (np.clip((oran - 0.35) / 0.4, 0, 1) * 0.6)[..., None]
    tuval[y0_img:, x_isi:x_isi + PANEL] = (kare * (1 - alfa) + renkli * alfa).astype(np.uint8)

    cerceve = (0, 0, 255) if anormal else (0, 200, 0)
    if anormal and ozet and ozet.get("kutu") is not None:
        kx0, ky0, kx1, ky1 = ozet["kutu"]
        pad = 4  # ham görüntüde kutu çizgisi hasarın kenarını kapatmasın
        lx0 = max(2, int(kx0 * PANEL) - pad)
        ly0 = max(2, int(ky0 * PANEL) - pad)
        lx1 = min(PANEL - 3, int(kx1 * PANEL) + pad)
        ly1 = min(PANEL - 3, int(ky1 * PANEL) + pad)
        # Ham görüntüde yalnızca ince çerçeve
        cv2.rectangle(tuval, (lx0, y0_img + ly0), (lx1, y0_img + ly1), (0, 255, 255), 2)
        # Isı haritasında çerçeve + tepe noktası artı işareti
        cv2.rectangle(tuval, (x_isi + lx0, y0_img + ly0), (x_isi + lx1, y0_img + ly1), (0, 255, 255), 2)
        tx, ty = ozet["tepe_xy"]
        cx, cy = x_isi + int(tx * PANEL), y0_img + int(ty * PANEL)
        cv2.drawMarker(tuval, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 12, 2)
    cv2.rectangle(tuval, (0, y0_img), (PANEL - 1, y0_img + PANEL - 1), cerceve, 3)
    cv2.rectangle(tuval, (x_isi, y0_img), (x_isi + PANEL - 1, y0_img + PANEL - 1), cerceve, 3)

    x = x_bilgi + 16
    y = y0_img + 42
    yazi(tuval, "ANORMAL" if anormal else "NORMAL", (x, y), 1.25, (0, 0, 255) if anormal else (0, 220, 0), 3)
    # Skor çubuğu (eşik = çubuğun ortası)
    y += 26
    genislik = YAN - 36
    dolu = int(np.clip(skor / max(2 * esik, 1e-6), 0, 1) * genislik)
    cv2.rectangle(tuval, (x, y), (x + genislik, y + 16), (70, 70, 70), -1)
    cv2.rectangle(tuval, (x, y), (x + dolu, y + 16), cerceve, -1)
    cv2.line(tuval, (x + genislik // 2, y - 4), (x + genislik // 2, y + 20), (255, 255, 255), 2)
    y += 38
    yazi(tuval, f"skor {skor:.3f}  esik {esik:.3f}", (x, y), 0.56)
    alan_str = f"Kusur alani: %{ozet['alan_yuzde']:.1f}" if (anormal and ozet) else "Kusur alani: %0.0"
    satirlar = [
        alan_str,
        f"Islenen FPS: {bilgi['fps']:.1f}" if bilgi["fps"] is not None else "Islenen FPS: -",
        f"Kapasite FPS: {1000.0 / max(bilgi['toplam_ms'], 1e-3):.0f}" if bilgi["toplam_ms"] else "Kapasite FPS: -",
        f"Gecikme model: {bilgi['model_ms']:.1f} ms",
        f"Gecikme toplam: {bilgi['toplam_ms']:.1f} ms",
        f"CPU (islem): {bilgi['cpu']:.0f} %",
        f"RAM: {bilgi['ram']:.0f} MB" if bilgi["ram"] is not None else "RAM: -",
        f"Hizlandirici: {bilgi['saglayici']}",
    ]
    for satir in satirlar:
        y += 26
        yazi(tuval, satir, (x, y), 0.52)
    if simulasyon:
        y = y0_img + PANEL - 44
        cv2.rectangle(tuval, (x - 6, y - 22), (x + genislik + 6, y + 28), (0, 140, 255), -1)
        yazi(tuval, "SIMULASYON VERISI", (x, y), 0.62, (255, 255, 255), 2)
        yazi(tuval, ascii_yap(etiket), (x, y + 20), 0.40, (255, 255, 255), 1)
    return tuval


_WEB_HTML = """<!doctype html><html lang="tr"><head><meta charset="utf-8">
<title>GemDenetim · T3-GEM-O1 Canlı Denetim</title>
<style>
body{margin:0;background:#111317;color:#eef2f6;font-family:system-ui,sans-serif;display:flex;flex-direction:column;align-items:center;padding:18px;gap:14px}
.ust{width:100%;max-width:1250px;display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #2a303c;padding-bottom:10px}
.rozet{padding:4px 10px;border-radius:999px;font-size:13px;font-weight:600;background:#1d4ed8}
img{width:100%;max-width:1250px;border-radius:10px;border:1px solid #2a303c;background:#000}
.kartlar{width:100%;max-width:1250px;display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.kart{background:#1a1f27;border:1px solid #2a303c;border-radius:8px;padding:12px}
.etiket{font-size:12px;color:#94a3b8}.deger{font-size:20px;font-weight:700;margin-top:4px}
.ok{color:#22c55e}.err{color:#ef4444}
</style></head><body>
<div class="ust"><strong>GemDenetim · T3-GEM-O1 (C7x+MMA, İnternetsiz)</strong><span class="rozet" id="sag">TIDL</span></div>
<img src="/stream" alt="Canli Akis">
<div class="kartlar">
  <div class="kart"><div class="etiket">Karar</div><div class="deger" id="karar">-</div></div>
  <div class="kart"><div class="etiket">Skor / Eşik</div><div class="deger" id="skor">-</div></div>
  <div class="kart"><div class="etiket">Model / Kapasite</div><div class="deger" id="hiz">-</div></div>
  <div class="kart"><div class="etiket">Denetlenen / Kusur</div><div class="deger" id="sayac">-</div></div>
</div>
<script>
async function guncelle(){try{const d=await (await fetch('/durum')).json();
const k=document.getElementById('karar');k.textContent=d.anormal?'ANORMAL':'NORMAL';k.className='deger '+(d.anormal?'err':'ok');
document.getElementById('skor').textContent=d.skor.toFixed(3)+' / '+d.esik.toFixed(3);
document.getElementById('hiz').textContent=d.model_ms.toFixed(1)+' ms ('+d.kapasite_fps.toFixed(1)+' FPS)';
document.getElementById('sayac').textContent=d.toplam_kare+' / '+d.kusurlu_kare+' (%'+d.kusur_orani_yuzde.toFixed(1)+')';
document.getElementById('sag').textContent=d.saglayici;}catch(e){}}
setInterval(guncelle,500);guncelle();
</script></body></html>""".encode("utf-8")


class WebYayin:
    """Ekransız T3-GEM-O1 için internetsiz MJPEG + JSON telemetri sunucusu (yalnız standart kütüphane)."""

    def __init__(self, host: str, port: int):
        self._kilit = threading.Condition()
        self._jpeg: bytes | None = None
        self._kare_no = 0
        self._durum: dict = {"anormal": False, "skor": 0.0, "esik": 0.0, "model_ms": 0.0, "kapasite_fps": 0.0,
                             "toplam_kare": 0, "kusurlu_kare": 0, "kusur_orani_yuzde": 0.0, "saglayici": "-"}
        yayin = self

        class Isleyici(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(_WEB_HTML)
                elif self.path == "/durum":
                    with yayin._kilit:
                        govde = json.dumps(yayin._durum, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(govde)
                elif self.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    son = -1
                    while True:
                        with yayin._kilit:
                            yayin._kilit.wait_for(lambda: yayin._kare_no != son, timeout=2.0)
                            if yayin._jpeg is None or yayin._kare_no == son:
                                continue
                            veri, son = yayin._jpeg, yayin._kare_no
                        try:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + veri + b"\r\n")
                        except OSError:
                            break
                else:
                    self.send_error(404)

        class Sunucu(socketserver.ThreadingMixIn, http.server.HTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._sunucu = Sunucu((host, port), Isleyici)
        self._ip = threading.Thread(target=self._sunucu.serve_forever, daemon=True)
        self._ip.start()

    def guncelle(self, tuval: np.ndarray, durum: dict) -> None:
        ok, buf = cv2.imencode(".jpg", tuval, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            return
        with self._kilit:
            self._jpeg = buf.tobytes()
            self._durum = durum
            self._kare_no += 1
            self._kilit.notify_all()

    def kapat(self) -> None:
        self._sunucu.shutdown()
        self._sunucu.server_close()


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
    ayristirici.add_argument("--gosterme", action="store_true", help="pencere açma (yalnızca kaydet / web yayını)")
    ayristirici.add_argument("--web-port", type=int, default=0,
                             help="ekransız yerel ağ / SSH port yönlendirme canlı MJPEG + JSON paneli (ör. 8765)")
    ayristirici.add_argument("--web-host", default="127.0.0.1", help="web paneli dinleme adresi")
    ayristirici.add_argument("--tam-ekran", action="store_true")
    a = ayristirici.parse_args()

    model = GemDenetim(a.model_dizini, mod=a.mod)
    kaynak = Kaynak(a.kaynak, a.kare_hizi, a.dongu)
    web = WebYayin(a.web_host, a.web_port) if a.web_port > 0 else None
    print(f"Sağlayıcı: {model.saglayici} | kaynak: {a.kaynak} ({kaynak.fps:.1f} FPS) | "
          f"{'SIMÜLASYON' if kaynak.simulasyon else 'CANLI'}"
          + (f" | Web: http://{a.web_host}:{a.web_port}" if web else ""), flush=True)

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
    toplam_kare, kusurlu_kare = 0, 0

    try:
        while True:
            kare = kaynak.oku()
            if kare is None:
                break
            skor, harita, sure = model.skorla(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
            toplam_kare += 1
            son_skorlar.append(skor)
            son_sureler.append(sure)
            karar_skoru = float(np.median(son_skorlar))
            anormal = model.karar(karar_skoru)
            if anormal:
                kusurlu_kare += 1
            ozet = kusur_ozeti(harita, model.esik)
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
            tuval = ciz(kare, harita, karar_skoru, model.esik, anormal, bilgi, kaynak.simulasyon,
                        a.etiket, a.baslik, ozet=ozet)
            if web is not None:
                web.guncelle(tuval, {
                    "anormal": anormal, "skor": round(karar_skoru, 4), "esik": round(model.esik, 4),
                    "kusur_alan_yuzde": ozet["alan_yuzde"], "kusur_kutu": ozet["kutu"],
                    "kusur_merkez": ozet["tepe_xy"], "model_ms": round(sure["model"], 2),
                    "toplam_ms": round(sure["toplam"], 2), "kapasite_fps": round(1000.0 / max(sure["toplam"], 1e-3), 2),
                    "saglayici": model.saglayici, "toplam_kare": toplam_kare, "kusurlu_kare": kusurlu_kare,
                    "kusur_orani_yuzde": round(100.0 * kusurlu_kare / max(toplam_kare, 1), 2),
                })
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
    except KeyboardInterrupt:
        pass
    if web is not None:
        web.kapat()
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
