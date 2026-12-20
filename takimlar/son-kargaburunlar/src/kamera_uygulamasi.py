"""Canlı saat okuma: karta takılı USB kameradan görüntü alır, saati hızlandırıcıda (TIDL) okur.

  sudo bash -c "source /opt/t3-edgeai-env; python3 src/kamera_uygulamasi.py [--kamera /dev/video0] [--port 8080]"

Kamera, ön işleme, model ve çizim tamamen kartta çalışır; bilgisayar gerekmez. Kart açılışında kendiliğinden
başlatmak için: kamera-servisi/kur.sh. Sonuç şuralardan izlenir:
  - tarayıcı: aynı ağdaki herhangi bir cihazdan http://<kart-ip>:8080 → üzerine ibreler çizilmiş canlı görüntü;
    http://<kart-ip>:8080/gecmis → bu ve önceki çalışmaların okuma kayıtları ve ara görüntüleri;
  - /durum: son okuma (JSON);
  - kayıt klasörü (--kayit, varsayılan ~/saat-kayitlari/oturum-NNN/): okumalar.csv (saniyede bir satır)
    ve her 5 saniyede bir çizili görüntü (son 200 tanesi tutulur). Kartın gerçek zaman saati olmadığı için
    oturumlar sıra numarasıyla, satırlar oturum başından geçen saniyeyle tutulur.
Ön işleme degerlendir.py ile aynıdır: ortadan kare kırp, 224x224, RGB. Görüntüdeki kare çerçeve modelin
gördüğü bölgedir; saati bu karenin ortasına ve kareyi dolduracak kadar yakına getirin.
"""
import argparse
import glob
import html
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from saat_okuyucu import TAKIM, SaatOkuyucu, dakika_metin
from ortak import on_isle, vektorden_dakika

ap = argparse.ArgumentParser()
ap.add_argument("--kamera", default=None, help="/dev/videoN ya da sayı; verilmezse ilk çalışan kamera")
ap.add_argument("--genislik", type=int, default=640)
ap.add_argument("--yukseklik", type=int, default=480)
ap.add_argument("--port", type=int, default=8080)
ap.add_argument("--model", default=str(TAKIM / "model"))
ap.add_argument("--kayit", default=str(Path.home() / "saat-kayitlari"), help="kayıt kök klasörü; 'yok' ile kapatılır")
ap.add_argument("--cpu", action="store_true")
a = ap.parse_args()

# SIGTERM (systemctl stop / kill) gelince düzgün çık: hızlandırıcı oturumu kapatılmazsa DSP kilitlenebiliyor
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
BASLANGIC = time.time()


def kamera_ac():
    """Kamera takılana kadar bekler (açılışta USB kamera geç tanınabilir)."""
    uyarildi = False
    while True:
        # kartın kendi kod çözücü/kodlayıcı aygıtları (wave5, e5010) kamera değildir; USB kameralar uvcvideo ile gelir
        adaylar = [a.kamera] if a.kamera else [
            p for p in sorted(glob.glob("/dev/video*"), key=lambda p: int(p[10:]))
            if not any(s in Path(f"/sys/class/video4linux/{p[5:]}/name").read_text(errors="ignore").lower()
                       for s in ("wave5", "e5010", "jpeg"))]
        for k in adaylar:
            # bu OpenCV derlemesi V4L2'yi yol adıyla açamıyor: /dev/videoN → N
            kaynak = int(str(k).removeprefix("/dev/video"))
            cap = cv2.VideoCapture(kaynak, cv2.CAP_V4L2)
            if not cap.isOpened():
                continue
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.genislik)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.yukseklik)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            # karanlıkta kare hızını düşürmesin; Türkiye şebekesi 50 Hz (lamba titremesi). Desteklenmezse sessizce geç.
            subprocess.run(["v4l2-ctl", "-d", f"/dev/video{kaynak}", "-c", "exposure_dynamic_framerate=0",
                            "-c", "power_line_frequency=1"], capture_output=True, check=False)
            ok, kare = cap.read()
            if ok and kare is not None:
                print(f"kamera: {k} {kare.shape[1]}x{kare.shape[0]}", flush=True)
                return cap
            cap.release()
        if not uyarildi:
            print("kamera bekleniyor (USB kamerayı takın)...", flush=True)
            uyarildi = True
        time.sleep(2)


def okuyucu_ac():
    """Önce hızlandırıcı; açılamazsa (ör. DSP açılışta takıldıysa) CPU ile devam et ve bunu ekranda göster."""
    if not a.cpu:
        try:
            return SaatOkuyucu(a.model, hizlandirici=True)
        except Exception as e:  # noqa: BLE001
            print(f"UYARI: hızlandırıcı açılamadı, CPU'ya geçiliyor: {e}", flush=True)
    return SaatOkuyucu(a.model, hizlandirici=False)


def kayit_klasoru():
    if a.kayit == "yok":
        return None
    kok = Path(a.kayit)
    kok.mkdir(parents=True, exist_ok=True)
    numaralar = [int(p.name.split("-")[1]) for p in kok.glob("oturum-*") if p.name.split("-")[1].isdigit()]
    k = kok / f"oturum-{max(numaralar, default=0) + 1:03d}"
    k.mkdir()
    (k / "okumalar.csv").write_text("saniye,saat,dakika,cikarim_ms,fps,calistirici\n", encoding="utf-8")
    return k


cap = kamera_ac()
okuyucu = okuyucu_ac()
KISA = "TIDL" if okuyucu.calistirici.startswith("TIDL") else "CPU"
print(f"model: {a.model} ({okuyucu.calistirici})", flush=True)
KAYIT = kayit_klasoru()
CANLI_GUNLUK = open("/tmp/saat-canli.log", "w", encoding="utf-8", buffering=1)  # satır satır yazılır
os.chmod("/tmp/saat-canli.log", 0o644)
if KAYIT:
    print(f"kayıt: {KAYIT}", flush=True)

kilit = threading.Lock()
son_jpeg = None
durum = {}


def ciz(kare, v, dakika, ms, fps):
    h, w = kare.shape[:2]
    s = min(h, w)
    x0, y0 = (w - s) // 2, (h - s) // 2
    cx, cy = x0 + s // 2, y0 + s // 2
    # modelin gördüğü kare dışını karart
    maske = np.zeros_like(kare)
    maske[y0:y0 + s, x0:x0 + s] = kare[y0:y0 + s, x0:x0 + s]
    kare = cv2.addWeighted(kare, 0.35, maske, 0.65, 0)
    cv2.rectangle(kare, (x0, y0), (x0 + s - 1, y0 + s - 1), (255, 255, 255), 2)
    for (sn, cs), boy, renk, kal in (((v[0], v[1]), 0.22, (0, 140, 255), 8), ((v[2], v[3]), 0.36, (0, 220, 255), 5)):
        aci = math.atan2(sn, cs)  # 12 yönünden saat yönünde
        uc = (int(cx + math.sin(aci) * s * boy), int(cy - math.cos(aci) * s * boy))
        cv2.line(kare, (cx, cy), uc, (0, 0, 0), kal + 4, cv2.LINE_AA)
        cv2.line(kare, (cx, cy), uc, renk, kal, cv2.LINE_AA)
    cv2.circle(kare, (cx, cy), 7, (255, 255, 255), -1)
    # bilgi şeridi görüntünün üstüne eklenir, kameranın gördüğü alanı örtmez
    k = w / 640
    kare = cv2.copyMakeBorder(kare, int(64 * k), 0, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(kare, dakika_metin(dakika), (int(12 * k), int(48 * k)), cv2.FONT_HERSHEY_DUPLEX, 1.5 * k,
                (255, 255, 255), max(2, int(3 * k)), cv2.LINE_AA)
    renk = (180, 255, 180) if KISA == "TIDL" else (80, 80, 255)
    cv2.putText(kare, f"cikarim {ms:.1f} ms | {fps:.0f} FPS | {KISA}", (int(190 * k), int(28 * k)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6 * k, renk, max(1, int(2 * k)), cv2.LINE_AA)
    cv2.putText(kare, "T3 Gemstone O1 + USB kamera", (int(190 * k), int(52 * k)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5 * k, (200, 200, 200), 1, cv2.LINE_AA)
    return kare


def kaydet(saniye, dakika, ms, fps, jpeg, goruntu_zamani):
    if not KAYIT:
        return goruntu_zamani
    # her yazımdan sonra fsync: kart fişten çekilerek kapatıldığında (ağ yokken başka yolu yok) en fazla
    # son satır kaybolsun; dosya sistemi aksi hâlde ~30 sn'lik yazımı bellekte bekletebiliyor
    with open(KAYIT / "okumalar.csv", "a", encoding="utf-8") as f:
        f.write(f"{saniye:.0f},{dakika_metin(dakika)},{dakika:.1f},{ms:.2f},{fps:.1f},{KISA}\n")
        f.flush()
        os.fsync(f.fileno())
    if saniye - goruntu_zamani >= 5:
        with open(KAYIT / f"{int(saniye):06d}.jpg", "wb") as f:
            f.write(jpeg)
            f.flush()
            os.fsync(f.fileno())
        eskiler = sorted(KAYIT.glob("*.jpg"))[:-200]
        for p in eskiler:
            p.unlink()
        return saniye
    return goruntu_zamani


def dongu():
    global son_jpeg, cap
    zamanlar = deque(maxlen=30)
    son_yazdirma, goruntu_zamani = 0.0, -1e9
    while True:
        ok, kare = cap.read()
        if not ok:
            print("UYARI: kameradan kare alınamadı; kamera yeniden aranıyor", flush=True)
            cap.release()
            cap = kamera_ac()
            continue
        v, ms = okuyucu.ibreler(on_isle(kare))
        dakika = float(vektorden_dakika(v[None])[0])
        zamanlar.append(time.perf_counter())
        fps = (len(zamanlar) - 1) / (zamanlar[-1] - zamanlar[0]) if len(zamanlar) > 1 else 0.0
        jpeg = cv2.imencode(".jpg", ciz(kare, v, dakika, ms, fps), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        with kilit:
            son_jpeg = jpeg
            durum.update(saat=dakika_metin(dakika), dakika=round(dakika, 1), cikarim_ms=round(ms, 2),
                         fps=round(fps, 1), calistirici=okuyucu.calistirici,
                         oturum=KAYIT.name if KAYIT else None, calisma_suresi_sn=round(time.time() - BASLANGIC))
        if time.time() - son_yazdirma >= 1:
            son_yazdirma = time.time()
            saniye = time.time() - BASLANGIC
            satir = f"saat {dakika_metin(dakika)}  çıkarım {ms:.1f} ms  döngü {fps:.0f} FPS  {KISA}"
            print(satir, flush=True)
            # canlı izleme için sade dosya: ssh gemstone@<kart> tail -f /tmp/saat-canli.log
            # (kamera sürücüsünün "Corrupt JPEG" uyarıları journal'ı doldurduğundan journalctl -f takılabiliyor)
            CANLI_GUNLUK.write(satir + "\n")
            goruntu_zamani = kaydet(saniye, dakika, ms, fps, jpeg, goruntu_zamani)


STIL = ("<meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<style>body{margin:0;padding:8px;background:#111;color:#eee;font-family:sans-serif}"
        "img{max-width:100%;height:auto}a{color:#8cf}table{border-collapse:collapse}"
        "td,th{padding:2px 8px;border-bottom:1px solid #333;text-align:right}"
        ".g{display:flex;flex-wrap:wrap;gap:6px}.g img{width:240px}</style>")
# Görüntü akışı kopunca (uygulama yeniden başladı, kablo çıkıp takıldı) sayfa kendiliğinden yeniden bağlanır:
# /durum her 2 sn yoklanır; ulaşılamayan bir dönemden sonra ya da uygulama yeniden başlamışsa akış yenilenir.
YENIDEN_BAGLAN = """<script>{
const img=document.getElementById('akis'),d=document.getElementById('baglanti');let kopuk=false,onceki=-1;
const yenile=()=>{img.src='/akis?'+Date.now()};
img.onerror=()=>{kopuk=true;d.textContent='bağlantı yok, yeniden bağlanılıyor...';setTimeout(yenile,1500)};
setInterval(async()=>{try{const r=await fetch('/durum',{cache:'no-store'});const j=await r.json();
if(kopuk||j.calisma_suresi_sn<onceki){kopuk=false;yenile()}onceki=j.calisma_suresi_sn;d.textContent=''}
catch(e){kopuk=true;d.textContent='bağlantı yok, yeniden bağlanılıyor...'}},2000);
}</script>"""
SAYFA = (f"<!doctype html><html lang='tr'><head>{STIL}<title>Saat okuyucu</title></head><body style='text-align:center'>"
         "<img id='akis' src='/akis' alt='canlı görüntü'><p>T3 Gemstone O1 · USB kamera · Son KargaBurunlar · "
         "<a href='/gecmis'>kayıtlar</a> <span id='baglanti' style='color:#f88'></span></p>"
         f"{YENIDEN_BAGLAN}</body></html>").encode()


def gecmis_sayfasi(oturum=None):
    if not KAYIT:
        return "kayıt kapalı"
    kok = KAYIT.parent
    oturumlar = sorted((p.name for p in kok.glob("oturum-*")), reverse=True)
    oturum = oturum if oturum in oturumlar else KAYIT.name
    k = kok / oturum
    satirlar = (k / "okumalar.csv").read_text(encoding="utf-8").strip().splitlines()[1:]
    resimler = sorted(k.glob("*.jpg"))[-24:][::-1]
    linkler = " ".join(f"<a href='/gecmis?o={o}'>{'<b>' + o + '</b>' if o == oturum else o}</a>" for o in oturumlar)
    tablo = "".join("<tr>" + "".join(f"<td>{html.escape(x)}</td>" for x in s.split(",")) + "</tr>"
                    for s in satirlar[-120:][::-1])
    galeri = "".join(f"<a href='/kayit/{oturum}/{p.name}'><img src='/kayit/{oturum}/{p.name}' "
                     f"title='{int(p.stem)}. saniye'></a>" for p in resimler)
    return (f"<!doctype html><html lang='tr'><head>{STIL}<title>Kayıtlar</title></head><body>"
            f"<p><a href='/'>← canlı</a> · oturumlar (her açılış bir oturum): {linkler}</p>"
            f"<h3>{oturum}: {len(satirlar)} okuma (saniyede bir), son görüntüler</h3><div class='g'>{galeri}</div>"
            "<h3>Son okumalar (en yeni üstte)</h3><table><tr><th>saniye</th><th>saat</th><th>dakika</th>"
            f"<th>çıkarım ms</th><th>FPS</th><th>çalıştırıcı</th></tr>{tablo}</table></body></html>")


class Isleyici(BaseHTTPRequestHandler):
    def _gonder(self, govde: bytes, tur: str, kod=200):
        self.send_response(kod)
        self.send_header("Content-Type", tur)
        self.send_header("Content-Length", str(len(govde)))
        self.end_headers()
        self.wfile.write(govde)

    def do_GET(self):
        yol, _, sorgu = self.path.partition("?")
        if yol == "/":
            self._gonder(SAYFA, "text/html; charset=utf-8")
        elif yol == "/durum":
            with kilit:
                govde = json.dumps(durum, ensure_ascii=False).encode()
            self._gonder(govde, "application/json; charset=utf-8")
        elif yol == "/gecmis":
            o = sorgu[2:] if sorgu.startswith("o=") else None
            self._gonder(gecmis_sayfasi(o).encode(), "text/html; charset=utf-8")
        elif yol.startswith("/kayit/") and KAYIT:
            parca = yol.split("/")
            p = KAYIT.parent / parca[2] / parca[-1] if len(parca) == 4 else None
            if p and p.parent.name.startswith("oturum-") and p.suffix == ".jpg" and p.is_file():
                self._gonder(p.read_bytes(), "image/jpeg")
            else:
                self.send_error(404)
        elif yol == "/akis":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
            self.end_headers()
            onceki = None
            try:
                while True:
                    with kilit:
                        j = son_jpeg
                    if j is None or j is onceki:
                        time.sleep(0.01)
                        continue
                    onceki = j
                    self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(j)).encode() + b"\r\n\r\n" + j + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.send_error(404)

    def log_message(self, *args):
        pass


threading.Thread(target=dongu, daemon=True).start()
sunucu = ThreadingHTTPServer(("0.0.0.0", a.port), Isleyici)
sunucu.daemon_threads = True
print(f"izlemek için: http://<kart-ip>:{a.port}  (USB ile: http://192.168.7.2:{a.port})", flush=True)
try:
    sunucu.serve_forever()
finally:
    cap.release()
    del okuyucu
    os._exit(0)
