"""GEM-SWARM · Canlı optik kanal izleme

STM32'nin saniyelik raporlarını okur, optik kanal sağlığı modeline verir ve sonucu
ekrana yazar. İsterseniz aynı sonucu ağdaki bir tarayıcıya da gösterir.
Tüm modeller (optik, RF bağlantı sağlığı, YOLOv8n İHA tespiti) bu kartın işlemcisinde çalışır.

Kullanım (takım klasöründen)
  python3 src/gemswarm_canli.py                          # test-seti/optik.csv kaydıyla dene (STM32 gerekmez)
  python3 src/gemswarm_canli.py --hiz 5                  # kaydı 5 kat hızlı oynat
  python3 src/gemswarm_canli.py --ham --port /dev/ttyACM0       # STM32'nin ham satırlarını göster
  python3 src/gemswarm_canli.py --port /dev/ttyACM0 --baud 115200   # canlı
  python3 src/gemswarm_canli.py --port /dev/ttyACM0 --http 8080     # + tarayıcı ekranı
  sudo python3 src/gemswarm_canli.py --port ftdi --baud 115200      # FTDI, kartta sürücü yoksa
        (aynı ağdaki bilgisayardan  http://<gemstone-ip>:8080  açılır)
  sudo python3 src/gemswarm_canli.py --port ftdi --baud 115200 --http 8080
        src/3b_dunya/ klasörü 8080'de açılır ve kendiliğinden bağlanır
        (büyük yazılı eski ekran: http://<gemstone-ip>:8080/optik)
  --http açıkken YOLO İHA tespiti de bu kartta çalışır: 3B dünya F2 kamerasının karesini
  POST /tespit ile gönderir, iha_yolov8n.onnx burada koşar, kutular geri döner (--yolo-yok ile kapatılır).
  RF bağlantı sağlığı modeli de burada çalışır: 3B dünya her karar anında (0,5 s) takipçilerin 9 RF
  özniteliğini POST /rf ile gönderir, model/rf_baglanti.onnx sınıfı döndürür.

STM32 satır biçimi otomatik tanınır:
  GEM-SWARM firmware  ADC,n,min,max,ort*100,tepe-tepe,std*100 / LUX,lux*10,.. / SAT,sayaç,.. (her saniye bir blok)
  JSON        {"mean": 2855, "std": 727, "amp": 1744, "lux": 325, "sat": 0.244}
  anahtar=değer   mean=2855 std=727 amp=1744 lux=325 sat=0.244
  CSV (başlıklı)  signal_mean,signal_std,... başlık satırından sonra değerler
  CSV (başlıksız) 5 sayı: mean,std,amp,lux,sat sırasıyla  (--alanlar ile değiştirilebilir)
Doygunluk sayaç olarak gelirse (1'den büyük) --ornek-sayisi'na bölünerek orana çevrilir.
"""
import argparse
import csv
import io
import json
import platform
import re
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent          # src/
KOK = HERE.parent                                # takım klasörü
MODEL = KOK / "model"
for _lib in (KOK / "lib", HERE / "lib"):         # pip'siz kartlarda paketler burada olabilir (repoda yok)
    if _lib.is_dir():
        sys.path.insert(0, str(_lib))
sys.path.insert(0, str(HERE))
from optik_tahmin import OptikSiniflandirici  # noqa: E402

ALANLAR = ["signal_mean", "signal_std", "signal_amplitude", "ambient_lux", "saturation_ratio"]
TAKMA = {
    "signal_mean": ["signal_mean", "mean", "adc_mean", "avg", "ort", "mu"],
    "signal_std": ["signal_std", "std", "adc_std", "sd", "sigma"],
    "signal_amplitude": ["signal_amplitude", "amplitude", "amp", "p2p", "pp", "ptp", "adc_p2p"],
    "ambient_lux": ["ambient_lux", "lux", "ambient", "bh1750"],
    "saturation_ratio": ["saturation_ratio", "sat_ratio", "saturation", "sat", "sat_count", "sat_cnt"],
}
ANAHTAR = {a.lower(): k for k, al in TAKMA.items() for a in al}
VERI_YOK_S = 2.5


KISMI = {}   # blok devam ediyor: satır anlaşıldı ama rapor henüz tamamlanmadı


class Cozumleyici:
    """STM32 satırlarını 5 değere çevirir; biçimi ilk satırlardan öğrenir."""

    def __init__(self, alan_sirasi, ornek_sayisi):
        self.basliklar = None
        self.sira = alan_sirasi
        self.n = ornek_sayisi
        self.blok = {}
        self.n_adc = None

    def _bitir(self, d, sayac=False):
        if not all(k in d for k in ALANLAR):
            return None
        if sayac or d["saturation_ratio"] > 1:
            d["saturation_ratio"] = d["saturation_ratio"] / self.n
        return d

    ETIKETLER = {"ADC", "THR", "RX", "SNR", "LUX", "DMA", "SAT", "UART"}

    def _etiketli(self, s):
        """GEM-SWARM alıcı firmware'i: her saniye ADC, THR, RX, SNR, LUX, DMA, SAT, UART satırları.
        ADC,n,min,max,ortalama*100,tepe-tepe,std*100   LUX,lux*10,geçerli   SAT,sayaç,..."""
        p = [x.strip() for x in s.split(",")]
        etiket = p[0].upper()
        try:
            v = [float(x) for x in p[1:] if x != ""]
        except ValueError:
            return None
        b = self.blok
        if etiket == "ADC" and len(v) >= 6:
            self.blok = b = {}
            self.n_adc = v[0] or self.n
            b["signal_mean"], b["signal_amplitude"], b["signal_std"] = v[3] / 100, v[4], v[5] / 100
        elif etiket == "LUX" and v:
            b["ambient_lux"] = v[0] / 10
        elif etiket == "SAT" and v:
            b["saturation_ratio"] = min(max(v[0] / (self.n_adc or self.n), 0.0), 1.0)
        elif etiket == "RX" and v:
            b["_rx"] = v[0]
        if all(k in b for k in ALANLAR):
            self.blok = {}
            return b
        return KISMI

    def coz(self, satir):
        s = satir.strip()
        if not s:
            return None
        if s.split(",")[0].strip().upper() in self.ETIKETLER:
            return self._etiketli(s)
        if s.startswith("{"):
            try:
                j = json.loads(s)
            except ValueError:
                return None
            d, sayac = {}, False
            for k, v in j.items():
                a = ANAHTAR.get(str(k).lower())
                if a:
                    d[a] = float(v)
                    sayac |= "cnt" in str(k).lower() or "count" in str(k).lower()
            return self._bitir(d, sayac)
        kv = re.findall(r"([A-Za-z_][A-Za-z_0-9]*)\s*[:=]\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", s)
        if len(kv) >= 3:
            d, sayac = {}, False
            for k, v in kv:
                a = ANAHTAR.get(k.lower())
                if a:
                    d[a] = float(v)
                    sayac |= "cnt" in k.lower() or "count" in k.lower()
            return self._bitir(d, sayac)
        parcalar = [p.strip() for p in re.split(r"[,;\t ]+", s) if p.strip()]
        if any(ANAHTAR.get(p.lower()) for p in parcalar):
            self.basliklar = [ANAHTAR.get(p.lower()) for p in parcalar]
            return None
        try:
            sayilar = [float(p) for p in parcalar]
        except ValueError:
            return None
        if self.basliklar and len(sayilar) == len(self.basliklar):
            d = {a: v for a, v in zip(self.basliklar, sayilar) if a}
            return self._bitir(d)
        if len(sayilar) >= len(self.sira):
            return self._bitir(dict(zip(self.sira, sayilar)))
        return None


DURUM = {"durum": "BEKLENIYOR", "optik_uygun": False, "olasiliklar": {}, "girdi": {}, "zaman": None,
         "ham": None, "rx_denetim": "", "rx_2s": None}
KILIT = threading.Lock()
RENK = {"HEALTHY": "\033[92m", "DEGRADED": "\033[93m", "FAILED": "\033[91m", "VERI YOK": "\033[90m"}

SAYFA = """<!doctype html><html lang="tr"><meta charset="utf-8"><title>GEM-SWARM optik</title>
<style>body{margin:0;height:100vh;display:grid;place-items:center;font-family:system-ui,sans-serif;background:#0d1117;color:#e6edf3;transition:background .3s}
#k{text-align:center}#d{font-size:16vw;font-weight:800;letter-spacing:.04em}#a{font-size:3vw;opacity:.85}#p{font-size:2vw;opacity:.6;margin-top:1em;font-family:monospace}</style>
<div id="k"><div id="a">GÖKTÜRK AI · optik kanal</div><div id="d">…</div><div id="u"></div><div id="p"></div></div>
<script>const C={HEALTHY:'#0f5132',DEGRADED:'#664d03',FAILED:'#842029','VERI YOK':'#30363d'};
async function t(){try{const r=await fetch('/durum');const j=await r.json();document.getElementById('d').textContent=j.durum;
document.body.style.background=C[j.durum]||'#0d1117';document.getElementById('u').style.fontSize='4vw';
document.getElementById('u').textContent=j.optik_uygun?'optik kullanılabilir':'optik kullanılmaz';
const p=j.olasiliklar||{};document.getElementById('p').textContent=Object.entries(p).map(([k,v])=>k[0]+' %'+(v*100).toFixed(0)).join('  ')+'   '+(j.zaman||'');}catch(e){}}
setInterval(t,500);t();</script></html>"""


DUNYA = None   # 3B dünya klasörü (--dunya); varsa "/" adresinde sunulur

# ---- YOLO İHA tespiti (model/iha_yolov8n.onnx, bu kartın işlemcisinde) ----
YOLO = {"sess": None, "mod": None, "hata": None, "kilit": threading.Lock(), "sayac": 0, "son_ms": None, "son_n": 0}


def yolo_hazirla(sessiz=False):
    if YOLO["sess"] is not None or YOLO["hata"]:
        return
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("iha_tespit", HERE / "iha_tespit.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        so = mod.ort.SessionOptions()
        so.intra_op_num_threads = 3          # 4 çekirdeğin biri seri port ve HTTP için boş kalsın
        so.log_severity_level = 3
        YOLO["sess"] = mod.ort.InferenceSession(str(MODEL / "iha_yolov8n.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
        YOLO["mod"] = mod
        if not sessiz:
            print(f"YOLO hazır: iha_yolov8n.onnx · {platform.machine()} işlemci · /tespit", flush=True)
    except Exception as e:  # model ya da Pillow yoksa optik izleme yine çalışsın
        YOLO["hata"] = f"{type(e).__name__}: {e}"
        print(f"YOLO yüklenemedi: {YOLO['hata']}", flush=True)


# ---- RF bağlantı sağlığı modeli (model/rf_baglanti.onnx, 9 öznitelik → 3 sınıf) ----
RFM = {"sess": None, "hata": None, "kilit": threading.Lock(), "sayac": 0, "son_ms": None, "son": {}, "rapor": 0.0, "n_rapor": 0}
RF_AD = {0: "sağlıklı", 1: "bozulmuş", 2: "kullanılamaz"}


def rf_hazirla():
    if RFM["sess"] is not None or RFM["hata"]:
        return
    try:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.log_severity_level = 3
        RFM["sess"] = ort.InferenceSession(str(MODEL / "rf_baglanti.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
        print(f"RF modeli hazır: rf_baglanti.onnx · {platform.machine()} işlemci · /rf", flush=True)
    except Exception as e:
        RFM["hata"] = f"{type(e).__name__}: {e}"
        print(f"RF modeli yüklenemedi: {RFM['hata']}", flush=True)


def rf_calistir(istek):
    import numpy as np
    x = np.asarray(istek["x"], dtype=np.float32).reshape(-1, 9)
    adlar = istek.get("id") or [str(i) for i in range(len(x))]
    with RFM["kilit"]:
        t0 = time.perf_counter()
        etiket, olas = RFM["sess"].run(None, {"features": x})
        ms = (time.perf_counter() - t0) * 1000
        RFM["sayac"] += 1
        RFM["n_rapor"] += 1
        RFM["son_ms"] = round(ms, 2)
        RFM["son"] = {a: int(e) for a, e in zip(adlar, etiket)}
        simdi = time.monotonic()
        yaz = simdi - RFM["rapor"] >= 10
        if yaz:
            n, RFM["rapor"], RFM["n_rapor"] = RFM["n_rapor"], simdi, 0
    if yaz:   # her 10 saniyede bir özet satır (her karar yazılsa ekran akardı)
        ozet = " · ".join(f"{a} {RF_AD.get(e, e)}" for a, e in RFM["son"].items())
        print(f"{datetime.now().strftime('%H:%M:%S')} | RF model | {n:3d} karar/10 s | {ozet} | {ms:.2f} ms (bu kartta)", flush=True)
    return {"label": [int(e) for e in etiket], "p": [[round(float(v), 4) for v in r] for r in olas],
            "ms": round(ms, 2), "karar": RFM["sayac"], "cihaz": f"{platform.node()} · {platform.machine()} CPU"}


def yolo_calistir(veri, conf):
    from PIL import Image
    im = Image.open(io.BytesIO(veri)).convert("RGB")
    with YOLO["kilit"]:
        t0 = time.perf_counter()
        kutular = YOLO["mod"].detect(YOLO["sess"], im, conf)
        ms = (time.perf_counter() - t0) * 1000
        YOLO["sayac"] += 1
        YOLO["son_ms"] = round(ms, 1)
        YOLO["son_n"] = len(kutular)
        n = YOLO["sayac"]
    print(f"{datetime.now().strftime('%H:%M:%S')} | YOLO     | kare {n:5d} | {len(kutular)} İHA | {ms:6.0f} ms (bu kartta)", flush=True)
    return {"kutular": [[round(float(v), 1) for v in k[:4]] + [round(float(k[4]), 3)] for k in kutular],
            "w": im.width, "h": im.height, "ms": round(ms, 1), "kare": n,
            "model": "iha_yolov8n.onnx", "cihaz": f"{platform.node()} · {platform.machine()} CPU"}
YOLO_ACIK = True
TIPLER = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
          ".json": "application/json", ".png": "image/png", ".jpg": "image/jpeg", ".svg": "image/svg+xml",
          ".woff2": "font/woff2", ".woff": "font/woff", ".ico": "image/x-icon"}


class Sunucu(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _dosya(self, yol):
        if DUNYA is None:
            return None
        yol = yol.split("?", 1)[0].split("#", 1)[0].lstrip("/") or "index.html"
        try:
            hedef = (DUNYA / yol).resolve()
            hedef.relative_to(DUNYA)              # klasör dışına çıkmasın
        except (ValueError, OSError):
            return None
        if not hedef.is_file():
            return None
        return hedef.read_bytes(), TIPLER.get(hedef.suffix.lower(), "application/octet-stream")

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Private-Network", "true")

    def _json(self, kod, nesne):
        b = json.dumps(nesne, ensure_ascii=False).encode()
        self.send_response(kod)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self._cors()
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        veri = self.rfile.read(n) if 0 < n < 20_000_000 else b""
        if self.path.startswith("/rf"):
            rf_hazirla()
            if RFM["sess"] is None:
                self._json(503, {"hata": RFM["hata"] or "RF modeli yüklenemedi"})
                return
            try:
                self._json(200, rf_calistir(json.loads(veri.decode("utf-8"))))
            except Exception as e:
                self._json(400, {"hata": f"{type(e).__name__}: {e}"})
            return
        if not self.path.startswith("/tespit"):
            self._json(404, {"hata": "yok"})
            return
        if not YOLO_ACIK:
            self._json(503, {"hata": "YOLO kapalı (--yolo-yok)"})
            return
        yolo_hazirla()
        if YOLO["sess"] is None:
            self._json(503, {"hata": YOLO["hata"] or "YOLO yüklenemedi"})
            return
        try:
            conf = float(re.search(r"conf=([0-9.]+)", self.path).group(1)) if "conf=" in self.path else 0.3
            self._json(200, yolo_calistir(veri, conf))
        except Exception as e:
            self._json(400, {"hata": f"{type(e).__name__}: {e}"})

    def do_GET(self):
        if self.path.startswith("/durum"):
            with KILIT:
                d = dict(DURUM)
            d["yolo"] = {"acik": YOLO_ACIK, "hazir": YOLO["sess"] is not None, "kare": YOLO["sayac"], "son_ms": YOLO["son_ms"], "hata": YOLO["hata"]}
            d["rf"] = {"hazir": RFM["sess"] is not None, "karar": RFM["sayac"], "son_ms": RFM["son_ms"], "hata": RFM["hata"]}
            b = json.dumps(d, ensure_ascii=False).encode()
            tip = "application/json; charset=utf-8"
        elif self.path.startswith("/optik") or DUNYA is None:
            b, tip = SAYFA.encode(), "text/html; charset=utf-8"
        else:
            r = self._dosya(self.path)
            if r is None:
                self.send_error(404)
                return
            b, tip = r
        self.send_response(200)
        self.send_header("Content-Type", tip)
        self._cors()
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


class RxDenetci:
    """Optik modelin kararını alıcının paket sayacıyla (rx, toplam) çapraz denetler.

    Model ışığın varlığını ölçtüğü için oda lambası (100 Hz titreme) onu yanıltabilir; ama ortam ışığı
    çözülmüş paket üretemez. Kural (son ~2 s, yani 2 rapor; verici 10 paket/s):
      * model SAĞLIKLI/ZAYIF ama 6'dan az yeni paket var → KOPUK  (PDR < %30; ör. lamba modeli yanıltıyor)
      * model KOPUK ama en az 6 yeni paket var           → ZAYIF  (2 s'de 6 paket = PDR %30, etiketteki KOPUK sınırı)
    Yani sayaç etkinken "kullanılabilir mi" kararını sayaç verir; model SAĞLIKLI/ZAYIF ayrımını yapar.
    Sayaç alanı gelen ilk 3 rapordan sonra denetim her zaman etkindir; bağlantı en baştan
    kopuksa (sayaç hiç artmıyorsa) da KOPUK kararı verilir. Sayaç alanı hiç gelmiyorsa (rx yok) model tek başına geçerlidir.
    """
    PENCERE, AKIYOR = 2, 6

    def __init__(self):
        from collections import deque
        self.gecmis, self.ilk, self.aktif, self.son_d = deque(maxlen=self.PENCERE + 1), None, False, None

    def denetle(self, s, rx):
        s = dict(s, ham=s["durum"], rx_denetim="")
        if rx is None:
            return s, ""
        rx = int(rx)
        self.gecmis.append(rx)
        if self.ilk is None:
            self.ilk = rx
        self.aktif = self.aktif or rx != self.ilk or len(self.gecmis) > self.PENCERE
        if not self.aktif or len(self.gecmis) <= self.PENCERE:
            return s, ""
        d = self.gecmis[-1] - self.gecmis[0]
        if d < 0:                                   # STM32 yeniden başladı, sayaç sıfırlandı
            d = self.gecmis[-1]
        self.son_d = d
        s["rx_2s"] = d
        if s["ham"] in ("HEALTHY", "DEGRADED") and d < self.AKIYOR:
            s.update(durum="FAILED", optik_uygun=False, rx_denetim="rx durdu" if d == 0 else "rx yetersiz")
            return s, f"rx +{d} → KOPUK (model {s['ham']})"
        if s["ham"] == "FAILED" and d >= self.AKIYOR:
            s.update(durum="DEGRADED", optik_uygun=True, rx_denetim="rx akıyor")
            return s, f"rx +{d} → optik var (model FAILED)"
        return s, f"rx +{d}"


DENETCI = RxDenetci()


def guncelle(sonuc, girdi, ek=""):
    renkli = sys.stdout.isatty()
    with KILIT:
        DURUM.update(sonuc, girdi=girdi, zaman=datetime.now().strftime("%H:%M:%S"))
    p = sonuc.get("olasiliklar", {})
    olas = "  ".join(f"{k[0]} %{v * 100:3.0f}" for k, v in p.items())
    d = sonuc["durum"]
    renk, sifir = (RENK.get(d, ""), "\033[0m") if renkli else ("", "")
    uygun = "optik UYGUN " if sonuc.get("optik_uygun") else "optik DEĞİL "
    lux = f"lux {girdi.get('ambient_lux', 0):6.0f}" if girdi else ""
    print(f"{DURUM['zaman']} | {renk}{d:9}{sifir}| {olas:22} | {uygun}| {lux} {ek}", flush=True)


def calistir(kaynak, clf, kayit_yaz):
    son = time.monotonic()
    veri_yok_yazildi = False
    for girdi, ek in kaynak:
        if girdi is None:
            if time.monotonic() - son > VERI_YOK_S and not veri_yok_yazildi:
                guncelle({"durum": "VERI YOK", "optik_uygun": False, "olasiliklar": {}}, {})
                veri_yok_yazildi = True
            continue
        try:
            s = clf.tahmin(*(girdi[a] for a in ALANLAR))
        except ValueError as e:
            print(f"geçersiz rapor atlandı: {e}  {girdi}", flush=True)
            continue
        son, veri_yok_yazildi = time.monotonic(), False
        s, not_ = DENETCI.denetle(s, girdi.get("_rx"))
        guncelle(s, girdi, ek + (f" · {not_}" if not_ else ""))
        if kayit_yaz:
            kayit_yaz.writerow([datetime.now().isoformat(timespec="milliseconds")] + [girdi[a] for a in ALANLAR]
                               + [s["durum"]] + [round(v, 4) for v in s["olasiliklar"].values()]
                               + [girdi.get("_rx", ""), s["ham"], s.get("rx_2s", ""), s["rx_denetim"]])


def kayittan(yol, hiz):
    with open(yol, newline="", encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))
    print(f"Kayıt oynatılıyor: {yol.name}, {len(satirlar)} rapor, hız ×{hiz}", flush=True)
    onceki = None
    for r in satirlar:
        t = int(r["timestamp_ns"]) / 1e9
        if onceki is not None:
            time.sleep(min(max(t - onceki, 0), 3.0) / hiz)
        onceki = t
        gercek = {"0": "HEALTHY", "1": "DEGRADED", "2": "FAILED"}.get(r.get("gercek_sinif", ""), "?")
        yield {a: float(r[a]) for a in ALANLAR}, f"(gerçek: {gercek}, {r.get('experiment_family', '')})"


def ftdi_ac(port, baud):
    """Kernel'de ftdi_sio sürücüsü yoksa FTDI'yi doğrudan USB üzerinden açar (pyftdi)."""
    url = port if "://" in port else "ftdi://ftdi:232/1"
    try:
        import usb.backend.libusb1 as lb
    except ImportError:
        sys.exit("pyusb/pyftdi yok: ftdi_ek.zip içeriğini klasöre açın")
    if lb.get_backend() is None:                 # sistemde libusb yoksa paketle gelen
        so = next((d / "_libusb" / "libusb-1.0.so" for d in (KOK / "lib", HERE / "lib")
                   if (d / "_libusb" / "libusb-1.0.so").is_file()), HERE / "lib" / "_libusb" / "libusb-1.0.so")
        if so.exists():
            asil = lb.get_backend
            lb.get_backend = lambda find_library=None: asil(find_library=lambda _ad: str(so))
    from pyftdi.serialext import serial_for_url
    try:
        return serial_for_url(url, baudrate=baud, timeout=0.5)
    except Exception as e:
        m = str(e)
        if "ermission" in m or "Access denied" in m or "Errno 13" in m:
            sys.exit(f"USB izni yok: komutu sudo ile çalıştırın.  ({m})")
        sys.exit(f"FTDI açılamadı: {m}")


def seriden(port, baud, coz, ham):
    if port.lower().startswith("ftdi"):
        print(f"FTDI doğrudan USB ile açılıyor @ {baud}", flush=True)
        ser = ftdi_ac(port, baud)
    else:
        try:
            import serial
        except ImportError:
            sys.exit("pyserial yok: ./kur.sh çalıştırın ya da  pip install pyserial")
        print(f"Seri port açılıyor: {port} @ {baud}", flush=True)
        ser = serial.Serial(port, baud, timeout=0.5)
    anlasilmayan = 0
    tampon = b""
    while True:
        parca = ser.read(256)
        if not parca:
            if not ham:
                yield None, ""
            continue
        tampon += parca
        while b"\n" in tampon:
            b, tampon = tampon.split(b"\n", 1)
            satir = b.decode("utf-8", errors="replace").rstrip("\r ")
            if ham:
                print(satir, flush=True)
                continue
            g = coz.coz(satir)
            if g is KISMI:
                continue
            if g is None:
                if anlasilmayan < 5 and satir.strip():
                    print(f"anlaşılamayan satır: {satir!r}", flush=True)
                    anlasilmayan += 1
                yield None, ""
                continue
            yield g, (f"rx={g['_rx']:.0f}" if "_rx" in g else "")


def main():
    ap = argparse.ArgumentParser(description="GEM-SWARM canlı optik kanal izleme")
    ap.add_argument("--port", help="STM32 seri portu: /dev/ttyUSB0, /dev/ttyACM0 ya da sürücüsüz FTDI için: ftdi")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--kayit", type=Path, default=KOK / "test-seti" / "optik.csv",
                    help="port verilmezse oynatılacak kayıt")
    ap.add_argument("--hiz", type=float, default=1.0, help="kayıt oynatma hızı")
    ap.add_argument("--http", type=int, metavar="PORT", help="tarayıcı ekranı için HTTP portu, ör. 8080")
    ap.add_argument("--ham", action="store_true", help="STM32 satırlarını olduğu gibi yazdır (biçimi görmek için)")
    ap.add_argument("--alanlar", default="mean,std,amp,lux,sat",
                    help="başlıksız CSV için alan sırası (varsayılan: mean,std,amp,lux,sat)")
    ap.add_argument("--ornek-sayisi", type=float, default=20000, help="doygunluk sayaçsa bölünecek örnek sayısı")
    ap.add_argument("--log", type=Path, help="tahminleri CSV olarak kaydet")
    ap.add_argument("--yolo-yok", action="store_true", help="YOLO tespitini kapat (yalnız optik izleme)")
    ap.add_argument("--dunya", type=Path, default=HERE / "3b_dunya",
                    help="--http ile sunulacak 3B dünya klasörü (varsayılan: src/3b_dunya)")
    a = ap.parse_args()

    sira = [ANAHTAR[x.strip().lower()] for x in a.alanlar.split(",")]
    clf = OptikSiniflandirici(str(MODEL / "optik_rf_v2.onnx"))

    if a.http:
        global DUNYA, YOLO_ACIK
        YOLO_ACIK = not a.yolo_yok
        threading.Thread(target=rf_hazirla, daemon=True).start()
        if YOLO_ACIK:
            threading.Thread(target=yolo_hazirla, daemon=True).start()   # ilk kare beklemesin
        if (a.dunya / "index.html").is_file():
            DUNYA = a.dunya.resolve()
        srv = ThreadingHTTPServer(("0.0.0.0", a.http), Sunucu)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        ne = "3B dünya" if DUNYA else "tarayıcı ekranı"
        print(f"{ne}: http://<gemstone-ip>:{a.http}   (bu kartta: http://localhost:{a.http})", flush=True)
        if DUNYA:
            print(f"   büyük yazılı ekran: http://<gemstone-ip>:{a.http}/optik", flush=True)
        print("   IP adresi için ikinci terminalde:  hostname -I", flush=True)

    yazici = None
    if a.log:
        yeni = not a.log.exists()
        lf = open(a.log, "a", newline="", encoding="utf-8", buffering=1)
        yazici = csv.writer(lf)
        if yeni:
            yazici.writerow(["zaman"] + ALANLAR + ["durum", "p_healthy", "p_degraded", "p_failed", "rx", "model_durum", "rx_2s", "rx_denetim"])

    kaynak = seriden(a.port, a.baud, Cozumleyici(sira, a.ornek_sayisi), a.ham) if a.port else kayittan(a.kayit, a.hiz)
    try:
        calistir(kaynak, clf, yazici)
    except KeyboardInterrupt:
        print("\ndurduruldu")


if __name__ == "__main__":
    main()
