"""Canlı okuma sunucusu (kart üzerinde): gelen JPEG karedeki saati hızlandırıcıda okur.

  sudo bash -c "source /opt/t3-edgeai-env; python3 src/canli_sunucu.py --port 8000 [--modeller ~/modeller]"

--modeller verilirse klasördeki her alt klasör (saat.onnx + artifacts/ + isteğe bağlı bilgi.json) ayrı bir model
olarak başlangıçta yüklenir ve istekte seçilebilir; verilmezse takımın model/ klasörü kullanılır.

GET  /modeller               →  [{"ad", "baslik", "aciklama"}], "varsayilan"
POST /oku?model=<ad>  JPEG   →  {"saat": "10:37", "dakika", "akrep_derece", "yelkovan_derece", "cikarim_ms", "toplam_ms", "model"}
Ön işleme degerlendir.py ile aynıdır (ortadan kare kırp, 224x224). Bu sunucu geliştirme/test içindir; kamera
karta bağlandığında aynı SaatOkuyucu doğrudan kameradan okuyan uygulamada kullanılır.
"""
import argparse
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from saat_okuyucu import TAKIM, SaatOkuyucu, dakika_metin
from ortak import on_isle, vektorden_dakika

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--modeller", type=Path, default=None)
ap.add_argument("--cpu", action="store_true")
a = ap.parse_args()

modeller, bilgiler = {}, []
klasorler = sorted(p for p in a.modeller.iterdir() if (p / "saat.onnx").exists()) if a.modeller else [TAKIM / "model"]
for k in klasorler:
    ad = k.name if a.modeller else "teslim"
    b = json.loads((k / "bilgi.json").read_text(encoding="utf-8")) if (k / "bilgi.json").exists() else {}
    modeller[ad] = SaatOkuyucu(k, hizlandirici=not a.cpu)
    bilgiler.append({"ad": ad, "baslik": b.get("baslik", ad), "aciklama": b.get("aciklama", ""),
                     "calistirici": modeller[ad].calistirici})
    print(f"yüklendi: {ad} ({modeller[ad].calistirici})", flush=True)
varsayilan = "genis-v4" if "genis-v4" in modeller else bilgiler[0]["ad"]
kilit = threading.Lock()  # hızlandırıcı tek seferde bir kare işler


class Isleyici(BaseHTTPRequestHandler):
    def _json(self, nesne, kod=200):
        govde = json.dumps(nesne, ensure_ascii=False).encode()
        self.send_response(kod)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(govde)))
        self.end_headers()
        self.wfile.write(govde)

    def do_GET(self):
        if urlparse(self.path).path == "/modeller":
            return self._json({"modeller": bilgiler, "varsayilan": varsayilan})
        self._json({"hata": "bulunamadı"}, 404)

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/oku":
            return self._json({"hata": "bulunamadı"}, 404)
        ad = parse_qs(u.query).get("model", [varsayilan])[0]
        if ad not in modeller:
            return self._json({"hata": f"model yok: {ad}"}, 400)
        uzunluk = int(self.headers.get("Content-Length", 0))
        if not 0 < uzunluk < 8_000_000:
            return self._json({"hata": "geçersiz boyut"}, 400)
        t0 = time.perf_counter()
        img = cv2.imdecode(np.frombuffer(self.rfile.read(uzunluk), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return self._json({"hata": "görüntü çözülemedi"}, 400)
        kare = on_isle(img)
        with kilit:
            v, ms = modeller[ad].ibreler(kare)
        dakika = float(vektorden_dakika(v[None])[0])
        self._json({
            "saat": dakika_metin(dakika), "dakika": round(dakika, 1), "model": ad,
            "akrep_derece": round(math.degrees(math.atan2(v[0], v[1])) % 360, 1),
            "yelkovan_derece": round(math.degrees(math.atan2(v[2], v[3])) % 360, 1),
            "cikarim_ms": round(ms, 2), "toplam_ms": round((time.perf_counter() - t0) * 1000, 2),
            "calistirici": modeller[ad].calistirici,
        })

    def log_message(self, *args):
        pass


print(f"dinleniyor :{a.port}, varsayılan model: {varsayilan}", flush=True)
ThreadingHTTPServer(("0.0.0.0", a.port), Isleyici).serve_forever()
