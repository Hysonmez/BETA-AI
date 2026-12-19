#!/usr/bin/env python3
"""Canlı kullanım (kartta, RTL-SDR takılıyken): rtl_power ile 300-450 MHz'i tarar, kaydı sınıflandırır, tekrarlar.
Veri toplamada kullanılan ayarların aynısı: -g 40 -p 22 -c 20% -i 24 -e 109 (kayıt başına yaklaşık 110 sn).
Gereksinim: rtl-sdr paketindeki rtl_power. Sınıflandırma kısmı numpy + onnxruntime ile çevrimdışı çalışır.
Kullanım:  python3 src/canli.py [--tekrar 0]   (0 = Ctrl-C'ye kadar)
"""
import argparse, json, os, subprocess, sys, tempfile, time
import numpy as np
import onnxruntime as ort

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ozellik import csv_ozellik


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rtl-power", default="rtl_power"); ap.add_argument("--cihaz", default="0")
    ap.add_argument("--sure", type=int, default=109); ap.add_argument("--integrasyon", type=int, default=24)
    ap.add_argument("--tekrar", type=int, default=1)
    a = ap.parse_args()
    meta = json.load(open(os.path.join(KOK, "model", "model_meta.json")))
    s = ort.InferenceSession(os.path.join(KOK, "model", "model.onnx"), providers=["CPUExecutionProvider"])
    n = 0
    while a.tekrar == 0 or n < a.tekrar:
        with tempfile.TemporaryDirectory() as d:
            yol = os.path.join(d, "kayit.csv")
            komut = [a.rtl_power, "-f", "300M:450M:300k", "-g", "40", "-p", "22", "-c", "20%", "-d", a.cihaz,
                     "-i", str(a.integrasyon), "-e", str(a.sure), yol]
            subprocess.run(komut, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=a.sure + 60)
            t0 = time.perf_counter()
            olasilik, etiket = s.run(["olasilik", "etiket"], {"girdi": csv_ozellik(yol).reshape(1, -1)})
            ms = (time.perf_counter() - t0) * 1000
        n += 1
        print(time.strftime("%H:%M:%S"), "->", meta["siniflar"][int(etiket[0])],
              {c: round(float(p), 2) for c, p in zip(meta["siniflar"], olasilik[0])}, f"(çıkarım {ms:.1f} ms)", flush=True)


if __name__ == "__main__":
    main()
