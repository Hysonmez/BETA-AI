"""test-seti/ üzerinde değerlendirme: her fotoğraftaki saati okur, sonuc.json ve tahminler.csv yazar.

  python3 src/degerlendir.py --test-seti test-seti --sonuc cikti/sonuc.json

Metrik: 5 dakika toleransla doğruluk (okunan saat gerçeğe en fazla 5 dk uzaksa doğru).
Ek metrikler: ortalama / medyan mutlak hata (dakika, 12 saatlik dairesel), 1 ve 15 dk toleranslı doğruluk,
saat türüne göre (dosya adının '_' öncesi) 5 dk doğruluğu.
Süre: yalnızca model çıkarımı (FPS, gecikme); ön işleme hariç ayrıca uçtan uca süre de verilir.
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from saat_okuyucu import SaatOkuyucu, dakika_metin
from ortak import dairesel_hata, etiket_satirlari, on_isle

ap = argparse.ArgumentParser()
ap.add_argument("--test-seti", type=Path, required=True)
ap.add_argument("--sonuc", type=Path, required=True)
ap.add_argument("--cpu", action="store_true", help="hızlandırıcı yerine CPU'da çalıştır (karşılaştırma için)")
a = ap.parse_args()

okuyucu = SaatOkuyucu(hizlandirici=not a.cpu)
satirlar = etiket_satirlari(a.test_seti)
print(f"{len(satirlar)} örnek, çalıştırıcı: {okuyucu.calistirici}", flush=True)

# Isınma (ilk çalıştırmalar hızlandırıcıyı hazırlar, ölçüme katılmaz)
ilk = cv2.imread(str(satirlar[0][0]))
for _ in range(3):
    okuyucu.oku(ilk)

kayitlar, gecikme, uctan_uca = [], [], []
for yol, gercek in satirlar:
    img = cv2.imread(str(yol))
    if img is None:
        print("okunamadı:", yol)
        continue
    t0 = time.perf_counter()
    kare = on_isle(img)
    tahmin, ms = okuyucu.oku_hazir(kare)
    uctan_uca.append((time.perf_counter() - t0) * 1000)
    gecikme.append(ms)
    kayitlar.append((yol.name, gercek, tahmin, float(dairesel_hata(tahmin, gercek))))

h = np.array([k[3] for k in kayitlar])
tur = defaultdict(list)
for k in kayitlar:
    tur[k[0].rsplit("_", 1)[0]].append(k[3])
g = np.array(gecikme)
sonuc = {
    "metrik_adi": "dogruluk_5dk_tolerans",
    "metrik_degeri": round(float(np.mean(h <= 5)), 4),
    "fps": round(1000 / float(g.mean()), 1),
    "gecikme_ort_ms": round(float(g.mean()), 2),
    "gecikme_p95_ms": round(float(np.percentile(g, 95)), 2),
    "ornek_sayisi": len(kayitlar),
    "ek_metrikler": {
        "ortalama_mutlak_hata_dk": round(float(h.mean()), 2),
        "medyan_mutlak_hata_dk": round(float(np.median(h)), 2),
        "dogruluk_1dk_tolerans": round(float(np.mean(h <= 1)), 4),
        "dogruluk_15dk_tolerans": round(float(np.mean(h <= 15)), 4),
        "uctan_uca_ort_ms": round(float(np.mean(uctan_uca)), 2),
        **{f"dogruluk_5dk_{t}": round(float(np.mean(np.array(v) <= 5)), 4) for t, v in sorted(tur.items())},
    },
}
a.sonuc.parent.mkdir(parents=True, exist_ok=True)
a.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
with open(a.sonuc.parent / "tahminler.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["dosya_adi", "gercek", "tahmin", "hata_dk"])
    for ad, gr, th, hh in kayitlar:
        w.writerow([ad, dakika_metin(gr), dakika_metin(th), round(hh, 1)])
print(json.dumps(sonuc, ensure_ascii=False, indent=2))
