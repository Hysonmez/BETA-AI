"""test-seti/ -> sonuc.json

test-seti/etiketler.csv: dosya,etiket (+ isteğe bağlı panel,satir,sutun,vurus). Etiket: 0 sağlam, 1 delaminasyon, 2 darbe.
Sesler 16 kHz (veya 44,1 kHz) mono 16-bit WAV; her kayıt bir vuruş içerir.

    python3 degerlendir.py [test_klasoru] [--model model] [--cpu]
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

K = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(K, "src"))
from cikarim import Model  # noqa: E402
from harita import hucre_karari  # noqa: E402
from metrik import rapor  # noqa: E402
from onisleme import ozellik, vurustan_ozellik  # noqa: E402
from veri import coz, oku  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test_seti", nargs="?", default=os.path.join(K, "test-seti"))
    ap.add_argument("--model", default=os.path.join(K, "model"))
    ap.add_argument("--cpu", action="store_true", help="TIDL yerine CPU (karşılaştırma için)")
    ap.add_argument("--hucre-vurus", type=int, default=3, help="Hücre kararındaki vuruş sayısı")
    ap.add_argument("--cikti", default=os.path.join(K, "sonuc.json"))
    a = ap.parse_args()

    with open(os.path.join(a.test_seti, "etiketler.csv"), encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))
    m = Model(a.model, tidl=not a.cpu)
    y, p, sure_on, sure_model, hucreler, vurussuz = [], [], [], [], defaultdict(list), 0
    for r in satirlar:
        ses = oku(os.path.join(a.test_seti, r["dosya"]))
        t0 = time.perf_counter()
        lm, _ = vurustan_ozellik(ses)
        t1 = time.perf_counter()
        if lm is None:          # kayıt vuruş anıyla başlıyorsa: baştan kes
            vurussuz += 1
            lm = ozellik(ses)
        pr = m.olasilik(lm)
        t2 = time.perf_counter()
        sure_on.append((t1 - t0) * 1000)
        sure_model.append((t2 - t1) * 1000)
        et = int(r["etiket"])
        y.append(et)
        p.append(int(pr.argmax()))
        bilgi = coz(r["dosya"])
        if bilgi:
            hucreler[bilgi[:3]].append((bilgi[3], pr, et))

    sonuc = rapor(y, p)
    toplam = np.array(sure_on) + np.array(sure_model)
    cikti = {
        "metrik": "makro F1",
        "deger": sonuc["makro_f1"],
        "hasar_recall": sonuc["hasar_recall"],
        "sinif_f1": sonuc["sinif_f1"],
        "dogruluk": sonuc["dogruluk"],
        "karisiklik_matrisi": sonuc["karisiklik_matrisi"],
        "gecikme_ms": round(float(toplam.mean()), 3),
        "gecikme_ms_onisleme": round(float(np.mean(sure_on)), 3),
        "gecikme_ms_model": round(float(np.mean(sure_model)), 3),
        "fps": round(float(1000 / max(toplam.mean(), 1e-6)), 1),
        "ornek_sayisi": len(y),
        "vurus_algilanamayan": vurussuz,
        "hizlandirici": m.saglayici,
    }
    if hucreler:
        dogru = 0
        for v in hucreler.values():
            v = sorted(v, key=lambda t: t[0])[: a.hucre_vurus]
            dogru += hucre_karari([t[1] for t in v])[0] == v[0][2]
        cikti["hucre_harita_dogrulugu"] = round(dogru / len(hucreler), 4)
        cikti["hucre_sayisi"] = len(hucreler)
    if os.path.exists(os.path.join(a.test_seti, "SENTETIK.txt")):
        cikti["uyari"] = "SENTETIK test seti - gercek sonuc degil"
    with open(a.cikti, "w", encoding="utf-8") as f:
        json.dump(cikti, f, indent=2, ensure_ascii=False)
    print(json.dumps(cikti, ensure_ascii=False))


if __name__ == "__main__":
    main()
