"""test-seti/ uzerinde IHA tespitini olcer ve sonuc.json yazar (olcum/calistir.py icin).

Model kartin hizlandiricisinda (TIDL, C7x/MMA) calisir; artifacts/ yoksa ya da TIDL bulunamazsa
islemcide calisir ve bu durum sonuc.json'daki ek_metrikler.hizlandirici alaninda 0 olarak gorunur.

Metrik: mAP@0.5 (tek sinif "iha"), kesintisiz (all-point) enterpolasyonlu ortalama kesinlik.
Ek: esik 0.35'te (ucusta kullanilan) kesinlik, duyarlilik, F1.
Sure: kare basina on isleme + hizlandiricida calistirma + kutu cozme + NMS (ucustaki ile ayni yol).

  python3 degerlendir.py --test-seti T --sonuc sonuc.json --model model.onnx --artifacts artifacts
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_calistir import Model  # noqa: E402

UCUS_ESIGI = 0.35


def etiket_oku(yol, w, h):
    kutular = []
    if os.path.exists(yol):
        for satir in open(yol, encoding="utf-8"):
            p = satir.split()
            if len(p) == 5:
                cx, cy, bw, bh = (float(v) for v in p[1:])
                kutular.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.array(kutular, np.float64).reshape(-1, 4)


def iou(a, b):
    """a: (4,), b: (n,4) -> (n,)"""
    g = np.minimum(a[2:], b[:, 2:]) - np.maximum(a[:2], b[:, :2])
    kes = g.clip(0).prod(1)
    return kes / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - kes + 1e-9)


def eslestir(tahmin, gercek, esik_iou=0.5):
    """Skora gore sirali tahminleri gercek kutularla eslestirir: [(skor, dogru_mu), ...]"""
    kullanildi = np.zeros(len(gercek), bool)
    sonuc = []
    for t in sorted(tahmin, key=lambda k: -k[4]):
        dogru = False
        if len(gercek):
            o = iou(np.array(t[:4]), gercek)
            o[kullanildi] = -1
            j = int(o.argmax())
            if o[j] >= esik_iou:
                kullanildi[j] = dogru = True
        sonuc.append((t[4], dogru))
    return sonuc


def ortalama_kesinlik(kayit, toplam_gercek):
    if not kayit or not toplam_gercek:
        return 0.0
    kayit.sort(key=lambda k: -k[0])
    dogru = np.cumsum([k[1] for k in kayit])
    yanlis = np.cumsum([not k[1] for k in kayit])
    duyar = dogru / toplam_gercek
    kesin = dogru / np.maximum(dogru + yanlis, 1e-9)
    r = np.concatenate([[0.0], duyar, [1.0]])
    p = np.concatenate([[1.0], kesin, [0.0]])
    p = np.flip(np.maximum.accumulate(np.flip(p)))
    i = np.nonzero(r[1:] != r[:-1])[0]
    return float(np.sum((r[i + 1] - r[i]) * p[i + 1]))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--test-seti", required=True)
    a.add_argument("--sonuc", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--artifacts", default="")
    a = a.parse_args()
    artifacts = os.path.abspath(a.artifacts) if a.artifacts else None
    model = Model(os.path.abspath(a.model), artifacts)
    print("model:", model.donanim, "| giris %dx%d" % (model.w, model.h), flush=True)

    resimler = sorted(glob.glob(os.path.join(a.test_seti, "goruntuler", "*")))
    resimler = [r for r in resimler if r.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
    if not resimler:
        raise SystemExit("test-seti/goruntuler bos")
    kayit, toplam_gercek, sureler = [], 0, []
    dogru35 = yanlis35 = 0
    for i, yol in enumerate(resimler):
        kare = cv2.imread(yol)
        if kare is None:
            raise SystemExit("okunamadi: " + yol)
        h, w = kare.shape[:2]
        ad = os.path.splitext(os.path.basename(yol))[0]
        gercek = etiket_oku(os.path.join(a.test_seti, "etiketler", ad + ".txt"), w, h)
        t = time.perf_counter()
        tahmin = model.bul(kare, 0.01)  # mAP icin dusuk esik
        sureler.append(time.perf_counter() - t)
        e = eslestir(tahmin, gercek)
        kayit += e
        toplam_gercek += len(gercek)
        dogru35 += sum(1 for s, d in e if s >= UCUS_ESIGI and d)
        yanlis35 += sum(1 for s, d in e if s >= UCUS_ESIGI and not d)
        if (i + 1) % 100 == 0:
            print(i + 1, "/", len(resimler), flush=True)

    ap = ortalama_kesinlik(kayit, toplam_gercek)
    s = np.array(sureler[3:] if len(sureler) > 10 else sureler) * 1000  # ilk kareler isinma
    kesin = dogru35 / max(dogru35 + yanlis35, 1)
    duyar = dogru35 / max(toplam_gercek, 1)
    sonuc = {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": round(ap, 4),
        "fps": round(1000 / float(s.mean()), 2),
        "gecikme_ort_ms": round(float(s.mean()), 2),
        "gecikme_p95_ms": round(float(np.percentile(s, 95)), 2),
        "ornek_sayisi": len(resimler),
        "ek_metrikler": {
            "kesinlik_esik035": round(kesin, 4),
            "duyarlilik_esik035": round(duyar, 4),
            "f1_esik035": round(2 * kesin * duyar / max(kesin + duyar, 1e-9), 4),
            "gercek_iha_sayisi": toplam_gercek,
            "hizlandirici": 1 if model.donanim == "hizlandirici" else 0,
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.sonuc)), exist_ok=True)
    json.dump(sonuc, open(a.sonuc, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(json.dumps(sonuc, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
