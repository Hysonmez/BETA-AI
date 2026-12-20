"""test-seti/ üzerinde direk + izolatör tespitini çalıştırır ve sonuc.json yazar.

Metrik: mAP@0.5 = AP@0.5(direk) ve AP@0.5(izolator) ortalaması. Her sınıfın AP'si yalnız o
sınıfın tam etiketli olduğu karelerde hesaplanır (test-seti/etiketli_siniflar.json).
Gecikme, bir kare için ön işleme + 5 ağ çalıştırması (1 direk + 4 izolatör karosu) + son işlemedir.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cikarim import Hattat, goruntu_oku  # noqa: E402

IOU_ESIGI = 0.5


def etiket_oku(yol: Path, W: int, H: int):
    kutular = []
    if yol.exists():
        for satir in yol.read_text().split("\n"):
            p = satir.split()
            if len(p) == 5:
                c, cx, cy, w, h = int(p[0]), *(float(v) for v in p[1:])
                kutular.append((c, (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
    return kutular


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    k = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return k / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - k + 1e-9)


def ap50(tahminler, gercekler):
    """VOC tarzı (tüm noktalar) AP. tahminler: [(kare, skor, kutu)], gercekler: {kare: [kutu]}."""
    toplam = sum(len(v) for v in gercekler.values())
    if toplam == 0:
        return float("nan"), 0, 0
    kullanildi = {k: [False] * len(v) for k, v in gercekler.items()}
    tp, fp = [], []
    for kare, _, kutu in sorted(tahminler, key=lambda t: -t[1]):
        adaylar = gercekler.get(kare, [])
        en_iyi, j_en = 0.0, -1
        for j, g in enumerate(adaylar):
            o = iou(kutu, g)
            if o > en_iyi:
                en_iyi, j_en = o, j
        if en_iyi >= IOU_ESIGI and not kullanildi[kare][j_en]:
            kullanildi[kare][j_en] = True
            tp.append(1); fp.append(0)
        else:
            tp.append(0); fp.append(1)
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    recall = tp / toplam
    precision = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[1.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])), int(tp[-1]) if len(tp) else 0, toplam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", required=True)
    ap.add_argument("--model-dizini", required=True)
    ap.add_argument("--sonuc", required=True)
    ap.add_argument("--tahminler", default=None)
    ap.add_argument("--cpu", action="store_true", help="hızlandırıcı yerine CPU ile çalıştır (karşılaştırma için)")
    ap.add_argument("--isinma", type=int, default=3, help="süre ölçümüne katılmayan ısınma karesi")
    a = ap.parse_args()

    test = Path(a.test_seti)
    siniflar = [s.strip() for s in (test / "siniflar.txt").read_text(encoding="utf-8").split("\n") if s.strip()]
    etiketli = json.loads((test / "etiketli_siniflar.json").read_text(encoding="utf-8"))
    kareler = sorted((test / "goruntuler").glob("*.jpg"))

    hattat = Hattat(Path(a.model_dizini), cpu_zorla=a.cpu)
    print(f"TIDL (C7x) etkin: {hattat.tidl_aktif} | kare: {len(kareler)}", flush=True)

    tahmin = {c: [] for c in range(len(siniflar))}
    gercek = {c: {} for c in range(len(siniflar))}
    sureler, kayit = [], {}
    try:
        for i, yol in enumerate(kareler):
            ad = yol.stem
            bas = time.perf_counter()
            img = goruntu_oku(yol)
            sonuc = hattat.tespit(img)
            sure = (time.perf_counter() - bas) * 1000
            if i >= a.isinma:
                sureler.append(sure)
            H, W = img.shape[:2]
            for c, x1, y1, x2, y2 in etiket_oku(test / "etiketler" / f"{ad}.txt", W, H):
                gercek[c].setdefault(ad, []).append((x1, y1, x2, y2))
            for c, s in enumerate(siniflar):
                if s in etiketli.get(ad, []):
                    gercek[c].setdefault(ad, gercek[c].get(ad, []))
            for x1, y1, x2, y2, skor, c in sonuc:
                if siniflar[c] in etiketli.get(ad, []):
                    tahmin[c].append((ad, skor, (x1, y1, x2, y2)))
            kayit[ad] = [[round(v, 1) for v in r[:4]] + [round(r[4], 4), siniflar[r[5]]] for r in sonuc]
    finally:
        direk_ms = float(np.mean(hattat.direk.sureler)) if hattat.direk.sureler else 0.0
        izo_ms = float(np.mean(hattat.izolator.sureler)) if hattat.izolator.sureler else 0.0
        tidl = hattat.tidl_aktif
        hattat.kapat()
        hattat = None
        gc.collect()

    ek, aplar = {}, []
    for c, s in enumerate(siniflar):
        deger, bulunan, toplam = ap50(tahmin[c], gercek[c])
        ek[f"AP50_{s}"] = round(deger, 4)
        ek[f"recall_{s}"] = round(bulunan / toplam, 4) if toplam else 0.0
        ek[f"kutu_sayisi_{s}"] = toplam
        aplar.append(deger)
    ort = float(np.nanmean(aplar))
    gecikme = np.array(sureler) if sureler else np.array([0.0])
    ek.update({"tidl_aktif": int(tidl), "direk_ag_ms": round(direk_ms, 2), "izolator_karo_ag_ms": round(izo_ms, 2)})
    sonuc = {
        "metrik_adi": "mAP@0.5 (direk ve izolator ortalamasi)",
        "metrik_degeri": round(ort, 4),
        "fps": round(1000.0 / float(gecikme.mean()), 2) if gecikme.mean() > 0 else 0.0,
        "gecikme_ort_ms": round(float(gecikme.mean()), 2),
        "gecikme_p95_ms": round(float(np.percentile(gecikme, 95)), 2),
        "ornek_sayisi": len(kareler),
        "ek_metrikler": ek,
    }
    Path(a.sonuc).write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    if a.tahminler:
        Path(a.tahminler).write_text(json.dumps(kayit, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
