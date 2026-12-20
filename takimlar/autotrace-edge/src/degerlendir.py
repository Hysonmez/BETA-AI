#!/usr/bin/env python3
"""test-seti/ üzerinde insan tespit modelini çalıştırıp sonuc.json yazar.

Metrik: tek sınıf (insan) için mAP@0.5 (COCO tarzı 101 noktalı AP, IoU >= 0.5).
Test seti biçimi: goruntuler/*.jpg + etiketler/*.txt (YOLO, sınıf 0 = insan), siniflar.txt.
Gecikme: görüntü okuma + ön işleme + çıkarım + son işleme (uçtan uca, görüntü başına).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

METRIK_ADI = "mAP@0.5"
IOU_ESIGI = 0.5
DEGERLENDIRME_ESIGI = 0.05  # mAP için düşük skor eşiği
UYGULAMA_ESIGI = 0.3       # precision/recall/F1 ve canlı uygulama eşiği
ISINMA_SAYISI = 3        # ilk çalıştırmalar gecikme ölçümüne katılmaz


def ornekleri_bul(test_seti: Path) -> list[Path]:
    """Girdi örneklerini döndürür. Test Seti Biçimleri sayfasındaki klasörlere bakar."""
    for ad in ("goruntuler", "girdi", "ornekler"):
        klasor = test_seti / ad
        if klasor.is_dir():
            return sorted(p for p in klasor.rglob("*")
                          if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return sorted(p for p in test_seti.rglob("*")
                  if p.is_file() and p.name not in ("README.md", "siniflar.txt", "etiketler.csv"))


def modeli_yukle(model_dizini: Path):
    from tespit import InsanDedektoru
    model = InsanDedektoru(model_dizini, esik=DEGERLENDIRME_ESIGI)
    print(f"model: {model.model_yolu} | sağlayıcı: {model.saglayici} | parça: {model.parca} | artifacts: {model.artifacts}", flush=True)
    return model


def tahmin_et(model, ornek: Path):
    """Ön işleme + çıkarım + son işleme. Dönüş: (görüntü yüksekliği, genişliği, kutular (N,5))."""
    from tespit import goruntu_oku
    img = goruntu_oku(ornek)
    return img.shape[0], img.shape[1], model.tespit_et(img)


def etiketleri_oku(etiket_yolu: Path, h: int, w: int) -> np.ndarray:
    """YOLO etiketlerinden insan kutularını piksel x1,y1,x2,y2 olarak döndürür."""
    kutular = []
    if etiket_yolu.is_file():
        for satir in etiket_yolu.read_text(encoding="utf-8").splitlines():
            p = satir.split()
            if len(p) != 5 or int(p[0]) != 0:
                continue
            cx, cy, bw, bh = (float(x) for x in p[1:])
            kutular.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.asarray(kutular, dtype=np.float32).reshape(-1, 4)


def iou(kutu: np.ndarray, kutular: np.ndarray) -> np.ndarray:
    x1 = np.maximum(kutu[0], kutular[:, 0]); y1 = np.maximum(kutu[1], kutular[:, 1])
    x2 = np.minimum(kutu[2], kutular[:, 2]); y2 = np.minimum(kutu[3], kutular[:, 3])
    kesisim = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (kutu[2] - kutu[0]) * (kutu[3] - kutu[1])
    b = (kutular[:, 2] - kutular[:, 0]) * (kutular[:, 3] - kutular[:, 1])
    return kesisim / np.maximum(a + b - kesisim, 1e-9)


def eslestir(tahminler: list, gercekler: list, iou_esigi: float = IOU_ESIGI):
    """Tüm tahminleri skora göre sıralayıp açgözlü eşleştirir. Dönüş: (skorlar, dogru_mu, toplam_gercek)."""
    kayitlar = []  # (skor, görüntü no, kutu)
    for i, d in enumerate(tahminler):
        for k in d:
            kayitlar.append((float(k[4]), i, k[:4]))
    kayitlar.sort(key=lambda x: -x[0])
    kullanildi = [np.zeros(len(g), dtype=bool) for g in gercekler]
    skorlar, dogru = [], []
    for skor, i, kutu in kayitlar:
        g = gercekler[i]
        tp = False
        if len(g):
            ious = iou(kutu, g)
            ious[kullanildi[i]] = -1
            j = int(np.argmax(ious))
            if ious[j] >= iou_esigi:
                kullanildi[i][j] = True
                tp = True
        skorlar.append(skor); dogru.append(tp)
    return np.asarray(skorlar), np.asarray(dogru, dtype=bool), sum(len(g) for g in gercekler)


def ortalama_kesinlik(dogru: np.ndarray, toplam_gercek: int) -> float:
    """COCO tarzı 101 noktalı enterpolasyonlu AP (tek sınıf olduğundan AP = mAP)."""
    if toplam_gercek == 0:
        return 0.0
    tp = np.cumsum(dogru); fp = np.cumsum(~dogru)
    geri = tp / toplam_gercek
    kes = tp / np.maximum(tp + fp, 1e-9)
    kes = np.maximum.accumulate(kes[::-1])[::-1] if kes.size else kes
    noktalar = np.linspace(0, 1, 101)
    idx = np.searchsorted(geri, noktalar, side="left")
    return float(np.mean([kes[i] if i < kes.size else 0.0 for i in idx]))


def metrik_hesapla(test_seti: Path, ornekler: list[Path], tahminler: list) -> tuple[float, dict[str, float]]:
    etiket_dizini = test_seti / "etiketler"
    gercekler, dets = [], []
    for ornek, (h, w, d) in zip(ornekler, tahminler):
        gercekler.append(etiketleri_oku(etiket_dizini / (ornek.stem + ".txt"), h, w))
        dets.append(d)
    skorlar, dogru, toplam = eslestir(dets, gercekler)
    ap50 = ortalama_kesinlik(dogru, toplam)
    secili = skorlar >= UYGULAMA_ESIGI
    tp = int(dogru[secili].sum()); fp = int(secili.sum()) - tp
    kesinlik = tp / max(tp + fp, 1)
    duyarlilik = tp / max(toplam, 1)
    f1 = 2 * kesinlik * duyarlilik / max(kesinlik + duyarlilik, 1e-9)
    return ap50, {
        f"precision@{UYGULAMA_ESIGI}": round(kesinlik, 6),
        f"recall@{UYGULAMA_ESIGI}": round(duyarlilik, 6),
        f"f1@{UYGULAMA_ESIGI}": round(f1, 6),
        "gercek_insan_sayisi": float(toplam),
        "tahmin_sayisi": float(len(skorlar)),
    }


def yuzdelik(degerler: list[float], oran: float) -> float:
    sirali = sorted(degerler)
    k = (len(sirali) - 1) * oran
    alt, ust = math.floor(k), math.ceil(k)
    return sirali[alt] + (sirali[ust] - sirali[alt]) * (k - alt)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", type=Path, required=True)
    ap.add_argument("--model-dizini", type=Path, required=True)
    ap.add_argument("--sonuc", type=Path, required=True)
    a = ap.parse_args()

    ornekler = ornekleri_bul(a.test_seti)
    if not ornekler:
        raise SystemExit(f"test-seti boş: {a.test_seti}")
    model = modeli_yukle(a.model_dizini)

    for ornek in ornekler[:ISINMA_SAYISI]:
        tahmin_et(model, ornek)

    tahminler, gecikmeler_ms = [], []
    baslangic = time.perf_counter()
    for ornek in ornekler:
        t0 = time.perf_counter()
        tahminler.append(tahmin_et(model, ornek))
        gecikmeler_ms.append((time.perf_counter() - t0) * 1000.0)
    toplam_sn = time.perf_counter() - baslangic

    metrik_degeri, ek = metrik_hesapla(a.test_seti, ornekler, tahminler)
    sonuc = {
        "metrik_adi": METRIK_ADI,
        "metrik_degeri": round(float(metrik_degeri), 6),
        "fps": round(len(ornekler) / toplam_sn, 3) if toplam_sn > 0 else None,
        "gecikme_ort_ms": round(statistics.fmean(gecikmeler_ms), 3),
        "gecikme_p95_ms": round(yuzdelik(gecikmeler_ms, 0.95), 3),
        "ornek_sayisi": len(ornekler),
    }
    if ek:
        sonuc["ek_metrikler"] = {k: float(v) for k, v in ek.items()}
    sonuc = {k: v for k, v in sonuc.items() if v is not None}

    a.sonuc.parent.mkdir(parents=True, exist_ok=True)
    a.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
