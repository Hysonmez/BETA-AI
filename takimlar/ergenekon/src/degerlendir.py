#!/usr/bin/env python3
"""test-seti/ üzerinde araç tipi modelini çalıştırır ve sonuc.json yazar (olcum/README.md biçimi).

  python3 src/degerlendir.py --test-seti test-seti --sonuc cikti/sonuc.json

Test seti biçimi (T3 Test Seti Biçimleri, nesne tespiti):
  siniflar.txt, goruntuler/<ad>.jpg|png, etiketler/<ad>.txt (YOLO: sınıf xc yc w h, 0-1 arası)

Metrik: mAP@0.5 (Ultralytics doğrulama yöntemiyle aynı: güven 0.001, NMS IoU 0.7, çoklu etiket).
Süre: her görüntü için ön işleme + hızlandırıcıda çıkarım + son işleme (canlı kullanımdaki eşiklerle),
diskten okuma hariç. İlk 3 çalıştırma ısınma için ölçülmez.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arac_tipi import (AracTipiModeli, SINIFLAR, coz, geri_olcekle, nms, on_isle)  # noqa: E402
from metrik import TespitMetrigi  # noqa: E402

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
GORUNTU_UZANTILARI = (".jpg", ".jpeg", ".png")


def goruntu_oku(yol):
    import cv2

    img = cv2.imread(str(yol), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"görüntü okunamadı: {yol}")
    return img


def etiket_oku(yol, w, h):
    """YOLO etiketi -> (N, 5) [sınıf, x1, y1, x2, y2] piksel koordinatlarında."""
    if not yol.exists():
        return np.zeros((0, 5))
    satirlar = [s.split() for s in yol.read_text(encoding="utf-8").splitlines() if s.strip()]
    if not satirlar:
        return np.zeros((0, 5))
    e = np.array(satirlar, dtype=np.float64)
    c, xc, yc, bw, bh = e[:, 0], e[:, 1] * w, e[:, 2] * h, e[:, 3] * w, e[:, 4] * h
    return np.stack([c, xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2], axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-seti", default=str(TAKIM_DIZINI / "test-seti"))
    ap.add_argument("--sonuc", required=True, help="Yazılacak sonuc.json")
    ap.add_argument("--model", default=str(TAKIM_DIZINI / "model" / "arac_tipi_yolo26m_640_tidl.onnx"))
    ap.add_argument("--artifacts", default=str(TAKIM_DIZINI / "model" / "artifacts"))
    ap.add_argument("--cpu", action="store_true", help="Hızlandırıcı yerine yalnız CPU (karşılaştırma için)")
    ap.add_argument("--canli-guven", type=float, default=0.35, help="Süre ölçümündeki canlı kullanım eşiği")
    ap.add_argument("--adet", type=int, default=0,
                    help="Yalnızca ilk N görüntü (0: hepsi; ör. yavaş --cpu karşılaştırması için)")
    a = ap.parse_args()

    test = Path(a.test_seti)
    siniflar = [s.strip() for s in (test / "siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    if siniflar != SINIFLAR:
        raise SystemExit(f"siniflar.txt model sınıflarıyla aynı sırada olmalı: {SINIFLAR}")
    goruntuler = sorted(p for p in (test / "goruntuler").iterdir() if p.suffix.lower() in GORUNTU_UZANTILARI)
    if not goruntuler:
        raise SystemExit("test-seti/goruntuler boş")
    if a.adet > 0:
        goruntuler = goruntuler[: a.adet]

    model = AracTipiModeli(a.model, artifacts=a.artifacts, yalniz_cpu=a.cpu)
    print(f"model: {Path(a.model).name} | çalışma yeri: {model.hizlandirici} | {len(goruntuler)} görüntü", flush=True)

    ilk = goruntu_oku(goruntuler[0])
    for _ in range(3):  # ısınma
        model.ham(on_isle(ilk)[0])

    metrik = TespitMetrigi(SINIFLAR)
    on_ms, cik_ms, son_ms, top_ms = [], [], [], []
    tahmin_kaydi = {}
    for i, yol in enumerate(goruntuler):
        img = goruntu_oku(yol)
        t0 = time.perf_counter()
        x, oran, dolgu = on_isle(img)
        t1 = time.perf_counter()
        ham = model.ham(x)
        t2 = time.perf_counter()
        tahmin = coz(ham)
        canli = geri_olcekle(nms(tahmin, guven=a.canli_guven, iou=0.7), oran, dolgu, img.shape)
        t3 = time.perf_counter()
        # mAP için Ultralytics doğrulama ayarları (süreye dahil edilmez)
        dogrulama = geri_olcekle(nms(tahmin, guven=0.001, iou=0.7, coklu_etiket=True), oran, dolgu, img.shape)
        gercek = etiket_oku(test / "etiketler" / (yol.stem + ".txt"), img.shape[1], img.shape[0])
        metrik.ekle(dogrulama, gercek)
        on_ms.append((t1 - t0) * 1e3)
        cik_ms.append((t2 - t1) * 1e3)
        son_ms.append((t3 - t2) * 1e3)
        top_ms.append((t3 - t0) * 1e3)
        tahmin_kaydi[yol.name] = [[round(float(v), 2) for v in d[:4]] + [round(float(d[4]), 4), SINIFLAR[int(d[5])]]
                                  for d in canli]
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(goruntuler)} | ort. {np.mean(top_ms):.1f} ms/görüntü", flush=True)

    ozet = metrik.ozet()
    top = np.array(top_ms)
    sonuc = {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": round(ozet["mAP50"], 4),
        "fps": round(1000.0 / float(top.mean()), 2),
        "gecikme_ort_ms": round(float(top.mean()), 2),
        "gecikme_p95_ms": round(float(np.percentile(top, 95)), 2),
        "ornek_sayisi": len(goruntuler),
        "ek_metrikler": {
            "mAP@0.5:0.95": round(ozet["mAP50_95"], 4),
            "kesinlik": round(ozet["kesinlik"], 4),
            "duyarlilik": round(ozet["duyarlilik"], 4),
            **{f"AP50_{k}": round(v, 4) for k, v in ozet["sinif_ap50"].items()},
            "cikarim_ort_ms": round(float(np.mean(cik_ms)), 2),
            "on_isleme_ort_ms": round(float(np.mean(on_ms)), 2),
            "son_isleme_ort_ms": round(float(np.mean(son_ms)), 2),
            "hizlandirici_kullanildi": 0 if model.hizlandirici == "CPU" else 1,
            "etiket_sayisi": ozet["etiket_sayisi"],
        },
    }
    Path(a.sonuc).parent.mkdir(parents=True, exist_ok=True)
    Path(a.sonuc).write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    (Path(a.sonuc).parent / "tahminler.json").write_text(
        json.dumps(tahmin_kaydi, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
