#!/usr/bin/env python3
"""Çatlak Radarı - test-seti/ üzerinde değerlendirme (jürinin çalıştırdığı kod).

Her görüntüyü modele verir, tahmin maskesini gerçek maskeyle karşılaştırır ve
$CIKTI_DIZINI/sonuc.json dosyasına çatlak IoU (ana metrik), F1, precision, recall,
FPS ve gecikmeyi yazar. Değerlendirme modelin giriş çözünürlüğünde (768x432) yapılır;
gerçek maskeler eğitimdeki gibi kaplama oranı eşiğiyle (0,25) küçültülür.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ortak  # noqa: E402
from ortak import oturum_ac, onisleme, tahmin_al  # noqa: E402


def maske_hazirla(yol: Path) -> np.ndarray:
    m = cv2.imread(str(yol), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise ValueError(f"maske okunamadı: {yol}")
    yok = cv2.resize((m == 255).astype(np.uint8), (ortak.GIRIS_W, ortak.GIRIS_H), interpolation=cv2.INTER_NEAREST) > 0
    kap = cv2.resize((m == 1).astype(np.float32), (ortak.GIRIS_W, ortak.GIRIS_H), interpolation=cv2.INTER_AREA)
    out = (kap >= 0.25).astype(np.uint8)
    out[yok & (out == 0)] = 255
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--test-seti", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--artifacts", required=True)
    p.add_argument("--cikti", required=True)
    p.add_argument("--isinma", type=int, default=5)
    p.add_argument("--cekirdek", type=int, default=None, help="C7x çekirdeği (1 ya da 2); boş = varsayılan")
    p.add_argument("--cpu", action="store_true", help="Karşılaştırma için yalnız CPU")
    a = p.parse_args()

    ts, cikti = Path(a.test_seti), Path(a.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    (cikti / "tahminler").mkdir(exist_ok=True)
    gor = sorted(f for f in (ts / "goruntuler").iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not gor:
        print(f"HATA: {ts / 'goruntuler'} boş", file=sys.stderr)
        return 1

    oturum, giris, tur = oturum_ac(a.model, a.artifacts, a.cekirdek, a.cpu)
    print(f"Çalıştırıcı: {tur} | {len(gor)} görüntü | giriş {ortak.GIRIS_W}x{ortak.GIRIS_H}")

    x0 = onisleme(cv2.imread(str(gor[0])))
    for _ in range(a.isinma):
        oturum.run(None, {giris: x0})

    tp = fp = fn = 0
    cikarim_ms, uctan_uca_ms, detay = [], [], []
    for g in gor:
        t0 = time.perf_counter()
        img = cv2.imread(str(g), cv2.IMREAD_COLOR)
        x = onisleme(img)
        t1 = time.perf_counter()
        y = oturum.run(None, {giris: x})[0]
        t2 = time.perf_counter()
        tah = tahmin_al(y)
        uctan_uca_ms.append((time.perf_counter() - t0) * 1000)
        cikarim_ms.append((t2 - t1) * 1000)

        m = maske_hazirla(ts / "maskeler" / f"{g.stem}.png")
        gec = m != 255
        a_tp = int(((tah == 1) & (m == 1) & gec).sum())
        a_fp = int(((tah == 1) & (m == 0) & gec).sum())
        a_fn = int(((tah == 0) & (m == 1) & gec).sum())
        tp, fp, fn = tp + a_tp, fp + a_fp, fn + a_fn
        detay.append({"goruntu": g.name, "iou": round(a_tp / max(a_tp + a_fp + a_fn, 1), 4),
                      "tp": a_tp, "fp": a_fp, "fn": a_fn, "cikarim_ms": round(cikarim_ms[-1], 2)})
        cv2.imwrite(str(cikti / "tahminler" / f"{g.stem}.png"), tah)

    iou = tp / max(tp + fp + fn, 1)
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    f1 = 2 * pr * rc / max(pr + rc, 1e-9)
    c = np.array(cikarim_ms)
    sonuc = {
        "metrik_adi": "catlak_IoU",
        "metrik_degeri": round(iou, 4),
        "fps": round(1000.0 / float(np.mean(uctan_uca_ms)), 2),
        "gecikme_ort_ms": round(float(c.mean()), 2),
        "gecikme_p95_ms": round(float(np.percentile(c, 95)), 2),
        "ornek_sayisi": len(gor),
        "ek_metrikler": {
            "F1": round(f1, 4), "precision": round(pr, 4), "recall": round(rc, 4),
            "uctan_uca_ort_ms": round(float(np.mean(uctan_uca_ms)), 2),
            "hizlandirici_kullanildi": 1 if tur == "TIDL" else 0,
        },
    }
    (cikti / "sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    (cikti / "detay.json").write_text(json.dumps(detay, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
