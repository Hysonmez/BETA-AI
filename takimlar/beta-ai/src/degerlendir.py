#!/usr/bin/env python3
"""test-seti/ üzerinde OxiGuard'ı çalıştırır ve sonuc.json yazar.

Ana metrik: makro F1 (4 sınıf). Ek: ikili spoofing tespiti (temiz / saldırı) için kesinlik,
duyarlılık, F1 ve yanlış alarm oranı; sınıf başına F1; doğruluk.

    python3 src/degerlendir.py --test-seti test-seti --sonuc sonuc.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cikarim import oturum_ac  # noqa: E402
from ozellik import model_girdisi  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--test-seti", type=Path, required=True)
    p.add_argument("--sonuc", type=Path, required=True)
    p.add_argument("--model", type=Path, default=Path(__file__).resolve().parents[1] / "model" / "oxiguard.onnx")
    a = p.parse_args()

    siniflar = [s.strip() for s in (a.test_seti / "siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    satirlar = (a.test_seti / "etiketler.csv").read_text(encoding="utf-8").splitlines()[1:]
    ot, saglayici = oturum_ac(a.model)
    giris = ot.get_inputs()[0].name

    gercek, tahmin, sureler = [], [], []
    for satir in satirlar:
        ad, sinif = satir.strip().split(",")
        pencere = np.loadtxt(a.test_seti / "ornekler" / ad, delimiter=",", skiprows=1, dtype=np.float32)
        t0 = time.perf_counter()
        x = model_girdisi([pencere])           # öznitelik çıkarımı (CPU) dahil uçtan uca süre
        logit = ot.run(None, {giris: x})[0][0]
        sureler.append((time.perf_counter() - t0) * 1000.0)
        gercek.append(siniflar.index(sinif))
        tahmin.append(int(np.argmax(logit)))

    g, t = np.array(gercek), np.array(tahmin)
    f1 = {}
    for c, ad in enumerate(siniflar):
        tp, fp, fn = np.sum((t == c) & (g == c)), np.sum((t == c) & (g != c)), np.sum((t != c) & (g == c))
        f1[ad] = float(2 * tp / max(2 * tp + fp + fn, 1))
    gs, ts = g != 0, t != 0
    tp, fp, fn = np.sum(gs & ts), np.sum(~gs & ts), np.sum(gs & ~ts)
    kesinlik, duyarlilik = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    isinma = sureler[3:] if len(sureler) > 10 else sureler
    sonuc = {
        "metrik_adi": "makro_F1",
        "metrik_degeri": round(float(np.mean(list(f1.values()))), 4),
        "fps": round(1000.0 / float(np.mean(isinma)), 1),
        "gecikme_ort_ms": round(float(np.mean(isinma)), 3),
        "gecikme_p95_ms": round(float(np.percentile(isinma, 95)), 3),
        "ornek_sayisi": len(g),
        "ek_metrikler": {
            "dogruluk": round(float(np.mean(g == t)), 4),
            "spoof_kesinlik": round(float(kesinlik), 4),
            "spoof_duyarlilik": round(float(duyarlilik), 4),
            "spoof_F1": round(float(2 * kesinlik * duyarlilik / max(kesinlik + duyarlilik, 1e-9)), 4),
            "yanlis_alarm_orani": round(float(np.sum(~gs & ts) / max(np.sum(~gs), 1)), 4),
            **{f"F1_{k}": round(v, 4) for k, v in f1.items()},
            "saglayici": saglayici,
        },
    }
    a.sonuc.parent.mkdir(parents=True, exist_ok=True)
    a.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
