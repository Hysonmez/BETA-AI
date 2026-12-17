"""test-seti/ üzerinde modeli çalıştırır ve sonuc.json yazar.

Test seti biçimi (Test Seti Biçimleri, regresyon):
    test-seti/ornekler/<dosya>.jpg
    test-seti/etiketler.csv   başlık: dosya_adi,deger   (deger = güç kaybı, yüzde)

Kullanım:
    python3 src/degerlendir.py --test-seti test-seti --model model --sonuc sonuc.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cikarim import Tahminci  # noqa: E402
from onisleme import goruntu_oku, tensore_cevir  # noqa: E402

ISINMA = 10  # ölçüme katılmayan ilk çalıştırma sayısı
ESIK = 10.0  # yüzde; bu kaybın üstü "temizlik önerilir"


def etiketleri_oku(test_seti: Path) -> list[tuple[str, float]]:
    with open(test_seti / "etiketler.csv", encoding="utf-8", newline="") as f:
        return [(r["dosya_adi"], float(r["deger"])) for r in csv.DictReader(f)]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--test-seti", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--sonuc", type=Path, required=True)
    p.add_argument("--cpu", action="store_true", help="TIDL yerine CPU (karşılaştırma için)")
    args = p.parse_args()

    ornekler = etiketleri_oku(args.test_seti)
    if not ornekler:
        print("HATA: etiketler.csv boş", file=sys.stderr)
        return 1

    tahminci = Tahminci(args.model, cpu_zorla=args.cpu)
    try:
        ilk = tensore_cevir(goruntu_oku(args.test_seti / "ornekler" / ornekler[0][0]))
        for _ in range(ISINMA):
            tahminci.tahmin(ilk)

        gercek, tahmin, sureler_ms = [], [], []
        for dosya, deger in ornekler:
            t0 = time.perf_counter()
            tensor = tensore_cevir(goruntu_oku(args.test_seti / "ornekler" / dosya))
            y = tahminci.tahmin(tensor)
            sureler_ms.append((time.perf_counter() - t0) * 1000)
            gercek.append(deger)
            tahmin.append(y)
        tidl = tahminci.tidl
    finally:
        tahminci.kapat()

    g, t = np.array(gercek), np.array(tahmin)
    hata = np.abs(t - g)
    sureler = np.array(sureler_ms)
    yuksek = g >= ESIK
    ss_res, ss_tot = float(((t - g) ** 2).sum()), float(((g - g.mean()) ** 2).sum())

    ek = {
        "rmse": float(np.sqrt(((t - g) ** 2).mean())),
        "r2": 1 - ss_res / ss_tot if ss_tot > 0 else 0.0,
        "mae_kayip_10_ustu": float(hata[yuksek].mean()) if yuksek.any() else 0.0,
        "mae_kayip_10_alti": float(hata[~yuksek].mean()) if (~yuksek).any() else 0.0,
        "temizlik_karari_dogrulugu": float(((t >= ESIK) == yuksek).mean()),
        "tidl_kullanildi": 1.0 if tidl else 0.0,
    }
    sonuc = {
        "metrik_adi": "MAE (güç kaybı, yüzde puan; düşük daha iyi)",
        "metrik_degeri": round(float(hata.mean()), 4),
        "fps": round(1000.0 / float(sureler.mean()), 2),
        "gecikme_ort_ms": round(float(sureler.mean()), 3),
        "gecikme_p95_ms": round(float(np.percentile(sureler, 95)), 3),
        "ornek_sayisi": len(ornekler),
        "ek_metrikler": {k: round(v, 4) for k, v in ek.items()},
    }

    args.sonuc.parent.mkdir(parents=True, exist_ok=True)
    args.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with open(args.sonuc.parent / "tahminler.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dosya_adi", "gercek", "tahmin"])
        for (dosya, _), gi, ti in zip(ornekler, gercek, tahmin):
            w.writerow([dosya, f"{gi:.4f}", f"{ti:.4f}"])
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
