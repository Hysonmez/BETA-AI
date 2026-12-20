"""Jüri değerlendirmesi: modeli test-seti/ ile çalıştırır, sonuc.json yazar.

Test-seti biçimi (regresyon): test-seti/ornekler/*.csv  (zaman,sicaklik_c: bir anda biten 48 saatlik geçmiş)
                              test-seti/etiketler.csv   (dosya_adi,deger: SONRAKİ 6 saatteki en düşük sıcaklık, °C)
                              test-seti/etiketler_12s.csv (aynısı, 12 saat)
Birincil metrik: 6 saatlik en düşük sıcaklık tahmininin ortalama mutlak hatası (MAE, °C; DÜŞÜK = İYİ).
Çıkarım yalnızca kartın CPU'sunda yapılır; ağ kullanılmaz.

    python3 src/degerlendir.py --test-seti test-seti --sonuc sonuc.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import karar  # noqa: E402

DON_ESIK_C = 0.0   # biber/salatalık eşiği (ayarlar.yaml); "don gecesi" ek metriği için


def etiket_oku(yol: Path) -> dict[str, float]:
    d = pd.read_csv(yol)
    return dict(zip(d["dosya_adi"], d["deger"].astype(float)))


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--test-seti", required=True, type=Path)
    a.add_argument("--sonuc", required=True, type=Path)
    arg = a.parse_args(argv)

    e6 = etiket_oku(arg.test_seti / "etiketler.csv")
    e12 = etiket_oku(arg.test_seti / "etiketler_12s.csv")
    tahminci = karar.Tahminci()
    if not tahminci.hazir():
        sys.exit("HATA: model/ altında model_6s.joblib ve model_12s.joblib yok (kurulum.sh çalıştı mı?)")

    gercek6, gercek12, naif6, naif12, t6, t12, p10_6, sure = [], [], [], [], [], [], [], []
    for ad in sorted(e6):
        d = pd.read_csv(arg.test_seti / "ornekler" / ad, parse_dates=["zaman"])
        z, s = d["zaman"], d["sicaklik_c"].to_numpy(dtype=float)
        bas = time.perf_counter()
        sonuc = tahminci.ham_tahmin(z, s)      # özellik çıkarma + 4 model çıkarımı (6/12 saat × p10/p50)
        sure.append((time.perf_counter() - bas) * 1000)
        if sonuc is None:
            sys.exit(f"HATA: {ad} için özellik çıkarılamadı (en az 25 saatlik geçmiş gerekir)")
        t6.append(sonuc[6][1]); t12.append(sonuc[12][1]); p10_6.append(sonuc[6][0])
        gercek6.append(e6[ad]); gercek12.append(e12[ad]); naif6.append(s[-1]); naif12.append(s[-1])

    g6, g12 = np.array(gercek6), np.array(gercek12)
    t6, t12, p10_6 = np.array(t6), np.array(t12), np.array(p10_6)
    mae6 = float(np.mean(np.abs(t6 - g6)))
    gercek_don = g6 <= DON_ESIK_C
    alarm = p10_6 <= DON_ESIK_C            # uygulamadaki "ÖNLEM ALIN" kuralı (temkin payı 0)
    tp = int(np.sum(gercek_don & alarm))
    sonuc = {
        "metrik_adi": "MAE 6 saatlik en düşük sıcaklık (°C, düşük=iyi)",
        "metrik_degeri": round(mae6, 3),
        "fps": round(1000.0 / float(np.mean(sure)), 1),
        "gecikme_ort_ms": round(float(np.mean(sure)), 2),
        "gecikme_p95_ms": round(float(np.percentile(sure, 95)), 2),
        "ornek_sayisi": len(t6),
        "ek_metrikler": {
            "mae_12_saat_c": round(float(np.mean(np.abs(t12 - g12))), 3),
            "naif_mae_6_saat_c": round(float(np.mean(np.abs(np.array(naif6) - g6))), 3),
            "naif_mae_12_saat_c": round(float(np.mean(np.abs(np.array(naif12) - g12))), 3),
            "rmse_6_saat_c": round(float(np.sqrt(np.mean((t6 - g6) ** 2))), 3),
            "don_ornegi_sayisi": int(gercek_don.sum()),
            "don_yakalama_orani": round(tp / max(int(gercek_don.sum()), 1), 3),
            "yanlis_alarm_sayisi": int(np.sum(~gercek_don & alarm)),
        },
    }
    arg.sonuc.parent.mkdir(parents=True, exist_ok=True)
    arg.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
