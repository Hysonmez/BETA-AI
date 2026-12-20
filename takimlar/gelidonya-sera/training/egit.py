"""Don tahmin modellerini eğitir (CPU, scikit-learn; birkaç dakika). Kartta ya da bilgisayarda çalışır.

Veri: veri/kumluca.csv (Kumluca saatlik sıcaklık gözlemi, 2022-2026; yalnızca 'gozlem' sütunu kullanılır).

ÖNEMLİ — test sızıntısı yok: varsayılan modeller YALNIZCA 13.11.2025'ten ÖNCEKİ saatlerle eğitilir.
13.11.2025 ve sonrası (test dönemi) hiçbir aşamada eğitime girmez; test-seti/ bu dönemden üretilir.

    python3 training/egit.py                # varsayılan: model/model_6s.joblib, model/model_12s.joblib
    python3 training/egit.py --sensor       # kartın kendi ölçümlerini (veri/kayit.db) de ekle
    python3 training/egit.py --tum-veri     # sera kurulumu için: test dönemi dahil, model/model_*_tum.joblib
                                            # (jüri değerlendirmesinde KULLANILMAZ; ayarlar.yaml model_ek: "_tum")
Çıktı: model/model_6s.joblib, model/model_12s.joblib, model/metrikler.json
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
from ozellik import ozellik_cikar  # noqa: E402

TEST_BASLANGIC = "2025-11-13"


def veri_yukle(sensor: bool) -> list[pd.DataFrame]:
    d = pd.read_csv(KOK / "veri" / "kumluca.csv", parse_dates=["zaman"])[["zaman", "gozlem"]]
    parcalar = [d]
    if sensor and (KOK / "veri" / "kayit.db").exists():
        with sqlite3.connect(KOK / "veri" / "kayit.db") as c:
            s = pd.read_sql("SELECT zaman, sicaklik_c AS gozlem FROM olcum WHERE sicaklik_c IS NOT NULL", c,
                            parse_dates=["zaman"])
        s = s.set_index("zaman").resample("h").mean().reset_index()
        parcalar.append(s)
        print(f"Sensör kaydından {s['gozlem'].notna().sum()} saat eklendi.")
    hepsi = []
    for p in parcalar:
        p = p.sort_values("zaman").set_index("zaman").asfreq("h")
        p["gozlem"] = p["gozlem"].interpolate(limit=3)
        hepsi.append(p.reset_index())
    return hepsi


def model_kur(q: float) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=300, learning_rate=0.05,
                                         max_leaf_nodes=31, random_state=0)


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--sensor", action="store_true", help="kartın kendi ölçümlerini de ekle")
    a.add_argument("--tum-veri", action="store_true", help="test dönemi dahil bütün veriyle eğit (yalnızca sera kullanımı)")
    arg = a.parse_args(argv)
    (KOK / "model").mkdir(exist_ok=True)
    ek = "_tum" if arg.tum_veri else ""
    seriler = veri_yukle(arg.sensor)
    metrik = {}
    for ufuk in (6, 12):
        Xs, ys, zs = [], [], []
        for d in seriler:
            g = d["gozlem"]
            X = ozellik_cikar(d["zaman"], g)
            # hedef: önümüzdeki `ufuk` saatteki EN DÜŞÜK sıcaklık
            y = g[::-1].rolling(ufuk, min_periods=ufuk).min()[::-1].shift(-1)
            m = X.notna().all(axis=1) & y.notna()
            Xs.append(X[m]); ys.append(y[m]); zs.append(d["zaman"][m])
        X, y, z = pd.concat(Xs), pd.concat(ys), pd.concat(zs)
        # Hedef pencere (ufuk saat) test döneminin içine taşmasın diye eğitim, sınırdan `ufuk` saat önce biter.
        sinir = pd.Timestamp(TEST_BASLANGIC) - pd.Timedelta(hours=ufuk)
        egitim = (z < sinir).to_numpy() if not arg.tum_veri else (z >= z.min()).to_numpy()
        test = (z >= TEST_BASLANGIC).to_numpy()
        paket = {"ufuk": ufuk, "ozellikler": list(X.columns)}
        for ad, q in (("p50", 0.5), ("p10", 0.1)):
            r = model_kur(q)
            r.fit(X[egitim], y[egitim])
            paket[ad] = r
        p50 = paket["p50"].predict(X[test])
        metrik[f"{ufuk}_saat"] = {
            "egitim_saat": int(egitim.sum()), "test_saat": int(test.sum()),
            "ortalama_hata_c": round(float(mean_absolute_error(y[test], p50)), 2),
            "naif_hata_c": round(float(mean_absolute_error(y[test], X["t0"][test])), 2),
        }
        joblib.dump(paket, KOK / "model" / f"model_{ufuk}s{ek}.joblib")
        print(f"{ufuk} saat: ortalama hata {metrik[f'{ufuk}_saat']['ortalama_hata_c']} °C "
              f"(\"sıcaklık değişmez\" varsayımı: {metrik[f'{ufuk}_saat']['naif_hata_c']} °C)"
              + ("  [UYARI: --tum-veri ile test dönemi eğitimde, bu sayı geçerli değil]" if arg.tum_veri else ""))
    if not arg.tum_veri:
        (KOK / "model" / "metrikler.json").write_text(json.dumps(metrik, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Modeller kaydedildi:", KOK / "model")


if __name__ == "__main__":
    main()
