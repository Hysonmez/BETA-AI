"""Eğitilmiş HistGradientBoostingClassifier'ı numpy dizilerine (secici.npz) aktarır.

Kartta scikit-learn yok; src/kurtarma.py'deki Secici sınıfı bu dizilerle aynı olasılıkları
hesaplar. Aktarımdan sonra iki hesap aynı örneklerde karşılaştırılır.
"""
import numpy as np


def disa_aktar(model, yol, X_dogrula=None, R=0.20, kutu_en_az=0.35, yerinde=0.50):
    assert model.n_trees_per_iteration_ == 1, "yalnız ikili sınıflama"
    alanlar = dict(ozellik=[], esik=[], sol=[], sag=[], yaprak=[], deger=[], eksik_sola=[])
    baslar, toplam = [], 0
    for agaclar in model._predictors:
        d = agaclar[0].nodes
        if d["is_categorical"].any():
            raise ValueError("kategorik bölünme desteklenmiyor")
        baslar.append(toplam)
        toplam += len(d)
        alanlar["ozellik"].append(d["feature_idx"])
        alanlar["esik"].append(d["num_threshold"])
        alanlar["sol"].append(d["left"])
        alanlar["sag"].append(d["right"])
        alanlar["yaprak"].append(d["is_leaf"])
        alanlar["deger"].append(d["value"])
        alanlar["eksik_sola"].append(d["missing_go_to_left"])
    diziler = {k: np.concatenate(v) for k, v in alanlar.items()}
    np.savez_compressed(yol, baslar=np.array(baslar, np.int64), R=np.float64(R), kutu_en_az=np.float64(kutu_en_az),
                        yerinde=np.float64(yerinde),
                        taban=np.float64(np.ravel(model._baseline_prediction)[0]), **diziler)
    if X_dogrula is not None:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from kurtarma import Secici
        p_np = Secici(yol).olasilik(X_dogrula)
        p_sk = model.predict_proba(X_dogrula)[:, 1]
        fark = float(np.abs(p_np - p_sk).max())
        print("numpy / scikit-learn en büyük olasılık farkı: %.2e (%d örnek, %d ağaç)" % (
            fark, len(X_dogrula), len(baslar)))
        assert fark < 1e-6, "aktarım hatalı"
    return yol
