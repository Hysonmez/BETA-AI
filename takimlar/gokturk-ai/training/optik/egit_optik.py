"""Optik kanal sağlığı modeli: eğitim, test oturumlarının ayrılması ve ONNX'e dönüştürme.

Girdi: masaüstü optik düzenekte kaydedilen 1 saniyelik STM32 raporları (CSV).
  Sütunlar: session_id, experiment_family, timestamp_ns, signal_mean, signal_std,
            signal_amplitude, ambient_lux, saturation_ratio, gercek_sinif (0/1/2)
Çıktı:
  <cikti>/optik_rf_v2.onnx         modelin kendisi (giriş "input" [N,8], çıkış "label", "probabilities")
  <cikti>/optik_model_bilgisi.json hiperparametreler, özellik sırası, test oturumları, metrikler
  <test_cikti>/optik.csv           ayrılan oturumlar (eğitimde hiç kullanılmaz)

Kullanım (PC'de, Python 3.10+, scikit-learn 1.9.1, skl2onnx 1.20.0):
  python3 egit_optik.py --veri optik_kayit.csv --cikti ../../model --test-cikti ../../test-seti

Model kart üzerinde eğitilmez; kartta yalnızca ONNX dosyası onnxruntime ile çalışır.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

EPS = 1e-6
SINIFLAR = ["HEALTHY", "DEGRADED", "FAILED"]
HAM = ["signal_mean", "signal_std", "signal_amplitude", "ambient_lux", "saturation_ratio"]
OZELLIKLER = HAM + ["shape_ratio", "coefficient_of_variation", "saturation_flag"]
# Hiperparametreler önceki çalışmadaki oturum-dışarıda (LOSO) aramadan geldi; burada değiştirilmez.
HP = dict(n_estimators=50, max_depth=8, min_samples_leaf=5, max_features="sqrt",
          class_weight="balanced", bootstrap=True, random_state=2026, n_jobs=1)
# Test için ayrılan iki oturum: aynı deney ailesinden iki oturumu olan "distance" ve "partial"
# ailelerinin ikinci oturumları. Seçim, test sonucuna bakılmadan yapıldı (414 örnek, 3 sınıf da var).
TEST_OTURUMLARI = ["20261210_145158_388434", "20261210_162958_090690"]


def ozellik_matrisi(df):
    m, s, a = df.signal_mean.to_numpy(), df.signal_std.to_numpy(), df.signal_amplitude.to_numpy()
    sat = df.saturation_ratio.to_numpy()
    return np.c_[m, s, a, df.ambient_lux.to_numpy(), sat,
                 a / (s + EPS), s / (np.abs(m) + EPS), (sat > 0).astype(float)].astype(np.float32)


def metrikler(y, p):
    cm = confusion_matrix(y, p, labels=[0, 1, 2])
    f = cm[2].sum()
    return {
        "macro_f1": float(f1_score(y, p, average="macro", labels=[0, 1, 2])),
        "accuracy": float(accuracy_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "failed_as_healthy_rate": float(cm[2, 0] / f) if f else 0.0,
        "confusion_matrix_rows_true_cols_pred": cm.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--test-cikti", type=Path, required=True)
    a = ap.parse_args()

    d = pd.read_csv(a.veri)
    egitim = d[~d.session_id.isin(TEST_OTURUMLARI)]
    test = d[d.session_id.isin(TEST_OTURUMLARI)]
    assert len(set(egitim.session_id) & set(test.session_id)) == 0

    model = RandomForestClassifier(**HP).fit(ozellik_matrisi(egitim), egitim.gercek_sinif.to_numpy())
    p = model.predict(ozellik_matrisi(test))
    test_m = metrikler(test.gercek_sinif.to_numpy(), p)

    # Bilgi amaçlı: aynı hiperparametrelerle 10 katlı oturum-dışarıda (LOSO) doğrulama, tüm veri.
    loso = []
    for sid in sorted(d.session_id.unique()):
        tr, te = d[d.session_id != sid], d[d.session_id == sid]
        mm = RandomForestClassifier(**HP).fit(ozellik_matrisi(tr), tr.gercek_sinif.to_numpy())
        loso.append(float(accuracy_score(te.gercek_sinif, mm.predict(ozellik_matrisi(te)))))

    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import FloatTensorType
    onx = to_onnx(model, initial_types=[("input", FloatTensorType([None, 8]))],
                  options={id(model): {"zipmap": False}}, target_opset={"": 17, "ai.onnx.ml": 1})
    for i, ad in enumerate(OZELLIKLER):
        meta = onx.metadata_props.add()
        meta.key, meta.value = f"feature_{i}", ad
    a.cikti.mkdir(parents=True, exist_ok=True)
    (a.cikti / "optik_rf_v2.onnx").write_bytes(onx.SerializeToString())

    a.test_cikti.mkdir(parents=True, exist_ok=True)
    test[["session_id", "experiment_family", "timestamp_ns", *HAM, "gercek_sinif"]].to_csv(
        a.test_cikti / "optik.csv", index=False)

    bilgi = {
        "model": "GEM-SWARM optik kanal sağlığı RandomForest v2",
        "egitim_tarihi_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "algoritma": "sklearn.ensemble.RandomForestClassifier",
        "hiperparametreler": {k: v for k, v in HP.items() if k != "n_jobs"},
        "ozellik_sirasi": OZELLIKLER,
        "siniflar": {str(i): s for i, s in enumerate(SINIFLAR)},
        "etiketleme": "1 s pencerede paket teslim oranı (PDR): >%80 HEALTHY, %30-80 DEGRADED, <%30 FAILED",
        "egitim": {"ornek": int(len(egitim)), "oturum": int(egitim.session_id.nunique()),
                   "sinif_sayilari": {SINIFLAR[k]: int(v) for k, v in egitim.gercek_sinif.value_counts().sort_index().items()}},
        "test": {"ornek": int(len(test)), "oturumlar": TEST_OTURUMLARI,
                 "sinif_sayilari": {SINIFLAR[k]: int(v) for k, v in test.gercek_sinif.value_counts().sort_index().items()},
                 **test_m},
        "loso_10_oturum_accuracy_ortalama": float(np.mean(loso)),
    }
    (a.cikti / "optik_model_bilgisi.json").write_text(json.dumps(bilgi, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(bilgi["test"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
