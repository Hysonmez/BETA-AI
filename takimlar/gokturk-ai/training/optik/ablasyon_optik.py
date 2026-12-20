"""Optik kanal sağlığı: baseline karşılaştırması ve özellik ablasyonu (oturum-dışarıda, LOSO).

Soru: "Basit bir eşik yetmez miydi? Türetilmiş özellikler işe yarıyor mu?"

Protokol
  * 10 kayıt oturumunun her biri bir kez test (LeaveOneGroupOut). Bütün yöntemler aynı fold'larda.
  * Ölçekleme, eşik araması ve hiperparametre seçimi yalnız eğitim fold'unda yapılır.
    Hiperparametre seçimi iç çapraz doğrulamayla (eğitim oturumları üzerinde LOSO) yapılır.
  * Model girdisinde PDR, paket sayıları, session_id, experiment_family ve zaman bilgisi yoktur.
  * Teslim modelinin (RF, 8 özellik) hiperparametreleri değiştirilmez: egit_optik.py ile aynıdır.
    Bu hiperparametreler önceki bir çalışmada tüm oturumlar görülerek seçildi; bu yüzden RF-8 sonucu
    tamamen bağımsız değildir (README'de belirtildi). Diğer öğrenen yöntemler her fold'da iç CV ile ayarlanır.

Kullanım (PC'de):
  python3 ablasyon_optik.py --veri optik_kayit.csv --cikti ../../docs/ablasyon
Çıktılar: yontem_ozeti.csv, fold_sonuclari.csv, sinif_bazli.csv, karisiklik.json,
          bootstrap_farklar.csv, sinif_eksikligi.json, oof_tahminler.csv, ozet.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from egit_optik import HAM, HP, OZELLIKLER, SINIFLAR, ozellik_matrisi  # noqa: E402  (aynı formüller)

ETIKETLER = [0, 1, 2]
YASAK = {"pdr_pct", "received_packets", "sent_packets", "session_id", "experiment_family",
         "timestamp_ns", "gercek_sinif", "burak_tahmini", "channel_class"}
SEED = 2026


# ------------------------------------------------------------------ yöntemler
def hizli_f1(y, p):
    """sklearn f1_score(average='macro', labels=[0,1,2], zero_division=0) ile aynı, eşik araması için hızlı."""
    cm = np.bincount(y * 3 + p, minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(float)
    pay = 2 * tp
    payda = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.where(payda > 0, pay / np.maximum(payda, 1), 0.0)))


class Cogunluk:
    """Eğitim fold'unda en sık sınıfı her örnek için tahmin eder."""
    def fit(self, X, y, g=None):
        self.c = int(np.bincount(y, minlength=3).argmax())
        return self

    def predict(self, X):
        return np.full(len(X), self.c)


class TekEsik:
    """Tek fiziksel özellik üzerinde iki eşik: üç aralık → üç sınıf.

    Eşikler ve yön (yüksek değer = HEALTHY ya da FAILED) eğitim fold'unda macro-F1'i
    en yükselten kombinasyonla seçilir (adaylar: eğitim dağılımının %1..%99 yüzdelikleri).
    """
    def __init__(self, sutun):
        self.sutun = sutun

    def fit(self, X, y, g=None):
        x = X[:, self.sutun]
        adaylar = np.unique(np.percentile(x, np.arange(1, 100)))
        en = (-1, None)
        for yon in (1, -1):                          # 1: yüksek değer HEALTHY
            for i, t1 in enumerate(adaylar):
                for t2 in adaylar[i:]:
                    f = hizli_f1(y, self._uygula(x, t1, t2, yon))
                    if f > en[0]:
                        en = (f, (t1, t2, yon))
        self.t1, self.t2, self.yon = en[1]
        self.egitim_f1 = en[0]
        return self

    @staticmethod
    def _uygula(x, t1, t2, yon):
        if yon == 1:   # x < t1 FAILED, t1<=x<t2 DEGRADED, x>=t2 HEALTHY
            return np.where(x >= t2, 0, np.where(x >= t1, 1, 2))
        return np.where(x < t1, 0, np.where(x < t2, 1, 2))

    def predict(self, X):
        return self._uygula(X[:, self.sutun], self.t1, self.t2, self.yon)


class IcCV:
    """Hiperparametreyi yalnız eğitim fold'unda, eğitim oturumları üzerinde LOSO ile seçer."""
    def __init__(self, tahminci, izgara):
        self.tahminci, self.izgara = tahminci, izgara

    def fit(self, X, y, g):
        ara = GridSearchCV(self.tahminci, self.izgara, cv=LeaveOneGroupOut(), scoring="f1_macro",
                           n_jobs=1, error_score=0.0)
        ara.fit(X, y, groups=g)
        self.model, self.secilen = ara.best_estimator_, ara.best_params_
        return self

    def predict(self, X):
        return self.model.predict(X)


class Sabit:
    """Hiperparametresi sabit tahminci (teslim RF'i)."""
    def __init__(self, tahminci):
        self.tahminci = tahminci

    def fit(self, X, y, g=None):
        from sklearn.base import clone
        self.model = clone(self.tahminci).fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)


def rf():
    return RandomForestClassifier(**HP)


O = {ad: i for i, ad in enumerate(OZELLIKLER)}
SEC = lambda *adlar: [O[a] for a in adlar]  # noqa: E731

# (ad, grup, özellik sütunları, tahminci üreteci)
YONTEMLER = [
    ("Çoğunluk sınıfı", "baseline", SEC("signal_mean"), lambda: Cogunluk()),
    ("Eşik: genlik (amplitude)", "baseline", SEC("signal_amplitude"), lambda: TekEsik(0)),
    ("Eşik: standart sapma (std)", "baseline", SEC("signal_std"), lambda: TekEsik(0)),
    ("Karar ağacı: genlik + std (2 özellik)", "baseline", SEC("signal_amplitude", "signal_std"),
     lambda: IcCV(DecisionTreeClassifier(random_state=SEED, class_weight="balanced"),
                  {"max_depth": [1, 2, 3, 4, 6], "min_samples_leaf": [1, 5, 20]})),
    ("Lojistik regresyon (8 özellik)", "baseline", list(range(8)),
     lambda: IcCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced")),
                  {"logisticregression__C": [0.01, 0.1, 1, 10, 100]})),
    ("Karar ağacı (8 özellik)", "baseline", list(range(8)),
     lambda: IcCV(DecisionTreeClassifier(random_state=SEED, class_weight="balanced"),
                  {"max_depth": [2, 3, 4, 6, 8, None], "min_samples_leaf": [1, 5, 20]})),
    ("RF: 5 ham özellik", "ablasyon", SEC(*HAM), lambda: Sabit(rf())),
    ("RF: 5 ham + shape_ratio", "ablasyon", SEC(*HAM, "shape_ratio"), lambda: Sabit(rf())),
    ("RF: 5 ham + coefficient_of_variation", "ablasyon", SEC(*HAM, "coefficient_of_variation"), lambda: Sabit(rf())),
    ("RF: 5 ham + saturation_flag", "ablasyon", SEC(*HAM, "saturation_flag"), lambda: Sabit(rf())),
    ("RF: 8 özellik, ambient_lux hariç (7)", "ablasyon", [i for i in range(8) if i != O["ambient_lux"]], lambda: Sabit(rf())),
    ("RF: 8 özellik (teslim modeli)", "onerilen", list(range(8)), lambda: Sabit(rf())),
]
ONERILEN = "RF: 8 özellik (teslim modeli)"


# ------------------------------------------------------------------ metrikler
def metrik(y, p):
    cm = confusion_matrix(y, p, labels=ETIKETLER)
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=ETIKETLER, zero_division=0)
    satir = lambda i: cm[i].sum()  # noqa: E731
    oran = lambda i, j: float(cm[i, j] / satir(i)) if satir(i) else float("nan")  # noqa: E731
    return {
        "macro_f1": float(f1_score(y, p, average="macro", labels=ETIKETLER, zero_division=0)),
        "accuracy": float(accuracy_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "macro_precision": float(np.mean(pr)),
        "macro_recall": float(np.mean(rc)),
        "failed_to_healthy": oran(2, 0),
        "failed_to_degraded": oran(2, 1),
        "healthy_to_failed": oran(0, 2),
        **{f"{k}_{SINIFLAR[i]}": float(v[i]) for k, v in (("precision", pr), ("recall", rc), ("f1", f1))
           for i in range(3)},
        "cm": cm.tolist(),
    }


def fold_f1(y, p):
    """Fold'da bulunan sınıflar üzerinden macro-F1 (eksik sınıf ortalamaya katılmaz)."""
    var = sorted(set(y.tolist()))
    return float(f1_score(y, p, average="macro", labels=var, zero_division=0))


# ------------------------------------------------------------------ ana akış
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=2000)
    a = ap.parse_args()
    a.cikti.mkdir(parents=True, exist_ok=True)

    d = pd.read_csv(a.veri)
    X = ozellik_matrisi(d)                      # egit_optik.py ile aynı 8 özellik, aynı sıra
    assert X.shape[1] == len(OZELLIKLER) and not (set(OZELLIKLER) & YASAK)
    y = d.gercek_sinif.to_numpy().astype(int)
    g = d.session_id.to_numpy()
    oturumlar = sorted(np.unique(g))
    aile = dict(zip(d.session_id, d.experiment_family))
    print(f"{len(d)} örnek, {len(oturumlar)} oturum, sınıflar {np.bincount(y).tolist()}")

    # sınıf eksikliği raporu
    eksik = {}
    for s in oturumlar:
        te, tr = y[g == s], y[g != s]
        eksik[s] = {"aile": aile[s], "test_ornek": int(len(te)),
                    "test_sinif_sayilari": {SINIFLAR[k]: int((te == k).sum()) for k in ETIKETLER},
                    "testte_olmayan_siniflar": [SINIFLAR[k] for k in ETIKETLER if not (te == k).any()],
                    "egitimde_olmayan_siniflar": [SINIFLAR[k] for k in ETIKETLER if not (tr == k).any()]}

    oof = {ad: np.full(len(y), -1) for ad, *_ in YONTEMLER}
    fold_satir, secimler = [], []
    for k, s in enumerate(oturumlar):
        te = g == s
        tr = ~te
        for ad, grup, sut, uret in YONTEMLER:
            m = uret().fit(X[tr][:, sut], y[tr], g[tr])
            p = m.predict(X[te][:, sut]).astype(int)
            oof[ad][te] = p
            fold_satir.append({"fold": k, "test_oturumu": s, "aile": aile[s], "yontem": ad,
                               "n": int(te.sum()), "macro_f1_mevcut_siniflar": fold_f1(y[te], p),
                               "accuracy": float(accuracy_score(y[te], p)),
                               "balanced_accuracy": float(balanced_accuracy_score(y[te], p)),
                               "testte_olmayan_siniflar": ",".join(eksik[s]["testte_olmayan_siniflar"])})
            if hasattr(m, "secilen"):
                secimler.append({"fold": k, "yontem": ad, **{kk: str(v) for kk, v in m.secilen.items()}})
            if isinstance(m, TekEsik):
                secimler.append({"fold": k, "yontem": ad, "t1": float(m.t1), "t2": float(m.t2),
                                 "yon": "yüksek=HEALTHY" if m.yon == 1 else "yüksek=FAILED",
                                 "egitim_macro_f1": float(m.egitim_f1)})
        print(f"fold {k + 1}/10 ({aile[s]}) tamam", flush=True)
    assert all((v >= 0).all() for v in oof.values())

    fold_df = pd.DataFrame(fold_satir)
    ozet, sinif_satir, cm_json = [], [], {}
    for ad, grup, sut, _ in YONTEMLER:
        mm = metrik(y, oof[ad])
        cm_json[ad] = mm.pop("cm")
        f = fold_df[fold_df.yontem == ad].macro_f1_mevcut_siniflar
        ozet.append({"yontem": ad, "grup": grup, "ozellik_sayisi": len(sut),
                     "ozellikler": "+".join(OZELLIKLER[i] for i in sut) if ad != "Çoğunluk sınıfı" else "-",
                     **{kk: v for kk, v in mm.items() if not kk.startswith(("precision_", "recall_", "f1_"))},
                     "fold_macro_f1_ort": float(f.mean()), "fold_macro_f1_std": float(f.std(ddof=1)),
                     "fold_macro_f1_min": float(f.min())})
        for i, c in enumerate(SINIFLAR):
            sinif_satir.append({"yontem": ad, "sinif": c, "precision": mm[f"precision_{c}"],
                                "recall": mm[f"recall_{c}"], "f1": mm[f"f1_{c}"], "destek": int((y == i).sum())})

    # oturum düzeyinde bootstrap: önerilen − yöntem, pooled macro-F1 farkı
    rng = np.random.default_rng(SEED)
    idx = {s: np.where(g == s)[0] for s in oturumlar}
    boot = []
    ornekler = [np.concatenate([idx[s] for s in rng.choice(oturumlar, len(oturumlar))]) for _ in range(a.bootstrap)]
    for ad, *_ in YONTEMLER:
        if ad == ONERILEN:
            continue
        fark = [f1_score(y[i], oof[ONERILEN][i], average="macro", labels=ETIKETLER, zero_division=0)
                - f1_score(y[i], oof[ad][i], average="macro", labels=ETIKETLER, zero_division=0) for i in ornekler]
        gercek = (f1_score(y, oof[ONERILEN], average="macro") - f1_score(y, oof[ad], average="macro"))
        fs = fold_df.pivot(index="test_oturumu", columns="yontem", values="macro_f1_mevcut_siniflar")
        kazan = int((fs[ONERILEN] > fs[ad] + 1e-12).sum())
        boot.append({"karsilastirma": f"{ONERILEN} − {ad}", "pooled_macro_f1_farki": float(gercek),
                     "bootstrap_ci95_alt": float(np.percentile(fark, 2.5)),
                     "bootstrap_ci95_ust": float(np.percentile(fark, 97.5)),
                     "fold_kazanma": f"{kazan}/10"})

    pd.DataFrame(ozet).to_csv(a.cikti / "yontem_ozeti.csv", index=False, float_format="%.4f")
    fold_df.to_csv(a.cikti / "fold_sonuclari.csv", index=False, float_format="%.4f")
    pd.DataFrame(sinif_satir).to_csv(a.cikti / "sinif_bazli.csv", index=False, float_format="%.4f")
    pd.DataFrame(boot).to_csv(a.cikti / "bootstrap_farklar.csv", index=False, float_format="%.4f")
    pd.DataFrame(secimler).to_csv(a.cikti / "ic_cv_secimleri.csv", index=False)
    (a.cikti / "karisiklik.json").write_text(json.dumps(
        {"satir_gercek_sutun_tahmin": SINIFLAR, **cm_json}, ensure_ascii=False, indent=1), encoding="utf-8")
    (a.cikti / "sinif_eksikligi.json").write_text(json.dumps(eksik, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.DataFrame({"session_id": g, "timestamp_ns": d.timestamp_ns, "gercek_sinif": y,
                  **{f"oof_{i}": oof[ad] for i, (ad, *_) in enumerate(YONTEMLER)}}).to_csv(
        a.cikti / "oof_tahminler.csv", index=False)
    (a.cikti / "ozet.json").write_text(json.dumps({
        "protokol": "LOSO, 10 oturum, tüm yöntemler aynı fold'larda; ölçekleme/eşik/hiperparametre yalnız eğitim fold'unda",
        "veri": {"ornek": int(len(y)), "oturum": len(oturumlar),
                 "sinif_sayilari": {SINIFLAR[i]: int((y == i).sum()) for i in ETIKETLER}},
        "ozellikler": OZELLIKLER, "teslim_rf_hiperparametreleri": {k: v for k, v in HP.items() if k != "n_jobs"},
        "sinirlama": "Teslim RF hiperparametreleri önceki bir çalışmada tüm oturumlar görülerek seçildi.",
        "oof_sutunlari": {f"oof_{i}": ad for i, (ad, *_) in enumerate(YONTEMLER)},
        "yontemler": ozet, "bootstrap": boot}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(pd.DataFrame(ozet)[["yontem", "macro_f1", "accuracy", "balanced_accuracy", "failed_to_healthy",
                               "fold_macro_f1_ort", "fold_macro_f1_std"]].to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
