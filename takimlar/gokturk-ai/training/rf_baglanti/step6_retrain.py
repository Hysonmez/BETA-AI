"""RF sağlık modelini v1 (zamana bağlı) + v2 (konuma bağlı) verisiyle yeniden eğitir.

Kurallar:
  * Ayrım her zaman KOŞU bazlı (aynı koşunun kararları tek kümede).
  * Hiperparametre seçimi yalnızca doğrulama kümesinde (macro-F1).
  * v2'de girdiler alıcı öznitelikleri, hedef `_ref_rf_label` (referans). `_ref_*` girdi değildir.
  * Ek testler: (a) bırak-bir-senaryo-dışarıda (LOSO), (b) GÜVENLİ karşılaştırması için out-of-fold tahmin.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, recall_score, precision_score

sys.path.insert(0, ".")
from rfsim.features import FEATURE_NAMES
from comms_sim.config import SEL

R = Path("results/retrain_v2"); R.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(11)

# ---------------- veri ----------------
v1 = pd.read_csv("data/dataset.csv.gz")
split1 = json.load(open("results/split.json"))
v1 = v1.assign(src="v1", split=v1.run_id.map(split1), y=v1.label, sc=v1.run_id.str.rsplit("_", n=1).str[0], grp=v1.run_id)

v2 = pd.read_csv("data/comms_v2/decisions.csv.gz")
meta2 = pd.read_csv("data/comms_v2/runs_meta.csv")
split2 = {}
for sc, g in meta2.groupby("scenario"):
    ids = g.run_id.to_numpy().copy(); rng.shuffle(ids); n = len(ids)
    a, b = int(round(0.6 * n)), int(round(0.8 * n))
    split2.update({i: "train" for i in ids[:a]}); split2.update({i: "val" for i in ids[a:b]}); split2.update({i: "test" for i in ids[b:]})
v2 = v2.assign(src="v2", split=v2.run_id.map(split2), y=v2._ref_rf_label, sc=v2.run_id.str.rsplit("_", n=1).str[0], grp=v2.run_id)
json.dump(split2, open(R / "split_v2.json", "w"), indent=1)
assert v2.groupby("run_id").split.nunique().max() == 1 and v1.groupby("run_id").split.nunique().max() == 1

cols = ["src", "run_id", "split", "sc", "y"] + FEATURE_NAMES
D = pd.concat([v1[cols], v2[cols + ["link", "t_decision_s"]]], ignore_index=True)
X = lambda d: d[FEATURE_NAMES].to_numpy()
for s in ["train", "val", "test"]:
    for src in ["v1", "v2"]:
        d = D[(D.split == s) & (D.src == src)]
        print(f"{s:5s} {src}: {d.run_id.nunique():3d} koşu {len(d):6d} örnek  sınıflar {np.bincount(d.y, minlength=3)}")

tr, va = D[D.split == "train"], D[D.split == "val"]

# ---------------- hiperparametre seçimi (doğrulama macro-F1) ----------------
def make(depth, leaf, cw, seed=0):
    return RandomForestClassifier(n_estimators=300, max_depth=depth, min_samples_leaf=leaf, class_weight=cw,
                                  n_jobs=-1, random_state=seed)
best = None
for depth in [None, 15]:
    for leaf in [1, 5]:
        for cw in [None, "balanced"]:
            m = make(depth, leaf, cw).fit(X(tr), tr.y)
            p = m.predict(X(va))
            f_all = f1_score(va.y, p, average="macro")
            f1v = f1_score(va[va.src == "v1"].y, p[(va.src == "v1").to_numpy()], average="macro")
            f2v = f1_score(va[va.src == "v2"].y, p[(va.src == "v2").to_numpy()], average="macro")
            print(f"depth={depth} leaf={leaf} cw={cw}: val macroF1 tümü={f_all:.3f} v1={f1v:.3f} v2={f2v:.3f}")
            if best is None or f_all > best[0]:
                best = (f_all, dict(depth=depth, leaf=leaf, cw=cw), m)
HP = best[1]; model = best[2]
print("SEÇİLEN:", HP)

# ---------------- test ----------------
old = joblib.load("o1_export/model.joblib")
def rep(name, d, p):
    y = d.y.to_numpy()
    return dict(model=name, veri=d.name, n=len(y), dogruluk=round((y == p).mean(), 3),
                macroF1=round(f1_score(y, p, average="macro", labels=[0, 1, 2]), 3),
                kullanilamaz_recall=round(recall_score(y, p, labels=[2], average="macro", zero_division=0), 3),
                kullanilamaz_precision=round(precision_score(y, p, labels=[2], average="macro", zero_division=0), 3),
                bozulmus_recall=round(recall_score(y, p, labels=[1], average="macro", zero_division=0), 3))
rows, cms = [], {}
for src in ["v1", "v2"]:
    d = D[(D.split == "test") & (D.src == src)].copy(); d.name = f"{src} test"
    for nm, m in [("eski RF (yalnız v1)", old), ("yeni RF (v1+v2)", model)]:
        p = m.predict(X(d)); rows.append(rep(nm, d, p)); cms[(d.name, nm)] = confusion_matrix(d.y, p, labels=[0, 1, 2]).tolist()
        if src == "v2":
            mk = ((d.loss_rate_short >= 0.5) & (d.aoi_s < 1.0)).to_numpy()
            dd = d[mk].copy(); dd.name = "v2 test zayıf bölge"; rows.append(rep(nm, dd, p[mk]))
T = pd.DataFrame(rows); pd.set_option("display.width", 220)
print("\n" + T.to_string(index=False)); T.to_csv(R / "test_metrics.csv", index=False)
for k, v in cms.items(): print(k, v)

# ---------------- LOSO: eğitimde hiç görülmemiş v2 senaryo tipi ----------------
loso = []
for sc in ["rf_karistirma", "rf_karistirma_optik_yok", "uzaklasma"]:
    trn = D[(D.split == "train") & ~((D.src == "v2") & (D.sc == sc))]
    tst = D[(D.src == "v2") & (D.sc == sc) & (D.split == "test")].copy(); tst.name = f"LOSO {sc} (test koşuları)"
    m = make(HP["depth"], HP["leaf"], HP["cw"]).fit(X(trn), trn.y)
    for nm, mm in [("eski RF (yalnız v1)", old), ("yeni RF, bu senaryo hariç", m)]:
        loso.append(rep(nm, tst, mm.predict(X(tst))))
L = pd.DataFrame(loso); print("\n" + L.to_string(index=False)); L.to_csv(R / "loso_metrics.csv", index=False)

# ---------------- OOF: GÜVENLİ karşılaştırması için koşu bazlı çapraz tahmin ----------------
v2o = v2.sort_values(["run_id", "link", "t_decision_s"]).reset_index(drop=True)
runs = np.array(v2o.run_id.unique()); rng.shuffle(runs)
fold = {r: i % 5 for i, r in enumerate(runs)}
v2o["fold"] = v2o.run_id.map(fold)
oof = np.zeros(len(v2o), int)
v1tr = D[(D.src == "v1") & (D.split == "train")]
for k in range(5):
    trn = pd.concat([v1tr[FEATURE_NAMES + ["y"]], v2o[v2o.fold != k][FEATURE_NAMES + ["y"]]])
    m = make(HP["depth"], HP["leaf"], HP["cw"]).fit(X(trn), trn.y)
    idx = (v2o.fold == k).to_numpy(); oof[idx] = m.predict(X(v2o[idx]))
v2o["pred_new_oof"] = oof
v2o["pred_old"] = old.predict(X(v2o))
v2o.to_csv(R / "v2_oof_predictions.csv.gz", index=False)
print(f"\nOOF v2 macroF1: eski {f1_score(v2o.y, v2o.pred_old, average='macro'):.3f}  yeni {f1_score(v2o.y, oof, average='macro'):.3f}")

# ---------------- final modeli kaydet ----------------
joblib.dump(dict(model=model, hyperparams=HP, split_v2=split2), R / "rf_v1v2.joblib", compress=3)
json.dump(dict(hyperparams={k: str(v) for k, v in HP.items()}, confusion={f"{a} | {b}": v for (a, b), v in cms.items()}), open(R / "summary.json", "w"), indent=1)
