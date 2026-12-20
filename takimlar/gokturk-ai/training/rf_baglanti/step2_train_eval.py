"""Adım 3: koşu bazlı ayrım -> eşik / RF / MLP -> doğrulamada seçim -> testte değerlendirme."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from rfsim.config import FEAT, CLASSES, SIM
from rfsim.features import FEATURE_NAMES
from rfsim import threshold as thr
from rfsim.evaluation import class_metrics, event_metrics

ROOT = Path(__file__).parent
D, R = ROOT / "data", ROOT / "results"
R.mkdir(exist_ok=True)
DP = FEAT["decision_period_s"]

ds = pd.read_csv(D / "dataset.csv.gz")
meta = pd.read_csv(D / "runs_meta.csv")

# ---- Koşu bazlı, senaryoya göre tabakalı %60/%20/%20 ayrım ----
rng = np.random.default_rng(7)
split = {}
for sc, g in meta.groupby("scenario"):
    ids = g.run_id.to_numpy().copy(); rng.shuffle(ids)
    n = len(ids); a, b = int(0.6 * n), int(0.8 * n)
    split.update({i: "train" for i in ids[:a]}); split.update({i: "val" for i in ids[a:b]})
    split.update({i: "test" for i in ids[b:]})
ds["split"] = ds.run_id.map(split)
assert ds.groupby("run_id").split.nunique().max() == 1   # bir koşu tek kümede
json.dump(split, open(R / "split.json", "w"), indent=1)

parts = {s: ds[ds.split == s].reset_index(drop=True) for s in ["train", "val", "test"]}
X = {s: parts[s][FEATURE_NAMES].to_numpy() for s in parts}
y = {s: parts[s]["label"].to_numpy() for s in parts}
for s in parts:
    print(s, parts[s].run_id.nunique(), "koşu", len(parts[s]), "örnek", np.bincount(y[s], minlength=3))

# ---- Aday modeller: ayarlar doğrulama macro-F1 ile seçilir ----
cands = {}
p_thr, f = thr.fit(X["val"], y["val"])
cands["threshold"] = thr.ThresholdModel(p_thr)
print("eşik:", p_thr, f"val macroF1={f:.3f}")

best = (-1, None, None)
for depth in [None, 15]:
    for leaf in [1, 5]:
        for cw in [None, "balanced"]:
            m = RandomForestClassifier(n_estimators=300, max_depth=depth, min_samples_leaf=leaf,
                                       class_weight=cw, n_jobs=-1, random_state=0).fit(X["train"], y["train"])
            f = class_metrics(y["val"], m.predict(X["val"]))["macro_f1"]
            if f > best[0]:
                best = (f, m, dict(max_depth=depth, min_samples_leaf=leaf, class_weight=cw))
cands["random_forest"] = best[1]
print("RF:", best[2], f"val macroF1={best[0]:.3f}")

best = (-1, None, None)
for hid in [(16,), (32, 16), (64, 32)]:
    for alpha in [1e-4, 1e-3]:
        m = Pipeline([("scaler", StandardScaler()),   # ölçekleyici YALNIZCA eğitim verisine uyar
                      ("mlp", MLPClassifier(hidden_layer_sizes=hid, alpha=alpha, max_iter=400,
                                            early_stopping=True, random_state=0))]).fit(X["train"], y["train"])
        f = class_metrics(y["val"], m.predict(X["val"]))["macro_f1"]
        if f > best[0]:
            best = (f, m, dict(hidden=hid, alpha=alpha))
cands["mlp"] = best[1]
print("MLP:", best[2], f"val macroF1={best[0]:.3f}")
hp = dict(threshold=p_thr, random_forest=None, mlp=None)

# ---- Değerlendirme ----
def evaluate(name, split_name):
    p = cands[name].predict(X[split_name])
    c = class_metrics(y[split_name], p)
    e = event_metrics(parts[split_name], p, meta, DP)
    return p, c, e

summary = {}
for s in ["val", "test"]:
    for name in cands:
        _, c, e = evaluate(name, s)
        summary[(s, name)] = dict(macro_f1=c["macro_f1"], accuracy=c["accuracy"], cm=c["cm"].tolist(),
                                  **{k: v for k, v in e.items()})

# Seçim YALNIZCA doğrulama sonuçlarıyla (sözlük sırası):
# 1) kaçırılan kesinti sayısı, 2) yanlış alarm oranı (0.5 puanlık kova),
# 3) medyan algılama süresi (0.25 s kova), 4) macro-F1
def key(name):
    v = summary[("val", name)]
    return (v["n_missed"], round(v["fa_rate"] / 0.005), round(v["delay_median_s"] / 0.25), -v["macro_f1"])
selected = sorted(cands, key=key)[0]
print("SEÇİLEN:", selected)

rows = []
for (s, name), v in summary.items():
    rows.append(dict(split=s, model=name, macro_f1=v["macro_f1"], accuracy=v["accuracy"],
                     outages=v["n_outages"], missed=v["n_missed"], missed_rate=v["missed_rate"],
                     delay_median_s=v["delay_median_s"], delay_mean_s=v["delay_mean_s"],
                     delay_p95_s=v["delay_p95_s"], delay_max_s=v["delay_max_s"],
                     false_alarms=v["false_alarms"], healthy_decisions=v["n_healthy_decisions"],
                     fa_rate=v["fa_rate"], fa_per_hour=v["fa_per_hour"],
                     any_alarm_on_healthy=v["any_alarm_on_healthy_rate"]))
tab = pd.DataFrame(rows)
tab.to_csv(R / "metrics_summary.csv", index=False)
pd.set_option("display.width", 200)
print(tab.round(4).to_string(index=False))
for name in cands:
    print(f"\nTEST karışıklık matrisi — {name} (satır=gerçek, sütun=tahmin; 0 sağlıklı,1 bozulmuş,2 kullanılamaz)")
    print(np.array(summary[("test", name)]["cm"]))
    print("kaçırılan:", summary[("test", name)]["missed_runs"])

json.dump(dict(selected=selected, threshold_params=p_thr,
               summary={f"{s}/{n}": {k: v for k, v in val.items()} for (s, n), val in summary.items()}),
          open(R / "metrics_full.json", "w"), indent=1, default=str)

# Senaryo bazlı test macro-F1
parts["test"]["scenario"] = parts["test"].run_id.str.rsplit("_", n=1).str[0]
sc_rows = []
for name in cands:
    p = cands[name].predict(X["test"])
    for sc, g in parts["test"].groupby("scenario"):
        idx = g.index.to_numpy()
        sc_rows.append(dict(model=name, scenario=sc, accuracy=float((p[idx] == y["test"][idx]).mean())))
sc_tab = pd.DataFrame(sc_rows).pivot(index="scenario", columns="model", values="accuracy")
sc_tab.to_csv(R / "test_accuracy_by_scenario.csv")
print("\nTest doğruluğu (senaryo bazlı)\n", sc_tab.round(3))

# ---- Modelleri kaydet ----
joblib.dump(dict(models=cands, selected=selected, hyperparams=dict(rf=str(cands["random_forest"].get_params()["max_depth"]))),
            R / "candidates.joblib")

# ---- Zaman ekseni grafiği: test kümesinden bir kesinti+toparlanma koşusu ----
test_runs = meta[(meta.scenario == "kesinti_toparlanma") & meta.run_id.isin(parts["test"].run_id)]
run = test_runs.assign(d=test_runs.outage_end_s - test_runs.outage_start_s).sort_values("d").iloc[len(test_runs) // 2]
g = parts["test"][parts["test"].run_id == run.run_id]
idx = g.index.to_numpy()
fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True, gridspec_kw=dict(height_ratios=[1.1, 1.1, 1.4]))
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
for ax in axes:
    ax.axvspan(run.outage_start_s, run.outage_end_s, color="#9c9c9c", alpha=0.18, lw=0)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(MUTED); ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED); ax.grid(axis="y", color=GRID, lw=0.8)
t = g._t_true_s.to_numpy()
axes[0].step(t, g.label, where="post", color=INK, lw=2, label="Gerçek durum (referans)")
axes[0].set_title(f"Koşu {run.run_id} — gri bant: gerçek kesinti "
                  f"[{run.outage_start_s:.1f} s, {run.outage_end_s:.1f} s)", loc="left", color=INK, fontsize=11)
axes[1].step(t, cands[selected].predict(X["test"][idx]), where="post", color=BLUE, lw=2,
             label=f"Model kararı ({selected})")
axes[1].step(t, cands["threshold"].predict(X["test"][idx]), where="post", color=ORANGE, lw=1.5,
             ls="--", label="Sabit eşik kararı")
for ax in axes[:2]:
    ax.set_yticks([0, 1, 2]); ax.set_yticklabels([CLASSES[i] for i in range(3)], color=INK)
    ax.set_ylim(-0.3, 2.3); ax.legend(loc="upper right", frameon=False, fontsize=9)
axes[2].plot(t, g.aoi_s, color=BLUE, lw=2, label="Son geçerli paketin yaşı (AoI)")
axes[2].set_ylabel("AoI [s]", color=INK); axes[2].set_xlabel("Gerçek zaman [s]", color=INK)
axes[2].legend(loc="upper right", frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(R / "timeline_outage_recovery.png", dpi=140)
print("grafik:", run.run_id)
