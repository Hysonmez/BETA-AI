"""Sınıf bazlı ve olay bazlı değerlendirme."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

DETECT_GRACE_S = 0.5   # kesinti bitişinden sonra bu süre içindeki "kullanılamaz" kararı da algılama sayılır


def class_metrics(y, p):
    return dict(macro_f1=float(f1_score(y, p, average="macro", labels=[0, 1, 2], zero_division=0)),
                accuracy=float((y == p).mean()),
                cm=confusion_matrix(y, p, labels=[0, 1, 2]))


def event_metrics(df, pred, meta, decision_period_s):
    """df: run_id, _t_true_s, label sütunları; pred: aynı sıralı tahmin dizisi.

    - Olay: referans kaydındaki her gerçek kesinti aralığı [başlangıç, bitiş).
    - Algılama: t_true ∈ [başlangıç, bitiş + grace] aralığındaki ilk "kullanılamaz" kararı.
    - Kaçırılan kesinti: bu aralıkta hiç "kullanılamaz" kararı yoksa.
    - Algılama süresi: ilk "kullanılamaz" kararının gerçek zamanı - gerçek kesinti başlangıcı.
    - Yanlış alarm oranı: (gerçek etiket = sağlıklı iken "kullanılamaz" kararı sayısı)
                          / (gerçek etiket = sağlıklı olan karar sayısı).
      Ayrıca sağlıklı geçen her saat başına yanlış alarm sayısı verilir.
    """
    d = df[["run_id", "_t_true_s", "label"]].copy()
    d["pred"] = pred
    outages = meta.dropna(subset=["outage_start_s"])
    outages = outages[outages.run_id.isin(d.run_id.unique())]
    delays, missed = [], []
    g = dict(tuple(d.groupby("run_id")))
    for _, m in outages.iterrows():
        r = g[m.run_id]
        w = r[(r._t_true_s >= m.outage_start_s) & (r._t_true_s <= m.outage_end_s + DETECT_GRACE_S) & (r.pred == 2)]
        if len(w):
            delays.append(float(w._t_true_s.iloc[0] - m.outage_start_s))
        else:
            missed.append(m.run_id)
    healthy = d.label == 0
    fa = int(((d.pred == 2) & healthy).sum())
    n_h = int(healthy.sum())
    delays = np.array(delays)
    return dict(
        n_outages=len(outages), n_missed=len(missed), missed_rate=len(missed) / max(len(outages), 1),
        missed_runs=missed,
        delay_mean_s=float(delays.mean()) if delays.size else np.nan,
        delay_median_s=float(np.median(delays)) if delays.size else np.nan,
        delay_p95_s=float(np.percentile(delays, 95)) if delays.size else np.nan,
        delay_max_s=float(delays.max()) if delays.size else np.nan,
        false_alarms=fa, n_healthy_decisions=n_h, fa_rate=fa / max(n_h, 1),
        fa_per_hour=fa / max(n_h * decision_period_s / 3600, 1e-9),
        any_alarm_on_healthy_rate=float(((d.pred != 0) & healthy).sum() / max(n_h, 1)),
    )
