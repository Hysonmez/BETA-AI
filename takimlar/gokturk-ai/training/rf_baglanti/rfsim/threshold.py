"""Sabit eşik yöntemi (baseline). Yalnızca alıcı öznitelikleri üzerinde kural."""
import itertools
import json
import numpy as np
from sklearn.metrics import f1_score

from .features import FEATURE_NAMES

IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}

GRID = dict(
    aoi_deg_s=[0.15, 0.2, 0.3, 0.4],
    loss_deg=[0.05, 0.1, 0.15, 0.2],
    lat_p95_deg_s=[0.15, 0.2, 0.25, 0.3],
    aoi_unu_s=[0.3, 0.5, 0.75, 1.0, 1.5],
    loss_short_unu=[0.4, 0.6, 0.8, 1.01],
    lat_short_unu_s=[0.4, 0.5, 0.6, 2.5],
)


def predict(X, p):
    """2 = kullanılamaz, 1 = bozulmuş, 0 = sağlıklı. Kullanılamaz kuralı önceliklidir."""
    aoi, lw, ls = X[:, IDX["aoi_s"]], X[:, IDX["loss_rate_w"]], X[:, IDX["loss_rate_short"]]
    p95, lms = X[:, IDX["lat_p95_w_s"]], X[:, IDX["lat_mean_short_s"]]
    y = np.zeros(len(X), dtype=int)
    y[(aoi > p["aoi_deg_s"]) | (lw > p["loss_deg"]) | (p95 > p["lat_p95_deg_s"])] = 1
    y[(aoi > p["aoi_unu_s"]) | (ls > p["loss_short_unu"]) | (lms > p["lat_short_unu_s"])] = 2
    return y


def fit(X_val, y_val):
    """Doğrulama kümesinde ızgara araması, macro-F1 en yüksek eşik seti."""
    best, best_p = -1, None
    keys = list(GRID)
    for vals in itertools.product(*GRID.values()):
        p = dict(zip(keys, vals))
        if p["aoi_unu_s"] <= p["aoi_deg_s"]:
            continue
        f = f1_score(y_val, predict(X_val, p), average="macro", labels=[0, 1, 2], zero_division=0)
        if f > best:
            best, best_p = f, p
    return best_p, best


class ThresholdModel:
    def __init__(self, params):
        self.params = params

    def predict(self, X):
        return predict(np.asarray(X, float), self.params)

    def to_json(self, path):
        with open(path, "w") as f:
            json.dump(dict(type="threshold", params=self.params, feature_names=FEATURE_NAMES), f, indent=2)
