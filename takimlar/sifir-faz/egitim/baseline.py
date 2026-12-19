"""Karşılaştırma modeli: elle seçilmiş akustik öznitelikler + Random Forest.
"Neden derin öğrenme?" sorusunun yanıtı. Bölme CNN ile aynıdır (panel bazlı).

    python egitim/baseline.py --veri veri --dogrulama-panel 5 --test-panel 6
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier

K = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, K)
from ortak import bolme, yukle  # noqa: E402
from onisleme import KESIT, SR, kes_normalle  # noqa: E402
from metrik import rapor  # noqa: E402

PAY = 48
ADLAR = ["sonum_suresi_ms", "baskin_frekans_hz", "spektral_merkez_hz", "spektral_genislik_hz",
         "spektral_rolloff_hz", "ilk20ms_enerji_orani", "sifir_gecis_orani"] + [f"bant{i}_enerji" for i in range(8)]


def oznitelik(x):
    x = kes_normalle(x[PAY: PAY + KESIT])
    zarf = np.sqrt(np.convolve(x ** 2, np.ones(80) / 80, mode="same")) + 1e-9
    db = 20 * np.log10(zarf / zarf.max())
    tepe = int(np.argmax(zarf))
    alt = np.nonzero(db[tepe:] < -20)[0]
    sonum = (alt[0] if len(alt) else len(db) - tepe) / SR * 1000
    S = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    p = S / S.sum()
    merkez = float((f * p).sum())
    genislik = float(np.sqrt(((f - merkez) ** 2 * p).sum()))
    rolloff = float(f[np.searchsorted(np.cumsum(p), 0.85)])
    ilk = float((x[: int(0.02 * SR)] ** 2).sum() / ((x ** 2).sum() + 1e-9))
    zcr = float(np.mean(np.abs(np.diff(np.sign(x))) > 0))
    sinirlar = np.geomspace(100, SR / 2, 9)
    bant = [float(p[(f >= lo) & (f < hi)].sum()) for lo, hi in zip(sinirlar[:-1], sinirlar[1:])]
    return [sonum, float(f[np.argmax(S)]), merkez, genislik, rolloff, ilk, zcr] + bant


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", default=os.path.join(K, "..", "veri"))
    ap.add_argument("--dogrulama-panel", type=int, default=5)
    ap.add_argument("--test-panel", type=int, default=6)
    ap.add_argument("--cikti", default=os.path.join(K, "..", "model", "baseline_raporu.json"))
    a = ap.parse_args()
    X, y, panel, _, _ = yukle(a.veri, PAY)
    O = np.array([oznitelik(x) for x in X])
    tr, va, te = bolme(panel, a.dogrulama_panel, a.test_panel)
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=2,
                                random_state=0, n_jobs=-1).fit(O[tr], y[tr])
    sonuc = {"model": "Random Forest (300 ağaç) + 15 elle seçilmiş öznitelik",
             "dogrulama": rapor(y[va], rf.predict(O[va]))}
    if te.any():
        sonuc["test"] = rapor(y[te], rf.predict(O[te]))
    sonuc["oznitelik_onemi"] = dict(sorted(zip(ADLAR, np.round(rf.feature_importances_, 4).tolist()),
                                           key=lambda t: -t[1]))
    os.makedirs(os.path.dirname(os.path.abspath(a.cikti)), exist_ok=True)
    with open(a.cikti, "w", encoding="utf-8") as f:
        json.dump(sonuc, f, indent=2, ensure_ascii=False)
    print(json.dumps(sonuc, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
