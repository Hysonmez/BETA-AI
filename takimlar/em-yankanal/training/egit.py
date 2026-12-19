#!/usr/bin/env python3
"""Eğitim (kart dışında, scikit-learn ile) ve ONNX'e yazma (yalnızca onnx ile elle kurulmuş çizge).
Kullanım (takım klasöründen):
  python3 training/egit.py --egitim veri/oturum_a_20261218_0802/kesif [--egitim ...] [--test-seti test-seti]
Sınıflar: ortam | telefon (bosta, cpu, ekran_kapali) | kamera (kamera_arka)
Model: standartlaştırma + çok sınıflı lojistik regresyon, 3 öznitelik. ONNX: Sub, Div, Gemm, Softmax, ArgMax (opset 13, ir 8).
"""
import argparse, glob, json, os, sys
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(KOK, "src"))
from ozellik import csv_ozellik, OZNITELIKLER

ESLE = {"ortam": "ortam", "bosta": "telefon", "cpu": "telefon", "ekran_kapali": "telefon", "kamera_arka": "kamera"}
SINIFLAR = ["ortam", "telefon", "kamera"]


def oturum_yukle(klasor):
    X, y = [], []
    for yol in sorted(glob.glob(os.path.join(klasor, "*_r[0-9].csv"))):
        k = os.path.basename(yol)[:-4].rsplit("_r", 1)[0]
        if k in ESLE:
            X.append(csv_ozellik(yol)); y.append(SINIFLAR.index(ESLE[k]))
    return np.array(X, np.float32), np.array(y)


def test_yukle(klasor):
    X, y = [], []
    for i, s in enumerate(SINIFLAR):
        for yol in sorted(glob.glob(os.path.join(klasor, "kayitlar", s, "*.csv"))):
            X.append(csv_ozellik(yol)); y.append(i)
    return np.array(X, np.float32), np.array(y)


def onnx_kur(sc, lr):
    t = lambda ad, a: numpy_helper.from_array(np.asarray(a, np.float32), ad)
    gr = helper.make_graph(
        [helper.make_node("Sub", ["girdi", "ort"], ["c"]), helper.make_node("Div", ["c", "std"], ["z"]),
         helper.make_node("Gemm", ["z", "W", "b"], ["logit"], transB=1),
         helper.make_node("Softmax", ["logit"], ["olasilik"], axis=1),
         helper.make_node("ArgMax", ["olasilik"], ["etiket"], axis=1, keepdims=0)],
        "em_yankanal",
        [helper.make_tensor_value_info("girdi", TensorProto.FLOAT, [None, len(OZNITELIKLER)])],
        [helper.make_tensor_value_info("olasilik", TensorProto.FLOAT, [None, len(SINIFLAR)]),
         helper.make_tensor_value_info("etiket", TensorProto.INT64, [None])],
        [t("ort", sc.mean_), t("std", sc.scale_), t("W", lr.coef_), t("b", lr.intercept_)])
    m = helper.make_model(gr, opset_imports=[helper.make_opsetid("", 13)]); m.ir_version = 8
    onnx.checker.check_model(m)
    return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--egitim", action="append", required=True); ap.add_argument("--test-seti")
    a = ap.parse_args()
    parcalar = [oturum_yukle(k if os.path.isabs(k) else os.path.join(KOK, k)) for k in a.egitim]
    X = np.vstack([p[0] for p in parcalar]); y = np.concatenate([p[1] for p in parcalar])
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(sc.transform(X), y)
    m = onnx_kur(sc, lr)
    os.makedirs(os.path.join(KOK, "model"), exist_ok=True)
    onnx.save(m, os.path.join(KOK, "model", "model.onnx"))
    json.dump({"siniflar": SINIFLAR, "oznitelikler": OZNITELIKLER, "esleme": ESLE, "egitim_oturumlari": a.egitim,
               "egitim_kayit_sayisi": int(len(y))}, open(os.path.join(KOK, "model", "model_meta.json"), "w"), ensure_ascii=False, indent=1)
    import onnxruntime as ort
    s = ort.InferenceSession(os.path.join(KOK, "model", "model.onnx"), providers=["CPUExecutionProvider"])
    fark = float(np.abs(s.run(["olasilik"], {"girdi": X})[0] - lr.predict_proba(sc.transform(X))).max())
    print(f"eğitim kaydı {len(y)}; ONNX ile sklearn olasılık farkı (en büyük) {fark:.2e}; eğitim doğruluğu {(s.run(['etiket'], {'girdi': X})[0] == y).mean():.3f}")
    if a.test_seti:
        Xt, yt = test_yukle(a.test_seti if os.path.isabs(a.test_seti) else os.path.join(KOK, a.test_seti))
        pt = s.run(["etiket"], {"girdi": Xt})[0]
        print(f"test-seti: {int((pt == yt).sum())}/{len(yt)} doğru (ayrıntı için src/degerlendir.py)")


if __name__ == "__main__":
    main()
