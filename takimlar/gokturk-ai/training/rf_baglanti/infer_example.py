"""O1 teslim paketini yeniden yükleyip örnek girdilerde çalıştırır ve beklenen çıktılarla karşılaştırır.

Çalıştırma (o1_export klasörü içinde):  python infer_example.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
spec = json.load(open(HERE / "feature_spec.json", encoding="utf-8"))
names = spec["feature_order"]

# --- A) Öznitelik vektörlerinden tahmin ---
X = pd.read_csv(HERE / "sample_inputs.csv")[names].to_numpy()
exp = pd.read_csv(HERE / "sample_expected.csv")

import joblib
model = joblib.load(HERE / "model.joblib")
pred_joblib = model.predict(X)
print("joblib   eşleşme:", (pred_joblib == exp.expected_class).sum(), "/", len(exp))

if spec["model_files"]["onnx"]:
    import onnxruntime as ort
    sess = ort.InferenceSession(str(HERE / "model.onnx"), providers=["CPUExecutionProvider"])
    lab, prob = sess.run(None, {"features": X.astype(np.float32)})
    print("onnx     eşleşme:", (lab == exp.expected_class).sum(), "/", len(exp),
          "| maks |p_onnx - p_beklenen| =",
          float(np.abs(prob - exp[[c for c in exp.columns if c.startswith("p_")]].to_numpy()).max()))

# --- B) Ham paket akışından uçtan uca: öznitelik çıkarıcı + model ---
from features import LinkFeatureExtractor
t, f = spec["timing"], spec["fill_values"]
fx = LinkFeatureExtractor(t["packet_period_s"], t["window_s"], t["short_window_s"],
                          f["lat_fill_s"], f["jitter_fill_s"], f["age_clip_s"])
stream = pd.read_csv(HERE / "sample_packet_stream.csv")
ref = pd.read_csv(HERE / "sample_stream_expected.csv")
i, feats = 0, []
s, tx, rt = stream.seq.to_numpy(), stream.tx_ts_s.to_numpy(), stream.rx_time_s.to_numpy()
for t_now in ref.t_decision_s:                       # paket gelmese de periyodik karar
    while i < len(rt) and rt[i] <= t_now:
        fx.on_packet(s[i], tx[i], rt[i]); i += 1
    feats.append(fx.features(t_now))
F = np.vstack(feats)
print("akış öznitelik maks fark:", float(np.abs(F - ref[names].to_numpy()).max()))
p = model.predict(F)
print("akış karar eşleşmesi:", int((p == ref.expected_class).sum()), "/", len(ref))
cm = spec["class_map"]
print("ilk kesinti kararları:", [(float(a), cm[str(b)]) for a, b in zip(ref.t_decision_s, p) if b == 2][:3])
