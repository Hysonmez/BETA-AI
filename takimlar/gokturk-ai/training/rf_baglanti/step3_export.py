"""Adım 4: O1 teslim paketi (o1_export/)."""
import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from rfsim.config import SIM, FEAT, LABEL, CLASSES
from rfsim.features import FEATURE_NAMES, FEATURE_DOC
from rfsim.dataset import features_for_run, decision_times

ROOT = Path(__file__).parent
R, D, O = ROOT / "results", ROOT / "data", ROOT / "o1_export"
O.mkdir(exist_ok=True)

c = joblib.load(R / "candidates.joblib")
models, sel = c["models"], c["selected"]
model = models[sel]
split = json.load(open(R / "split.json"))
ds = pd.read_csv(D / "dataset.csv.gz")
test = ds[ds.run_id.map(split) == "test"].reset_index(drop=True)

# 1) Model: joblib (Python referansı) + ONNX (gömülü çalışma için)
joblib.dump(model, O / "model.joblib", compress=3)
onnx_ok = False
try:
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import FloatTensorType
    import onnxruntime as ort
    onx = to_onnx(model, initial_types=[("features", FloatTensorType([None, len(FEATURE_NAMES)]))],
                  options={id(model): {"zipmap": False}}, target_opset=17)
    (O / "model.onnx").write_bytes(onx.SerializeToString())
    onnx_ok = True
except Exception as e:  # pragma: no cover
    print("ONNX dışa aktarma başarısız:", e)
models["threshold"].to_json(O / "threshold_fallback.json")

# 2) Öznitelik çıkarıcı (O1'de aynı mantık yeniden uygulanmalı ya da bu dosya kullanılmalı)
shutil.copy(ROOT / "rfsim" / "features.py", O / "features.py")

# 3) Spesifikasyon
spec = dict(
    selected_model=sel, sklearn_version=sklearn.__version__,
    model_files=dict(joblib="model.joblib", onnx="model.onnx" if onnx_ok else None,
                     threshold_fallback="threshold_fallback.json"),
    onnx_io=dict(input="features: float32 [N, 9]", outputs=["label: int64 [N]", "probabilities: float32 [N, 3]"]),
    preprocessing=("Yok (Random Forest ölçeksiz çalışır). MLP seçilseydi StandardScaler pipeline içinde "
                   "ve yalnızca eğitim verisine uydurulmuş olarak model dosyasına gömülüdür."),
    feature_order=FEATURE_NAMES,
    features={n: dict(index=i, unit=FEATURE_DOC[n][0], definition=FEATURE_DOC[n][1]) for i, n in enumerate(FEATURE_NAMES)},
    timing=dict(packet_period_s=SIM["packet_period_s"], window_s=FEAT["window_s"],
                short_window_s=FEAT["short_window_s"], decision_period_s=FEAT["decision_period_s"],
                first_decision_after_s=FEAT["first_decision_s"]),
    fill_values=dict(lat_fill_s=FEAT["lat_fill_s"], jitter_fill_s=FEAT["jitter_fill_s"], age_clip_s=FEAT["age_clip_s"]),
    class_map={str(k): v for k, v in CLASSES.items()},
    label_definition=dict(LABEL, note="GEÇİCİ görev sınırları; etiketler yalnızca simülatör referans kaydından üretildi."),
    clock_assumption=("tx_ts, gönderici saatinde paket üretim zamanıdır ve pakete gömülüdür. aoi_s ve gecikme "
                      "öznitelikleri alıcı-verici saatlerinin ~birkaç ms içinde senkron olduğunu (GNSS/PTP) varsayar; "
                      "eğitimde N(0, 2 ms) ofset simüle edildi. since_last_rx_s senkron gerektirmez."),
    input_contract=("Her alınan paket için on_packet(seq, tx_ts_s, rx_time_s) alım sırasıyla çağrılır; "
                    "her decision_period_s'de paket gelmese de features(t_now) çağrılıp model çalıştırılır."),
)
json.dump(spec, open(O / "feature_spec.json", "w"), indent=2, ensure_ascii=False)

# 4) Örnek öznitelik girdileri + beklenen çıktılar (her sınıftan, test kümesinden)
rng = np.random.default_rng(0)
idx = np.concatenate([rng.choice(np.where(test.label == k)[0], 5, replace=False) for k in range(3)])
samp = test.loc[idx, ["run_id", "t_decision_s"] + FEATURE_NAMES].reset_index(drop=True)
Xs = samp[FEATURE_NAMES].to_numpy()
proba = model.predict_proba(Xs)
exp = pd.DataFrame(dict(expected_class=model.predict(Xs)))
exp["expected_name"] = exp.expected_class.map(CLASSES)
for k in range(3):
    exp[f"p_{CLASSES[k]}"] = proba[:, k].round(6)
exp["reference_label"] = test.loc[idx, "label"].to_numpy()
samp.to_csv(O / "sample_inputs.csv", index=False, float_format="%.9g")
exp.to_csv(O / "sample_expected.csv", index=False)

# 5) Ham paket akışı örneği (öznitelik çıkarıcının O1'de doğrulanması için)
meta = pd.read_csv(D / "runs_meta.csv")
rx = pd.read_csv(D / "receiver_log.csv.gz")
run_id = "kesinti_toparlanma_014"
stream = rx[rx.run_id == run_id].sort_values("rx_time_s")[["seq", "tx_ts_s", "rx_time_s"]]
stream.to_csv(O / "sample_packet_stream.csv", index=False, float_format="%.9g")
F = features_for_run(rx[rx.run_id == run_id])
se = pd.DataFrame(F, columns=FEATURE_NAMES)
se.insert(0, "t_decision_s", decision_times())
se["expected_class"] = model.predict(F)
se.to_csv(O / "sample_stream_expected.csv", index=False, float_format="%.9g")

shutil.copy(ROOT / "infer_example.py", O / "infer_example.py")
for f in sorted(O.iterdir()):
    print(f"{f.name:32s} {f.stat().st_size/1024:9.1f} KB")
