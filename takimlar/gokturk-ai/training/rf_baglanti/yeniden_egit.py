"""RF bağlantı sağlığı modelini tek komutla yeniden eğitir ve Gemstone için ONNX'e çevirir.

Kullanım:
    pip install scikit-learn pandas numpy skl2onnx onnxruntime
    python yeniden_egit.py                                  # mevcut modeli yeniden üretir
    python yeniden_egit.py --ek-veri kendi_kayitlarim.csv   # kendi verinizi eğitime ekler
    python yeniden_egit.py --derinlik 20 --agac 500         # farklı ayarla dener

Girdi: --tablo ile verilen eğitim tablosu (9 öznitelik + sinif + koşu bazlı train/val/test ayrımı).
  Tablo repoda yoktur; simülasyon betikleri (step1, step4) ile yeniden üretilir, bkz. training/README.md.
--ek-veri: aynı 9 öznitelik sütunu ve "sinif" sütunu (0 sağlıklı, 1 bozulmuş, 2 kullanılamaz) olan bir CSV.
  İsterseniz "split" sütunu verin (train/val/test); yoksa tümü eğitime eklenir.
  Öznitelikleri features.py (LinkFeatureExtractor) ile hesaplayın; tanımlar bire bir aynı olmalı.

Çıktı: cikti/model.onnx, cikti/model.joblib, cikti/rapor.json.
ONNX arayüzü mevcut modelle aynıdır (girdi "features" float32 [N,9]; çıktılar "label", "probabilities"),
yani kartta yalnızca model/rf_baglanti.onnx dosyasının yerine koymak yeter.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score

BURA = Path(__file__).resolve().parent
OZ = ["aoi_s", "since_last_rx_s", "loss_rate_w", "loss_rate_short", "lat_mean_w_s",
      "lat_p95_w_s", "lat_mean_short_s", "jitter_w_s", "max_seq_gap_w"]
SINIF = ["sağlıklı", "bozulmuş", "kullanılamaz"]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--tablo", type=Path, default=BURA / "data" / "egitim_tablosu_v1v2.csv.gz")
ap.add_argument("--ek-veri", type=Path, action="append", default=[])
ap.add_argument("--agac", type=int, default=300)
ap.add_argument("--derinlik", type=int, default=15)
ap.add_argument("--yaprak", type=int, default=1)
ap.add_argument("--cikti", type=Path, default=BURA / "cikti")
a = ap.parse_args()

D = pd.read_csv(a.tablo)
for yol in a.ek_veri:
    E = pd.read_csv(yol)
    eksik = [c for c in OZ + ["sinif"] if c not in E.columns]
    if eksik:
        raise SystemExit(f"{yol}: eksik sütun {eksik}")
    E = E.assign(src=yol.stem, split=E["split"] if "split" in E.columns else "train",
                 run_id=E["run_id"] if "run_id" in E.columns else yol.stem)
    D = pd.concat([D, E[["src", "run_id", "split", "sinif"] + OZ]], ignore_index=True)
    print(f"+ {yol.name}: {len(E)} satır, sınıflar {np.bincount(E.sinif, minlength=3)}")

tr, va, te = (D[D.split == s] for s in ("train", "val", "test"))
print(f"eğitim {len(tr)} · doğrulama {len(va)} · test {len(te)} satır")

model = RandomForestClassifier(n_estimators=a.agac, max_depth=a.derinlik, min_samples_leaf=a.yaprak,
                               n_jobs=-1, random_state=0).fit(tr[OZ].to_numpy(), tr.sinif)

rapor = {"ayarlar": {"agac": a.agac, "derinlik": a.derinlik, "yaprak": a.yaprak}}
for ad, d in (("doğrulama", va), ("test", te)):
    p = model.predict(d[OZ].to_numpy())
    rapor[ad] = {"n": len(d), "macroF1": round(f1_score(d.sinif, p, average="macro"), 4),
                 "karisiklik": confusion_matrix(d.sinif, p, labels=[0, 1, 2]).tolist()}
    print(f"\n== {ad} (macro-F1 {rapor[ad]['macroF1']}) ==")
    print(classification_report(d.sinif, p, labels=[0, 1, 2], target_names=SINIF, digits=3, zero_division=0))
    for src, g in d.groupby("src"):
        rapor[ad][f"macroF1_{src}"] = round(f1_score(g.sinif, model.predict(g[OZ].to_numpy()), average="macro"), 4)

a.cikti.mkdir(parents=True, exist_ok=True)
joblib.dump(model, a.cikti / "model.joblib", compress=3)

from skl2onnx import to_onnx
from skl2onnx.common.data_types import FloatTensorType
onx = to_onnx(model, initial_types=[("features", FloatTensorType([None, len(OZ)]))],
              options={id(model): {"zipmap": False}}, target_opset=17)
(a.cikti / "model.onnx").write_bytes(onx.SerializeToString())

# ONNX ile scikit-learn aynı kararı veriyor mu? (test kümesinde)
import onnxruntime as ort
s = ort.InferenceSession(str(a.cikti / "model.onnx"), providers=["CPUExecutionProvider"])
x = te[OZ].to_numpy(np.float32)
uyum = float((s.run(None, {"features": x})[0] == model.predict(x)).mean())
rapor["onnx_sklearn_uyumu_test"] = round(uyum, 5)
json.dump(rapor, open(a.cikti / "rapor.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"\nONNX ↔ scikit-learn uyumu (test): %{uyum * 100:.2f}")
print(f"Kaydedildi: {a.cikti / 'model.onnx'}  → kartta model/rf_baglanti.onnx yerine koyun.")
