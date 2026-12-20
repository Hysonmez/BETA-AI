"""Haberleşme katmanı simülasyon verisi (v2): konuma bağlı RF + geçici optik + kanal seçimi + paket olay logu."""
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from rfsim.config import FEAT, LABEL
from rfsim.features import FEATURE_NAMES, LinkFeatureExtractor
from comms_sim.simulate import generate_all

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "comms_v2"
OUT.mkdir(parents=True, exist_ok=True)

model = joblib.load(ROOT / "o1_export" / "model.joblib")     # önceki adımda eğitilen RF sağlık modeli
feat_cfg = dict(FEAT, names=FEATURE_NAMES)
t0 = time.time()
D = generate_all(model, feat_cfg, LABEL, LinkFeatureExtractor)
files = dict(meta="runs_meta.csv", states="uav_states.csv.gz", truth="link_truth.csv.gz",
             rf_ref="rf_reference_log.csv.gz", rf_rx="rf_receiver_log.csv.gz",
             beacons="optical_beacon_log.csv.gz", decisions="decisions.csv.gz", events="packet_events.csv.gz")
for k, fn in files.items():
    D[k].to_csv(OUT / fn, index=False, float_format="%.6g")
print(f"{len(D['meta'])} koşu, {time.time() - t0:.0f} s")
for k, fn in files.items():
    print(f"  {fn:28s} {len(D[k]):>8d} satır  {(OUT / fn).stat().st_size / 1e6:6.1f} MB")
