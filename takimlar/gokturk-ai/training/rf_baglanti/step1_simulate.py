"""Adım 1-2: senaryo üretimi -> alıcı kaydı -> öznitelik + etiket."""
import time
from pathlib import Path
from rfsim.channel_sim import generate_all
from rfsim.dataset import build_dataset

D = Path(__file__).parent / "data"
D.mkdir(exist_ok=True)
t0 = time.time()
ref, rx, meta = generate_all()
ref.to_csv(D / "reference_log.csv.gz", index=False)
rx.to_csv(D / "receiver_log.csv.gz", index=False)
meta.to_csv(D / "runs_meta.csv", index=False)
ds = build_dataset(ref, rx, meta)
ds.to_csv(D / "dataset.csv.gz", index=False)
print(f"{len(meta)} koşu, {len(ref)} paket ({(~ref.delivered).sum()} kayıp), {len(ds)} karar örneği, {time.time()-t0:.1f}s")
ds["scenario"] = ds.run_id.str.rsplit("_", n=1).str[0]
print(ds.groupby("scenario").label.value_counts(normalize=True).unstack().round(3))
