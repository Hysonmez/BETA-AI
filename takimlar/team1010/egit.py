"""Repo kökünden: py -B takimlar/team1010/egit.py"""

import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

for degisken in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[degisken] = "1"

from src.kaynak import BASLIK
from training.deney import ilk_olcum, yukle
from training.ufuklar import tam_egit
from training.veri import AYRIM, dogrula, dosya_bul, gun_oku


def yaz(yol, icerik):
    yol.write_text(json.dumps(icerik, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                   encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description="Kilitli teste dokunmadan +30 s katkısını ölç.")
    p.add_argument("--veri", help="processed-data.csv yolu")
    p.add_argument("--tam", action="store_true", help="DEVAM ise 1–30 s modelini ve aralıkları hazırla")
    args = p.parse_args()
    yol = dosya_bul(args.veri)
    basla = perf_counter()
    bilgi = dogrula(yol)
    e, d = yukle(yol, "egitim"), yukle(yol, "dogrulama")
    rapor, model = ilk_olcum(e, d)
    rapor.update(kaynak=bilgi, sure_sn=round(perf_counter() - basla, 2))
    kok = Path(tempfile.gettempdir()) / "opencode" / "team1010-kayip-pencere"
    kok.mkdir(parents=True, exist_ok=True)
    cikti = Path(tempfile.mkdtemp(dir=kok, prefix="olcum-"))
    yaz(cikti / "karar.json", rapor)
    yaz(cikti / "model30.json", model)
    for ad, s in rapor["sonuclar"].items():
        print(f"\n{ad}: {s['n']} pencere")
        for k, v in s.items():
            if isinstance(v, dict):
                print(f"  {k:12} MAE {v['mae']:.6f}  P95 {v['p95']:.6f}")
    print(f"\n{rapor['karar']} | {rapor['secim']} | Ayrıntılar: {cikti}")
    if args.tam and rapor["karar"] == "DEVAM":
        kal = yukle(yol, "kalibrasyon")
        dosya = cikti / "nem.json"
        tam = tam_egit(e, kal, d, rapor, model, dosya)
        tam["sure_sn"] = round(perf_counter() - basla, 2)
        tam["model_sha256"] = sha256(dosya.read_bytes()).hexdigest()
        yaz(cikti / "dogrulama.json", tam)
        # Önceden seçilmiş ilk doğrulama penceresi yalnız akış provası içindir.
        _, _, gun = next(gun_oku(yol, *AYRIM["dogrulama"]))
        with (cikti / "oynat.csv").open("x", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(BASLIK)
            w.writerows((i, *o) for i, o in enumerate(gun[:90]))
        print(f"1–30 s MAE: {tam['tum_mae']} | SHA256: {tam['model_sha256']}")
        print("Model ve ölçüm dosyaları:", cikti)


if __name__ == "__main__":
    main()
