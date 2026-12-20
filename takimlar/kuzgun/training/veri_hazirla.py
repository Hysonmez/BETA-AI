#!/usr/bin/env python3
"""STEAD (SeisBench biçimi) yerel deprem kayıtlarını eğitime hazır ivme dalgalarına çevirir.

    python3 training/veri_hazirla.py --stead /workspace/seisbench/datasets/stead --cikti /workspace/veri

Her kayıt için: ortalama çıkarma -> zaman türevi (hız -> ivme; STEAD kanalları HH/BH/EH/SH/HL hız
ölçerdir, sayım biriminde, alet tepkisi giderilmemiş) -> 1-20 Hz bant geçiren (FFT, kosinüs kenarlı)
-> tepe mutlak değere bölme (birim tepe). Mutlak genlik eğitimde rastgele PGA ile yeniden verilir.

Bölme olay bazında ayrıktır: SeisBench/EQTransformer'ın test kümesindeki olayların (source_id) hiçbir kaydı
eğitim ya da geliştirme kümesine girmez; geliştirme kümesi için de aynısı yapılır.

Çıktı: <cikti>/stead_{train,dev,test}.npz
  dalga (N, 6000, 3) float16 [Z, N, E], p (N,) ve s (N,) örnek indisi, olay (N,) int, mag, mesafe_km, satir
SeisBench paketi gerekmez: HDF5 doğrudan h5py ile okunur (trace_name = "blok$satir,:3,:6000").
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HZ = 100.0
BANT = (1.0, 20.0)


def bant_gecir(x: np.ndarray, alt: float = BANT[0], ust: float = BANT[1], hz: float = HZ,
               gecis: float = 0.5) -> np.ndarray:
    """x: (..., T). Kosinüs geçişli FFT bant geçiren süzgeç (sıfır faz)."""
    n = x.shape[-1]
    f = np.fft.rfftfreq(n, 1 / hz)
    h = np.zeros_like(f)
    gecir = (f >= alt) & (f <= ust)
    h[gecir] = 1.0
    alt_k = (f >= alt - gecis) & (f < alt)
    h[alt_k] = 0.5 - 0.5 * np.cos(np.pi * (f[alt_k] - (alt - gecis)) / gecis)
    ust_k = (f > ust) & (f <= ust + gecis * 4)
    h[ust_k] = 0.5 + 0.5 * np.cos(np.pi * (f[ust_k] - ust) / (gecis * 4))
    return np.fft.irfft(np.fft.rfft(x, axis=-1) * h, n=n, axis=-1)


def ivmeye_cevir(dalga_ct: np.ndarray) -> np.ndarray:
    """(3, T) hız (sayım) -> birim tepeli, bant sınırlı ivme (3, T)."""
    x = dalga_ct.astype(np.float64)
    x = x - x.mean(axis=-1, keepdims=True)
    # kenar etkisini azaltmak için %5 Tukey penceresi
    n = x.shape[-1]
    k = int(0.05 * n)
    pencere = np.ones(n)
    pencere[:k] = 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    pencere[-k:] = pencere[:k][::-1]
    a = np.gradient(x * pencere, 1 / HZ, axis=-1)
    a = bant_gecir(a)
    tepe = np.abs(a).max()
    return a / tepe if tepe > 0 else a


def konum_coz(trace_name: str):
    if "$" not in trace_name:
        return trace_name, (slice(None),)
    blok, konum = trace_name.split("$")
    dilimler = []
    for parca in konum.replace(" ", "").split(","):
        s = parca.split(":")
        if len(s) == 1:
            dilimler.append(int(s[0]))
        else:
            dilimler.append(slice(*(int(v) if v else None for v in s)))
    return blok, tuple(dilimler)


def secim_yap(meta, args):
    import pandas as pd

    m = meta[(meta["trace_category"] == "earthquake_local")
             & meta["trace_p_arrival_sample"].notna() & meta["trace_s_arrival_sample"].notna()].copy()
    m["sp_sn"] = (m["trace_s_arrival_sample"] - m["trace_p_arrival_sample"]) / HZ
    m = m[(m["sp_sn"] > 0.3) & (m["sp_sn"] < 25.0)]
    if "source_distance_km" in m:
        m = m[m["source_distance_km"] <= args.en_fazla_mesafe]
    if "trace_snr_db" in m:
        snr = m["trace_snr_db"].astype(str).str.strip("[]").str.split().apply(
            lambda v: np.nanmean([float(t) for t in v if t.lower() != "nan"]) if len(v) else np.nan)
        m = m[pd.to_numeric(snr, errors="coerce") >= args.en_az_snr]

    test_olay = set(m.loc[m["split"] == "test", "source_id"])
    dev_olay = set(m.loc[m["split"] == "dev", "source_id"]) - test_olay
    m["bolum"] = "train"
    m.loc[m["source_id"].isin(dev_olay), "bolum"] = "dev"
    m.loc[m["source_id"].isin(test_olay), "bolum"] = "test"

    rng = np.random.default_rng(args.tohum)
    secilen = {}
    for bolum, sinir in (("train", args.egitim), ("dev", args.gelistirme), ("test", args.test)):
        b = m[m["bolum"] == bolum]
        # Olay başına en fazla k kayıt (aynı depremin çok istasyonlu kopyaları baskın olmasın)
        b = b.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
        b = b.groupby("source_id", sort=False).head(args.olay_basina)
        secilen[bolum] = b.head(sinir)
        print(f"{bolum}: uygun {len(m[m['bolum'] == bolum])} kayıt / {m.loc[m['bolum'] == bolum, 'source_id'].nunique()} olay"
              f" -> seçilen {len(secilen[bolum])} kayıt / {secilen[bolum]['source_id'].nunique()} olay")
    return secilen


def bolum_yaz(h5, secim, yol: Path) -> None:
    g = h5["data"]
    boyut_sirasi = "CW"
    if "data_format" in h5 and "dimension_order" in h5["data_format"]:
        v = h5["data_format"]["dimension_order"][()]
        boyut_sirasi = v.decode() if isinstance(v, bytes) else str(v)
    adlar = secim["trace_name"].tolist()
    sira = np.argsort([konum_coz(a)[0] + f"{i:09d}" for i, a in enumerate(adlar)])   # blok sırasıyla oku
    n = len(adlar)
    dalga = np.zeros((n, 6000, 3), dtype=np.float16)
    gecerli = np.ones(n, dtype=bool)
    bas = time.time()
    for j, i in enumerate(sira):
        blok, konum = konum_coz(adlar[i])
        w = np.asarray(g[blok][konum], dtype=np.float64)
        if boyut_sirasi.upper().startswith("W"):
            w = w.T
        if w.shape != (3, 6000) or not np.isfinite(w).all() or np.abs(w).max() == 0:
            gecerli[i] = False
            continue
        dalga[i] = ivmeye_cevir(w).T.astype(np.float16)
        if j % 5000 == 0 and j:
            print(f"  {yol.name}: {j}/{n} ({(time.time() - bas) / j * (n - j) / 60:.1f} dk kaldı)")
    s = secim[gecerli]
    olay_kod = {o: k for k, o in enumerate(sorted(s["source_id"].astype(str).unique()))}

    def sutun(ad: str, tur) -> np.ndarray:
        return s[ad].to_numpy(tur) if ad in s else np.full(len(s), np.nan, dtype=tur)

    np.savez(yol, dalga=dalga[gecerli],
             p=s["trace_p_arrival_sample"].to_numpy(np.int32),
             s=s["trace_s_arrival_sample"].to_numpy(np.int32),
             olay=s["source_id"].astype(str).map(olay_kod).to_numpy(np.int32),
             mag=sutun("source_magnitude", np.float32),
             mesafe_km=sutun("source_distance_km", np.float32),
             satir=s.index.to_numpy(np.int64))
    print(f"yazıldı: {yol} ({gecerli.sum()} kayıt, {yol.stat().st_size / 1e9:.2f} GB)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stead", required=True, help="metadata.csv ve waveforms.hdf5 klasörü")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--egitim", type=int, default=60000)
    ap.add_argument("--gelistirme", type=int, default=4000)
    ap.add_argument("--test", type=int, default=2000)
    ap.add_argument("--olay-basina", type=int, default=3)
    ap.add_argument("--en-fazla-mesafe", type=float, default=150.0, help="km; erken uyarı yakın depremler içindir")
    ap.add_argument("--en-az-snr", type=float, default=10.0, help="dB; etiket kalitesi için")
    ap.add_argument("--tohum", type=int, default=7)
    args = ap.parse_args()

    import h5py
    import pandas as pd

    kaynak = Path(args.stead)
    cikti = Path(args.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(kaynak / "metadata.csv", low_memory=False)
    print(f"metadata: {len(meta)} satır; sütunlar: {', '.join(c for c in meta.columns if c.startswith(('trace_p', 'trace_s', 'trace_cat', 'source_id', 'split', 'trace_name', 'trace_snr', 'source_dist')))}")
    secilen = secim_yap(meta, args)
    with h5py.File(kaynak / "waveforms.hdf5", "r") as h5:
        for bolum, secim in secilen.items():
            bolum_yaz(h5, secim, cikti / f"stead_{bolum}.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
