#!/usr/bin/env python3
"""Gerçek ivmeölçer (HN) sınaması için INSTANCE kayıtlarından deprem havuzu (stead_test.npz biçiminde).

    python3 training/instance_hn.py --meta /workspace/instance/metadata.csv \
        --stead-test /workspace/veri/stead_test.npz --cikti /workspace/instance/instance_hn.npz
    python3 training/test_seti_olustur.py --stead-test /workspace/instance/instance_hn.npz \
        --gurultu '/workspace/kayitlar/imu_B_*.npz' --yalniz-gurultu 96 --darbe 32 --cikti /workspace/hn_test

Plan ve gerekçe: training/README.md, "Planlanan sınama: gerçek ivmeölçer kayıtları" (sonuçlardan önce yazıldı).

Kaynak: SeisBench'in InstanceGM kopyası (Michelini vd. 2021, INSTANCE, doi:10.13127/INSTANCE, CC BY 4.0).
  - Dalga dosyası (167 GB, sıkıştırmasız) indirilmez; seçilen kayıtlar HTTP aralık okumasıyla alınır (h5py + fsspec).
  - HN kayıtları aletten arındırılmış ivmedir (m/s²); birim önemsizdir, çünkü dalga birim tepeye bölünür.

Seçim (veri_hazirla.py'nin test süzgeçleri):
  - HN kanalı, P ve S okuması var, S-P 0.3-25 s, episantr uzaklığı en çok 150 km, üç bileşenin ortalama SNR'ı en az 10 dB.
  - Olay başına bir kayıt; tohum 7 ile karıştırılıp ilk --adet olay okunur.

Kesit ve hazırlık:
  - 120 s'lik kayıttan 60 s (6000 örnek) alınır. P'nin kesitteki yeri, STEAD test havuzundan rastgele seçilen bir kaydın
    P yerine eşittir (4-9 s). Böylece pencerede P, teslimdeki test setindeki gibi 2-10. saniyeye düşer.
  - Ortalama çıkarma, %5 Tukey penceresi, 1-20 Hz bant geçiren süzgeç, birim tepe: veri_hazirla.py ile aynı.
    Tek fark: kayıt zaten ivme olduğu için zaman türevi alınmaz.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "training"))
from veri_hazirla import HZ, bant_gecir, konum_coz  # noqa: E402

ADRES = "https://hifis-storage.desy.de/Helmholtz/HelmholtzAI/SeisBench/datasets/instancegm/waveforms.hdf5"
N = 6000


def ivme_hazirla(w: np.ndarray) -> np.ndarray:
    """(3, T) ivme -> birim tepeli, 1-20 Hz bant sınırlı ivme (3, T). veri_hazirla.ivmeye_cevir'in türevsiz hâli."""
    x = w.astype(np.float64)
    x = x - x.mean(axis=-1, keepdims=True)
    n = x.shape[-1]
    k = int(0.05 * n)
    pencere = np.ones(n)
    pencere[:k] = 0.5 - 0.5 * np.cos(np.pi * np.arange(k) / k)
    pencere[-k:] = pencere[:k][::-1]
    a = bant_gecir(x * pencere)
    return a / np.abs(a).max()


def secim_yap(yol: str, adet: int, tohum: int):
    import pandas as pd

    m = pd.read_csv(yol, low_memory=False)
    print(f"INSTANCE: {len(m)} kayıt, HN {int((m['station_channels'] == 'HN').sum())}")
    m = m[(m["station_channels"] == "HN") & m["trace_P_arrival_sample"].notna() & m["trace_S_arrival_sample"].notna()
          & np.isclose(m["trace_dt_s"], 1 / HZ)].copy()
    m["sp_sn"] = (m["trace_S_arrival_sample"] - m["trace_P_arrival_sample"]) / HZ
    m = m[(m["sp_sn"] > 0.3) & (m["sp_sn"] < 25.0) & (m["path_ep_distance_km"] <= 150.0)]
    snr = m[["trace_E_snr_db", "trace_N_snr_db", "trace_Z_snr_db"]].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    m = m[snr >= 10.0]
    print(f"süzgeçlerden geçen: {len(m)} kayıt / {m['source_id'].nunique()} olay")
    rng = np.random.default_rng(tohum)
    m = m.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
    m = m.groupby("source_id", sort=False).head(1).head(adet)
    return m, rng


def oku(isler):
    """Bir süreç: kendi HTTP dosyasını açar, verilen (sıra, trace_name) kayıtlarını okur."""
    import fsspec
    import h5py

    f = fsspec.filesystem("http").open(ADRES, "rb", block_size=1 << 18, cache_type="readahead")
    h = h5py.File(f, "r")
    sira = h["data_format"]["component_order"][()]
    sira = sira.decode() if isinstance(sira, bytes) else str(sira)
    duzen = [sira.index(c) for c in "ZNE"]
    sonuc = []
    for no, ad in isler:
        blok, konum = konum_coz(ad)
        try:
            w = np.asarray(h["data"][blok][konum], dtype=np.float64)[duzen]
        except Exception as e:  # ağ hatası: kayıt atlanır ve sayılır
            print(f"  okunamadı {ad}: {e}", flush=True)
            w = None
        sonuc.append((no, w))
    return sonuc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meta", required=True, help="InstanceGM metadata.csv")
    ap.add_argument("--stead-test", required=True, help="P yerlerinin alınacağı STEAD test havuzu (stead_test.npz)")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--adet", type=int, default=300)
    ap.add_argument("--tohum", type=int, default=7)
    ap.add_argument("--surec", type=int, default=8)
    args = ap.parse_args()

    m, rng = secim_yap(args.meta, args.adet, args.tohum)
    p_yer = rng.choice(np.load(args.stead_test)["p"], size=len(m))
    adlar = m["trace_name"].tolist()
    parcalar = [[(i, adlar[i]) for i in range(j, len(adlar), args.surec)] for j in range(args.surec)]
    bas = time.time()
    ham = {}
    with ProcessPoolExecutor(args.surec) as havuz:
        for parca in havuz.map(oku, parcalar):
            ham.update(dict(parca))
    print(f"okundu: {sum(w is not None for w in ham.values())}/{len(adlar)} kayıt, {time.time() - bas:.0f} s")

    dalga, p, s, gecerli = [], [], [], []
    p0 = m["trace_P_arrival_sample"].to_numpy(np.int64)
    s0 = m["trace_S_arrival_sample"].to_numpy(np.int64)
    neden = {"okunamadı": 0, "P'den önce yetersiz kayıt": 0, "kesit taşıyor": 0, "geçersiz dalga": 0}
    for i in range(len(adlar)):
        w = ham[i]
        if w is None:
            neden["okunamadı"] += 1
            continue
        b = int(p0[i] - p_yer[i])
        if b < 0:
            neden["P'den önce yetersiz kayıt"] += 1
            continue
        if b + N > w.shape[1] or s0[i] - b >= N:
            neden["kesit taşıyor"] += 1
            continue
        kesit = w[:, b:b + N]
        if not np.isfinite(kesit).all() or np.abs(kesit).max() == 0:
            neden["geçersiz dalga"] += 1
            continue
        dalga.append(ivme_hazirla(kesit).T.astype(np.float16))
        p.append(p0[i] - b)
        s.append(s0[i] - b)
        gecerli.append(i)
    print("alınmayan:", neden)
    sec = m.iloc[gecerli]
    olay_kod = {o: k for k, o in enumerate(sorted(sec["source_id"].astype(str).unique()))}
    np.savez(args.cikti, dalga=np.stack(dalga), p=np.array(p, np.int32), s=np.array(s, np.int32),
             olay=sec["source_id"].astype(str).map(olay_kod).to_numpy(np.int32),
             mag=sec["source_magnitude"].to_numpy(np.float32),
             mesafe_km=sec["path_ep_distance_km"].to_numpy(np.float32),
             satir=sec.index.to_numpy(np.int64))
    print(f"yazıldı: {args.cikti} ({len(gecerli)} kayıt, {len(olay_kod)} olay; büyüklük "
          f"{np.nanmin(sec['source_magnitude']):.1f}-{np.nanmax(sec['source_magnitude']):.1f}, "
          f"uzaklık {sec['path_ep_distance_km'].min():.0f}-{sec['path_ep_distance_km'].max():.0f} km)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
