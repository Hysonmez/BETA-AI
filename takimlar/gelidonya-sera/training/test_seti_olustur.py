"""test-seti/ klasörünü üretir (bir kez çalıştırılır; sonuç repoya eklenir).

Kaynak: veri/kumluca.csv içindeki YALNIZCA test dönemi (13.11.2025 - 31.10.2026). Bu dönem eğitimde hiç
kullanılmaz (training/egit.py). Her örnek, bir anda biten 48 saatlik sıcaklık geçmişidir; etiketler
önümüzdeki 6 ve 12 saatteki gerçekleşen en düşük sıcaklıktır.

Örnekleme (sabit tohumla tekrarlanabilir): 350 örnek test döneminden rastgele, 150 örnek en soğuk saatlerden
(gerçek 12 saatlik en düşük sıcaklığı en düşük olanlar). Soğuk örnekler eklenir çünkü modelin işi don
yakalamaktır; yalnızca rastgele örnek alınsaydı neredeyse hepsi yaz/ilkbahar saati olurdu.

    python3 training/test_seti_olustur.py
"""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parents[1]
TEST_BASLANGIC = pd.Timestamp("2025-11-13")
PENCERE = 48
RASTGELE, SOGUK = 350, 150


def main():
    g = pd.read_csv(KOK / "veri" / "kumluca.csv", parse_dates=["zaman"]).set_index("zaman")["gozlem"].asfreq("h")
    y6 = g[::-1].rolling(6, min_periods=6).min()[::-1].shift(-1)
    y12 = g[::-1].rolling(12, min_periods=12).min()[::-1].shift(-1)
    ok = (g.index >= TEST_BASLANGIC + pd.Timedelta(hours=PENCERE - 1)) & y12.notna().to_numpy() & g.notna().to_numpy()
    adaylar = g.index[ok]
    rng = np.random.default_rng(0)
    soguk = adaylar[np.argsort(y12[adaylar].to_numpy(), kind="stable")][:SOGUK]
    kalan = adaylar.difference(soguk)
    rastgele = rng.choice(kalan, size=RASTGELE, replace=False)
    secilen = sorted(set(soguk) | set(pd.DatetimeIndex(rastgele)))

    hedef = KOK / "test-seti"
    ornekler = hedef / "ornekler"
    if ornekler.exists():
        shutil.rmtree(ornekler)
    ornekler.mkdir(parents=True)
    satir6, satir12 = [], []
    for i, an in enumerate(secilen, 1):
        ad = f"ornek_{i:04d}.csv"
        pencere = g[an - pd.Timedelta(hours=PENCERE - 1):an]
        pencere.rename("sicaklik_c").rename_axis("zaman").reset_index().to_csv(
            ornekler / ad, index=False, date_format="%Y-%m-%d %H:%M:%S", float_format="%.1f")
        satir6.append((ad, f"{y6[an]:.1f}"))
        satir12.append((ad, f"{y12[an]:.1f}"))
    for dosya, satirlar in (("etiketler.csv", satir6), ("etiketler_12s.csv", satir12)):
        with open(hedef / dosya, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["dosya_adi", "deger"])
            w.writerows(satirlar)
    print(f"{len(secilen)} örnek yazıldı: {ornekler}")


if __name__ == "__main__":
    main()
