#!/usr/bin/env python3
"""Teslim edilecek test-seti/ klasörünü üretir: eğitimde hiç kullanılmamış veriden.

    python3 training/test_seti_olustur.py --stead-test /workspace/veri/stead_test.npz \
        --gurultu /workspace/kayitlar/imu_B_*.npz --cikti test-seti --demo-olaylar src/kuzgun_sismo/demo_olaylar.npz

Bileşim (varsayılan 400 pencere):
  240 deprem   STEAD test olayları (olay bazında eğitimden ayrık), tepe ivmesi 5-400 mg log-düzgün,
               kartın test gürültüsüne (oturum B ya da kaydın eğitimde kullanılmayan son kısmı) eklenmiş
  120 gürültü  kartın test gürültüsünden çakışmayan pencereler (120 + 40 pencere için ~80 dk kayıt)
   40 darbe    test gürültüsüne eklenmiş kısa, güçlü, deprem olmayan titreşim
Aynı STEAD olayı test setinde en fazla bir kez kullanılır.

--demo-olaylar: canlı demoda yapay olarak eklenecek 3 STEAD test olayını küçük bir dosyaya yazar.
"""

from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "training"))
import karisim  # noqa: E402
import sentez  # noqa: E402
from karisim import HZ, N, ayarlar  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stead-test", required=True)
    ap.add_argument("--gurultu", nargs="+", required=True, help="test gürültüsü .npz (oturum B); glob olabilir")
    ap.add_argument("--gurultu-bolum", default="0:1", help="ör. oturum A'nın son kısmı için 0.8:1")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--deprem", type=int, default=240)
    ap.add_argument("--yalniz-gurultu", type=int, default=120)
    ap.add_argument("--darbe", type=int, default=40)
    ap.add_argument("--pga-alt", type=float, default=5.0)
    ap.add_argument("--pga-ust", type=float, default=400.0)
    ap.add_argument("--demo-olaylar", help="canlı demo için olay dosyası (npz)")
    ap.add_argument("--tohum", type=int, default=2027)
    args = ap.parse_args()

    rng = np.random.default_rng(args.tohum)
    dosyalar = sorted({f for desen in args.gurultu for f in glob.glob(desen)})
    a, b = (float(v) for v in args.gurultu_bolum.split(":"))
    gurultu = karisim.GurultuHavuzu(dosyalar, (a, b))
    if gurultu.sentetik:
        raise SystemExit("test gürültüsü bulunamadı; kartın gerçek kaydı gerekli")
    toplam = args.deprem + args.yalniz_gurultu + args.darbe
    # Yalnız gürültü ve darbe pencereleri birbiriyle çakışmaz; deprem pencerelerinin altındaki gürültü
    # aynı test kaydından rastgele kesilir (asıl sınanan deprem dalgasıdır)
    benzersiz = gurultu.ardisik_kesitler(args.yalniz_gurultu + args.darbe, rng)
    kesitler = [gurultu.kes(rng) for _ in range(args.deprem)] + benzersiz
    depremler = karisim.DepremHavuzu(args.stead_test)
    v = np.load(args.stead_test)
    # Olay başına tek kayıt
    _, ilk = np.unique(v["olay"], return_index=True)
    adaylar = rng.permutation(ilk)
    if len(adaylar) < args.deprem + 3:
        raise SystemExit(f"STEAD test bölümünde yalnızca {len(adaylar)} olay var")

    cikti = Path(args.cikti)
    (cikti / "ornekler").mkdir(parents=True, exist_ok=True)
    for eski in (cikti / "ornekler").glob("*.csv"):
        eski.unlink()
    (cikti / "siniflar.txt").write_text("\n".join(ayarlar.SINIFLAR) + "\n", encoding="utf-8")
    t = np.arange(N) / HZ
    satirlar = []
    turler = ["deprem"] * args.deprem + ["gurultu"] * args.yalniz_gurultu + ["darbe"] * args.darbe
    sira = rng.permutation(len(turler))         # dosya adından türü tahmin etmek mümkün olmasın
    for no, k in enumerate(sira, 1):
        tur, g = turler[k], kesitler[k]
        ad = f"ornek_{no:04d}.csv"
        if tur == "deprem":
            i = int(adaylar[k])
            pga = karisim.log_duzgun(rng, args.pga_alt, args.pga_ust)
            x, p_sn, s_sn, pga_w = karisim.deprem_ekle(rng, g, depremler, i, pga, rng.uniform(2.0, 28.0))
            satir = [ad, 1, round(p_sn, 2), round(s_sn, 2) if s_sn is not None else -1, round(pga_w, 2),
                     f"stead_test_satir_{int(depremler.satir[i])}"]
        elif tur == "gurultu":
            x = g
            satir = [ad, 0, -1, -1, 0.0, "kart_gurultusu"]
        else:
            d, _ = sentez.darbe(rng, N)
            tepe = karisim.log_duzgun(rng, 5, 300)
            x = g + tepe * d
            satir = [ad, 0, -1, -1, round(tepe, 2), "kart_gurultusu_sentetik_darbe"]
        np.savetxt(cikti / "ornekler" / ad, np.column_stack([t, x]), delimiter=",",
                   fmt=["%.2f", "%.3f", "%.3f", "%.3f"], header="t,ax,ay,az", comments="")
        satirlar.append(satir + [HZ])
    with open(cikti / "etiketler.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dosya_adi", "sinif_no", "p_varis_sn", "s_varis_sn", "pga_mg", "kaynak", "ornekleme_hz"])
        w.writerows(satirlar)
    print(f"{toplam} pencere yazıldı: {cikti} (deprem {args.deprem}, gürültü {args.yalniz_gurultu}, darbe {args.darbe})")

    if args.demo_olaylar:
        # Test setinde kullanılmamış 3 test olayı; belirgin S için S-P 4-15 s, temiz başlangıç için P öncesi
        # istasyon gürültüsü tepenin %0.5'inden az (canlı demoda P'den önce kartın kendi gürültüsü olmalı)
        kalan = [int(i) for i in adaylar[args.deprem:]]

        def p_oncesi(i):
            p = int(depremler.p[i])
            return float(np.sqrt((depremler.dalga[i, max(0, p - 300):p - 20] ** 2).mean()))
        uygun = [i for i in kalan if 4 * HZ <= depremler.s[i] - depremler.p[i] <= 15 * HZ
                 and p_oncesi(i) < 0.005][:3] or kalan[:3]
        np.savez_compressed(args.demo_olaylar, dalga=depremler.dalga[uygun], p=depremler.p[uygun],
                            s=depremler.s[uygun], satir=depremler.satir[uygun],
                            kaynak=np.array("STEAD (Mousavi vd. 2019, CC BY 4.0), test bölümü"))
        print(f"demo olayları: {args.demo_olaylar} (STEAD satırları {depremler.satir[uygun].tolist()})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
