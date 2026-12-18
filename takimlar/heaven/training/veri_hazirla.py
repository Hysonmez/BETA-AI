"""DeepSolarEye veri setini günlere göre böler ve test-seti/ klasörünü oluşturur.

Neden güne göre? Görüntüler 5 saniyede bir çekildiği için art arda gelen kareler
neredeyse aynıdır. Rastgele bölme test setini eğitim setinin kopyası yapar (veri
sızıntısı). Bu betik eğitim, doğrulama ve test için farklı günler ayırır.

Kullanım (takım klasöründen):
    python training/veri_hazirla.py --kaynak "C:/veri/deepsolareye" --cikti ../../../haven-veri

Çıktılar:
    <cikti>/bolumler.csv        tüm görüntüler: yol, zaman, gün, kayıp, ışınım, bölüm
    <cikti>/demo/               bir test gününün tüm kareleri, zaman sırasıyla (canlı demo için)
    test-seti/ornekler/*.jpg    en fazla --test-boyutu görüntü (Test Seti Biçimleri: regresyon)
    test-seti/etiketler.csv     dosya_adi,deger  (deger = güç kaybı, yüzde)
    test-seti/meta.csv          her test örneğinin kaynak dosyası, zamanı ve ışınımı
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
import statistics
import sys
from collections import defaultdict
from pathlib import Path

KLASOR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KLASOR / "src"))
from veri_adi import coz  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--kaynak", type=Path, required=True, help="DeepSolarEye görüntülerinin klasörü")
    p.add_argument("--cikti", type=Path, required=True, help="Repo DIŞINDA bir çalışma klasörü")
    p.add_argument("--test-seti", type=Path, default=KLASOR / "test-seti")
    p.add_argument("--min-isinim", type=float, default=0.1,
                   help="Bu ışınımın altındaki (karanlık, gürültülü) kareler atılır")
    p.add_argument("--test-gunleri", nargs="*", help="ör. 2017-06-29 2017-06-30 (boşsa otomatik)")
    p.add_argument("--val-gunleri", nargs="*", help="boşsa otomatik")
    p.add_argument("--test-boyutu", type=int, default=480)
    p.add_argument("--tohum", type=int, default=42)
    args = p.parse_args()

    kayitlar, atlanan, karanlik = [], 0, 0
    for yol in sorted(args.kaynak.rglob("*")):
        if yol.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        k = coz(yol.name)
        if k is None:
            atlanan += 1
        elif k.isinim < args.min_isinim:
            karanlik += 1
        else:
            kayitlar.append((yol, k))
    if not kayitlar:
        sys.exit(f"HATA: {args.kaynak} altında DeepSolarEye biçiminde görüntü bulunamadı.")
    print(f"{len(kayitlar)} görüntü kullanılacak; {karanlik} karanlık kare ve "
          f"{atlanan} biçim dışı dosya atlandı.")

    gunler = defaultdict(list)
    for yol, k in kayitlar:
        gunler[k.gun].append((yol, k))

    print(f"\n{'gün':<12}{'adet':>7}{'ort. kayıp':>12}{'std':>8}{'en yüksek':>11}")
    istat = {}
    for gun in sorted(gunler):
        kayiplar = [k.kayip_yuzde for _, k in gunler[gun]]
        std = statistics.pstdev(kayiplar)
        istat[gun] = (len(kayiplar), std)
        print(f"{gun:<12}{len(kayiplar):>7}{statistics.mean(kayiplar):>12.2f}{std:>8.2f}"
              f"{max(kayiplar):>11.2f}")

    # Otomatik seçim: en az 200 karesi olan günlerden kayıp çeşitliliği en yüksek olanlar
    # test ve doğrulamaya ayrılır; böylece test seti kolay (hep temiz) günlerden oluşmaz.
    adaylar = sorted((g for g in gunler if istat[g][0] >= 200), key=lambda g: -istat[g][1])
    test_gunleri = args.test_gunleri or sorted(adaylar[:2])
    n_val = 2 if len(gunler) >= 10 else 1
    val_gunleri = args.val_gunleri or sorted([g for g in adaylar if g not in test_gunleri][:n_val])
    if set(test_gunleri) & set(val_gunleri):
        sys.exit("HATA: test ve doğrulama günleri çakışıyor.")
    print(f"\nTest günleri: {test_gunleri}\nDoğrulama günleri: {val_gunleri}")

    args.cikti.mkdir(parents=True, exist_ok=True)
    sayac = defaultdict(int)
    with open(args.cikti / "bolumler.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["yol", "zaman", "gun", "kayip_yuzde", "isinim", "bolum"])
        for yol, k in sorted(kayitlar, key=lambda x: x[1].zaman):
            bolum = "test" if k.gun in test_gunleri else "val" if k.gun in val_gunleri else "egitim"
            sayac[bolum] += 1
            w.writerow([str(yol.resolve()), k.zaman.isoformat(), k.gun,
                        f"{k.kayip_yuzde:.4f}", f"{k.isinim:.4f}", bolum])
    print(f"Bölümler: {dict(sayac)} -> {args.cikti / 'bolumler.csv'}")

    # Test seti: kayıp aralığına göre katmanlı örnekleme, sonra zaman sırası
    test = [(y, k) for y, k in kayitlar if k.gun in test_gunleri]
    rng = random.Random(args.tohum)
    kovalar = defaultdict(list)
    for y, k in test:
        kovalar[min(int(k.kayip_yuzde // 5), 12)].append((y, k))
    secilen, kova_listesi = [], [rng.sample(v, len(v)) for v in kovalar.values()]
    while len(secilen) < min(args.test_boyutu, len(test)):
        for kova in kova_listesi:
            if kova and len(secilen) < args.test_boyutu:
                secilen.append(kova.pop())
    secilen.sort(key=lambda x: x[1].zaman)

    ornekler = args.test_seti / "ornekler"
    if ornekler.exists():
        shutil.rmtree(ornekler)
    ornekler.mkdir(parents=True)
    with open(args.test_seti / "etiketler.csv", "w", encoding="utf-8", newline="") as fe, \
         open(args.test_seti / "meta.csv", "w", encoding="utf-8", newline="") as fm:
        we, wm = csv.writer(fe), csv.writer(fm)
        we.writerow(["dosya_adi", "deger"])
        wm.writerow(["dosya_adi", "kaynak_dosya", "zaman", "isinim"])
        for i, (yol, k) in enumerate(secilen, 1):
            ad = f"ornek_{i:04d}{yol.suffix.lower()}"
            shutil.copy2(yol, ornekler / ad)
            we.writerow([ad, f"{k.kayip_yuzde:.4f}"])
            wm.writerow([ad, yol.name, k.zaman.isoformat(), f"{k.isinim:.4f}"])
    print(f"Test seti: {len(secilen)} görüntü -> {args.test_seti}")

    # Demo: test günlerinden birinin tüm kareleri (repo dışında; karta /home altına kopyalanır)
    demo = args.cikti / "demo"
    if demo.exists():
        shutil.rmtree(demo)
    demo.mkdir()
    demo_gunu = test_gunleri[0]
    for yol, _ in sorted(gunler[demo_gunu], key=lambda x: x[1].zaman):
        shutil.copy2(yol, demo / yol.name)
    print(f"Demo kareleri ({demo_gunu}): {len(gunler[demo_gunu])} -> {demo}")


if __name__ == "__main__":
    main()
