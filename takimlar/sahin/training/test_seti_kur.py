"""veri/sinav/ altindaki sinav klasorlerini yarisma teslimindeki test-seti/ bicimine kopyalar.
Dosya adlari yila gore onekli olur (kare_0000.jpg -> y2018_kare_0000.jpg); etiketler.csv birlestirilir.
Resimler bayt bayt kopyalanir (yeniden kodlama YOK).
Kullanim: python3 deney/test_seti_kur.py challenge-01/takimlar/sahin/test-seti
"""
import csv, pathlib, shutil, sys

KOK = pathlib.Path(__file__).resolve().parent.parent
KAYNAKLAR = {"y2018": KOK / "veri/sinav/2021_2018_iz300-500_n150", "y2024": KOK / "veri/sinav/2021_2024_iz300-500_n150"}

hedef = pathlib.Path(sys.argv[1])
(hedef / "ornekler").mkdir(parents=True, exist_ok=True)
satirlar, alanlar = [], None
for onek, kaynak in KAYNAKLAR.items():
    with open(kaynak / "etiketler.csv", newline="") as f:
        r = csv.DictReader(f)
        alanlar = r.fieldnames
        for s in r:
            yeni = f"{onek}_{s['dosya_adi']}"
            shutil.copyfile(kaynak / "ornekler" / s["dosya_adi"], hedef / "ornekler" / yeni)
            satirlar.append({**s, "dosya_adi": yeni})
with open(hedef / "etiketler.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=alanlar, lineterminator="\n")
    w.writeheader()
    w.writerows(satirlar)
print(f"{len(satirlar)} kare -> {hedef}")
