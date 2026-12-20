#!/usr/bin/env python3
"""test-seti/ için Open Images atıf dosyasını (kaynaklar.csv) yazar.

Open Images görüntüleri CC BY 2.0 lisanslıdır: her görüntü için yazar, başlık, kaynak bağlantısı ve
lisans verilmeli, yapılan değişiklikler belirtilmelidir. Etiketler (kutular ve sınıf etiketleri)
Google LLC tarafından CC BY 4.0 ile yayımlanmıştır.

  python training/oi_atif.py --eslesme yerel/eslesme.csv --kaynak yerel/kaynak.csv --cikti ../test-seti/kaynaklar.csv
"""
import argparse
import csv
from pathlib import Path

DEGISIKLIK = "uzun kenar 640 piksele küçültüldü; plaka ve yüzler bulanıklaştırıldı; yeniden adlandırıldı"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eslesme", required=True, help="test_seti_hazirla.py --eslesme çıktısı")
    ap.add_argument("--kaynak", required=True, help="Open Images seçim tablosu (ImageID, Author, License, ...)")
    ap.add_argument("--cikti", required=True)
    a = ap.parse_args()

    kaynak = {r["ImageID"]: r for r in csv.DictReader(open(a.kaynak, encoding="utf-8"))}
    satirlar = []
    for r in csv.DictReader(open(a.eslesme, encoding="utf-8")):
        k = kaynak[Path(r["ozgun_ad"]).stem]
        satirlar.append({
            "dosya": r["yeni_ad"] + ".jpg",
            "open_images_id": k["ImageID"],
            "baslik": k["Title"],
            "yazar": k["Author"],
            "kaynak": k["OriginalLandingURL"],
            "lisans": k["License"],
            "degisiklik": DEGISIKLIK,
        })
    with open(a.cikti, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)
    print(f"{len(satirlar)} satır -> {a.cikti}")


if __name__ == "__main__":
    main()
