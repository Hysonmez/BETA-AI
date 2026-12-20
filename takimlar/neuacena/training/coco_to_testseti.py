#!/usr/bin/env python3
"""Roboflow COCO disa aktarimini (klasor/_annotations.coco.json + resimler) yarisma test-seti/
bicimine cevirir: siniflar.txt, goruntuler/<ad>.jpg, etiketler/<ad>.txt (YOLO, 0-1 arasi).

  python3 coco_to_testseti.py --coco SON/test --cikti takimlar/neuacena/test-seti

Dosya adlari kurala uyacak bicimde (kucuk harf, rakam, '-', '_') test_001, test_002 ... olarak verilir.
Degerlendirilen siniflar: 0 arama_kurtarma, 1 insan. Model 3 sinifla egitildi (araba da var), ancak
proje araba sinifini kullanmiyor: araba kutulari atilir, yalniz araba iceren resimler test setine alinmaz.
src/degerlendir.py model ciktisini sinif adiyla bu numaralara esler ve araba tespitlerini atar.
"""
import argparse
import json
import os
import shutil

SINIFLAR = ["arama_kurtarma", "insan"]  # siniflar.txt sirasi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--onek", default="test")
    a = ap.parse_args()

    veri = json.load(open(os.path.join(a.coco, "_annotations.coco.json"), encoding="utf-8"))
    kat = {c["id"]: c["name"] for c in veri["categories"]}
    os.makedirs(os.path.join(a.cikti, "goruntuler"), exist_ok=True)
    os.makedirs(os.path.join(a.cikti, "etiketler"), exist_ok=True)
    with open(os.path.join(a.cikti, "siniflar.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(SINIFLAR) + "\n")

    anns = {}
    for an in veri["annotations"]:
        anns.setdefault(an["image_id"], []).append(an)
    sayi = 0
    for im in sorted(veri["images"], key=lambda x: x["file_name"]):
        adlar = {kat.get(an["category_id"]) for an in anns.get(im["id"], [])}
        if adlar and not adlar & set(SINIFLAR):  # yalniz kullanilmayan sinif (araba) iceren resim
            continue
        yeni = f"{a.onek}_{sayi + 1:03d}"
        uz = os.path.splitext(im["file_name"])[1].lower().replace(".jpeg", ".jpg")
        shutil.copyfile(os.path.join(a.coco, im["file_name"]), os.path.join(a.cikti, "goruntuler", yeni + uz))
        w, h = im["width"], im["height"]
        satirlar = []
        for an in anns.get(im["id"], []):
            ad = kat.get(an["category_id"])
            if ad not in SINIFLAR:  # araba ve Roboflow'un ust kategori kaydi (id 0)
                continue
            x, y, bw, bh = an["bbox"]
            satirlar.append(f"{SINIFLAR.index(ad)} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} "
                            f"{bw / w:.6f} {bh / h:.6f}")
        with open(os.path.join(a.cikti, "etiketler", yeni + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(satirlar) + ("\n" if satirlar else ""))
        sayi += 1
    print(f"{sayi} resim yazildi -> {a.cikti}")


if __name__ == "__main__":
    main()
