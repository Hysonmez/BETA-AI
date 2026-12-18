#!/usr/bin/env python3
"""
README'deki ⏳ alanlarını kartta üretilen sonuc.json'dan doldurur.

    sudo python3 olcum/calistir.py --takim hatgoz
    python3 takimlar/hatgoz/training/readme_guncelle.py sonuclar/<tarih-saat>/hatgoz/cikti/sonuc.json
    python3 takimlar/hatgoz/training/readme_guncelle.py --video https://youtu.be/...
    python3 takimlar/hatgoz/training/readme_guncelle.py --kuvet /tmp/kuvet/sonuc.json

--kuvet, alan dışı küvet setinin sonucunu yalnız kuvet_* alanlarına yazar;
resmi test sonucuna dokunmaz.

Alanlar README içinde <!--O:anahtar-->değer<!--/O--> biçimindedir ve görünmez
işaretlerle çevrilidir; betik istediğin kadar yeniden çalıştırılabilir.
Sayılar elle kopyalanmadığı için README ile Jüri Heyeti'nin ölçtüğü sonuç aynı kalır.
"""
import argparse
import json
import os
import re
import sys

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALAN = re.compile(r"<!--O:(\w+)-->(.*?)<!--/O-->", re.S)


def tr(x, basamak):
    """Türkçe ondalık virgül."""
    return f"{x:.{basamak}f}".replace(".", ",")


def kuvet_degerleri(s):
    ek = s.get("ek_metrikler", {})
    d = {}
    for anahtar, deger in (("kuvet_miou", s.get("metrik_degeri")),
                           ("kuvet_boru_iou", ek.get("boru_IoU")),
                           ("kuvet_arka_iou", ek.get("arka_plan_IoU")),
                           ("kuvet_dice", ek.get("boru_Dice")),
                           ("kuvet_piksel", ek.get("piksel_dogrulugu"))):
        if isinstance(deger, (int, float)):
            d[anahtar] = tr(deger, 4)
    return d


def degerler(s):
    ek = s.get("ek_metrikler", {})
    d = {}

    def koy(anahtar, deger, bicim):
        if isinstance(deger, (int, float)):
            d[anahtar] = bicim(deger)

    koy("miou", s.get("metrik_degeri"), lambda v: tr(v, 4))
    koy("boru_iou", ek.get("boru_IoU"), lambda v: tr(v, 4))
    koy("arka_iou", ek.get("arka_plan_IoU"), lambda v: tr(v, 4))
    koy("dice", ek.get("boru_Dice"), lambda v: tr(v, 4))
    koy("piksel", ek.get("piksel_dogrulugu"), lambda v: tr(v, 4))
    koy("fps", s.get("fps"), lambda v: tr(v, 1))
    koy("gecikme_ort", s.get("gecikme_ort_ms"), lambda v: tr(v, 2))
    koy("gecikme_p95", s.get("gecikme_p95_ms"), lambda v: tr(v, 2))
    koy("uctan_ort", ek.get("uctan_uca_ort_ms"), lambda v: tr(v, 1))
    koy("cpu_ms", ek.get("cpu_cikarim_ort_ms"), lambda v: tr(v, 0))
    koy("hizlanma", ek.get("hizlanma_kat"), lambda v: tr(v, 1))
    koy("uyum", ek.get("cpu_c7x_maske_uyumu"), lambda v: "%" + tr(100 * v, 1))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sonuc", nargs="?", help="kartta üretilen sonuc.json")
    ap.add_argument("--video", help="YouTube bağlantısı")
    ap.add_argument("--kuvet", help="kuvet-seti üzerinde üretilen sonuc.json (alan dışı test)")
    ap.add_argument("--readme", default=os.path.join(KOK, "README.md"))
    a = ap.parse_args()
    if not a.sonuc and not a.video and not a.kuvet:
        ap.error("sonuc.json yolu, --kuvet ya da --video ver")

    d = {}
    if a.sonuc:
        with open(a.sonuc, encoding="utf-8") as f:
            s = json.load(f)
        if s.get("metrik_adi") != "mIoU":
            sys.exit(f"Beklenmeyen metrik: {s.get('metrik_adi')}. Bu dosya HATGÖZ'ün sonuc.json'ı mı?")
        d.update(degerler(s))
    if a.kuvet:
        with open(a.kuvet, encoding="utf-8") as f:
            s = json.load(f)
        if s.get("metrik_adi") != "mIoU":
            sys.exit(f"Beklenmeyen metrik: {s.get('metrik_adi')}.")
        d.update(kuvet_degerleri(s))
    if a.video:
        if not re.match(r"^https://(www\.)?(youtube\.com|youtu\.be)/", a.video):
            sys.exit("Bağlantı bir YouTube adresi olmalı.")
        d["video"] = f"[{a.video}]({a.video})"

    metin = open(a.readme, encoding="utf-8").read()
    degisen = set()

    def yerine(m):
        if m.group(1) in d:
            degisen.add(m.group(1))
            return f"<!--O:{m.group(1)}-->{d[m.group(1)]}<!--/O-->"
        return m.group(0)

    yeni = ALAN.sub(yerine, metin)
    with open(a.readme, "w", encoding="utf-8") as f:
        f.write(yeni)

    bekleyen = sorted({k for k, v in ALAN.findall(yeni) if "⏳" in v})
    print(f"güncellenen alanlar: {', '.join(sorted(degisen)) or '-'}")
    if bekleyen:
        print(f"hâlâ bekleyen: {', '.join(bekleyen)}")
    else:
        print("README'de bekleyen alan kalmadı.")


if __name__ == "__main__":
    main()
