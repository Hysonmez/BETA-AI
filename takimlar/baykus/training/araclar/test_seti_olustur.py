"""Jüri test seti adayını kurar (26.11.2026): teslim/test-seti/ (YOLO biçimi, en çok 500 örnek).

Kurallar (şartname + Test Seti Biçimleri): eğitimde kullanılmamış, kişisel veri yok, yeniden dağıtımı serbest
kaynaklar; dosya adlarında yalnız küçük harf, rakam, tire, alt çizgi; nesnesiz görüntünün etiket dosyası boş.

Kaynaklar (hiçbiri hiçbir eğitimde ya da model seçiminde kullanılmadı):
  neo     kendi Neo kaydımız, 24.11.2026 133005 kaydının test bölümü (veri/kendi/neo_coco/test), 83 kare
  dut     DUT Anti-UAV tespit TEST bölümü (Apache-2.0), yalnız 1920×1080 / 1280×720 (internet/filigran yok)
  antiuav Anti-UAV300 RGB TEST dizileri (MIT), görünür kamera, 91 dizi

Seçim belirlenimci: her kaynakta sıralı listeden eşit aralıklı örnekleme (rastgelelik yok).
Kullanım: .venv/bin/python araclar/test_seti_olustur.py [--dut 200] [--antiuav 200] [--cikti teslim/test-seti]
"""
import argparse
import csv
import json
import re
import shutil
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent

KAYNAKLAR = {
    "neo": ("veri/kendi/neo_coco/test", "annotations/test.json", "images",
            "Kendi kaydımız (DJI Neo, kapalı alan, 24.11.2026)", "Proje lisansı (MIT)"),
    "dut": ("veri/dut/det_test/test", "annotations/test.json", "img",
            "DUT Anti-UAV, tespit test bölümü — https://github.com/wangdongdut/DUT-Anti-UAV", "Apache-2.0"),
    "antiuav": ("veri/antiuav300_coco/test", "annotations/test.json", "images",
                "Anti-UAV300 RGB (görünür), test dizileri — https://github.com/ZhaoJ9014/Anti-UAV", "MIT"),
}


def esit_aralikli(liste, n):
    if n >= len(liste):
        return list(liste)
    return [liste[round(i * (len(liste) - 1) / (n - 1))] for i in range(n)]


def guvenli_ad(s):
    s = re.sub(r"[^a-z0-9_-]+", "_", s.lower())
    return s.strip("_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dut", type=int, default=200)
    ap.add_argument("--antiuav", type=int, default=200)
    ap.add_argument("--neo", type=int, default=0, help="0 = hepsi (83)")
    ap.add_argument("--cikti", type=Path, default=KOK / "teslim/test-seti")
    a = ap.parse_args()

    if a.cikti.exists():
        shutil.rmtree(a.cikti)
    (a.cikti / "goruntuler").mkdir(parents=True)
    (a.cikti / "etiketler").mkdir()
    (a.cikti / "siniflar.txt").write_text("drone\n", encoding="utf-8")

    sayilar = {"neo": a.neo, "dut": a.dut, "antiuav": a.antiuav}
    kayit = []
    for kaynak, (kok, js, kl, aciklama, lisans) in KAYNAKLAR.items():
        d = json.load(open(KOK / kok / js))
        kutular = {}
        for an in d["annotations"]:
            kutular.setdefault(an["image_id"], []).append(an["bbox"])
        imgs = sorted(d["images"], key=lambda i: i["file_name"])
        if kaynak == "dut":
            imgs = [i for i in imgs if (i["width"], i["height"]) in [(1920, 1080), (1280, 720)]]
        secilen = esit_aralikli(imgs, sayilar[kaynak]) if sayilar[kaynak] else imgs
        for im in secilen:
            ad = guvenli_ad(f"{kaynak}_{Path(im['file_name']).with_suffix('').as_posix()}")
            kaynak_yol = KOK / kok / kl / im["file_name"]
            shutil.copy2(kaynak_yol, a.cikti / "goruntuler" / f"{ad}.jpg")
            E, B = im["width"], im["height"]
            satirlar = []
            for x, y, w, h in kutular.get(im["id"], []):
                if w <= 0 or h <= 0:
                    continue
                satirlar.append(f"0 {(x + w / 2) / E:.6f} {(y + h / 2) / B:.6f} {w / E:.6f} {h / B:.6f}")
            (a.cikti / "etiketler" / f"{ad}.txt").write_text("\n".join(satirlar) + ("\n" if satirlar else ""),
                                                             encoding="utf-8")
            kayit.append({"dosya": f"{ad}.jpg", "kaynak": kaynak, "ozgun_ad": im["file_name"], "en": E, "boy": B,
                          "kutu_sayisi": len(satirlar), "lisans": lisans})
        print(f"{kaynak:8s} {len(secilen):4d} görüntü ({sum(1 for k in kayit if k['kaynak'] == kaynak and k['kutu_sayisi'] == 0)} nesnesiz)")

    with open(a.cikti.parent / "test_seti_kaynaklari.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(kayit[0]))
        w.writeheader()
        w.writerows(kayit)
    print(f"toplam {len(kayit)} görüntü → {a.cikti}")


if __name__ == "__main__":
    main()
