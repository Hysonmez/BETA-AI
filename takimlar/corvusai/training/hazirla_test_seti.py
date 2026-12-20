#!/usr/bin/env python3
"""D-Fire test bölümünden yarışmanın test-seti/ klasörünü hazırlar.

D-Fire'ın test bölümü eğitimde hiç kullanılmadı (eğitim ve doğrulama, D-Fire train
bölümünden ayrıldı). Bu script oradan sabit tohumla rastgele N görüntü seçer ve
şablonun beklediği biçimde yazar:

    test-seti/siniflar.txt          satır başına bir sınıf (0: duman, 1: ates)
    test-seti/goruntuler/<ad>.jpg
    test-seti/etiketler/<ad>.txt    YOLO biçimi; boş görüntü için boş dosya

Dosya adları küçük harfe çevrilir (şablon kuralı: yalnızca a-z, 0-9, _ ve -).

Kişisel veri (şartname md. 8): --haric ile verilen listedeki görüntüler (tanınabilir kişi
veya yakın plan araç içerebilenler) seçime alınmaz; yerlerine aynı rastgele sıradaki
sonraki görüntüler gelir. Böylece seçim yine tekrarlanabilir kalır.

Kullanım:
    python3 hazirla_test_seti.py --kaynak ~/edgeai-tensorlab/datasets/dfire/test \
        --hedef ~/challenge-01/takimlar/corvusai/test-seti --sayi 500 \
        --haric training/test_seti_haric.txt
"""
import argparse
import os
import random
import re
import shutil

SINIFLAR = ["duman", "ates"]  # D-Fire: 0 = smoke, 1 = fire


def etiketi_temizle(yol):
    """Geçersiz satırları atar, kutuları 0-1 aralığına kırpar."""
    temiz = []
    if not os.path.exists(yol):
        return temiz
    with open(yol, encoding="utf-8") as f:
        for satir in f:
            p = satir.split()
            if len(p) != 5:
                continue
            s = int(float(p[0]))
            cx, cy, w, h = map(float, p[1:])
            x1, y1 = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
            x2, y2 = min(1.0, cx + w / 2), min(1.0, cy + h / 2)
            if s not in (0, 1) or x2 - x1 <= 1e-3 or y2 - y1 <= 1e-3:
                continue
            temiz.append(f"{s} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
    return temiz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", required=True, help="images/ ve labels/ içeren D-Fire test klasörü")
    ap.add_argument("--hedef", required=True, help="takimlar/<takim>/test-seti")
    ap.add_argument("--sayi", type=int, default=500)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--haric", default=None, help="seçime alınmayacak görüntü adları (satır başına bir ad, # yorum)")
    args = ap.parse_args()

    haric = set()
    if args.haric:
        with open(args.haric, encoding="utf-8") as f:
            for satir in f:
                satir = satir.split("#")[0].strip()
                if satir:
                    haric.add(os.path.splitext(satir)[0].lower())

    kaynak_goruntu = os.path.join(args.kaynak, "images")
    kaynak_etiket = os.path.join(args.kaynak, "labels")
    adlar = sorted(a for a in os.listdir(kaynak_goruntu) if a.lower().endswith((".jpg", ".jpeg", ".png")))
    random.Random(args.tohum).shuffle(adlar)
    ilk_secim = set(adlar[: args.sayi])
    uygun = [a for a in adlar if os.path.splitext(a)[0].lower() not in haric]
    secilen = sorted(uygun[: args.sayi])
    cikarilan = sorted(a for a in ilk_secim if a not in secilen)
    eklenen = sorted(a for a in secilen if a not in ilk_secim)

    hedef_goruntu = os.path.join(args.hedef, "goruntuler")
    hedef_etiket = os.path.join(args.hedef, "etiketler")
    for d in (hedef_goruntu, hedef_etiket):
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d)
    with open(os.path.join(args.hedef, "siniflar.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(SINIFLAR) + "\n")

    kutu_sayisi = [0, 0]
    bos = 0
    toplam_bayt = 0
    for ad in secilen:
        kok, uzanti = os.path.splitext(ad)
        yeni_kok = re.sub(r"[^a-z0-9_-]", "_", kok.lower())
        yeni_ad = yeni_kok + uzanti.lower()
        shutil.copy2(os.path.join(kaynak_goruntu, ad), os.path.join(hedef_goruntu, yeni_ad))
        toplam_bayt += os.path.getsize(os.path.join(hedef_goruntu, yeni_ad))
        satirlar = etiketi_temizle(os.path.join(kaynak_etiket, kok + ".txt"))
        with open(os.path.join(hedef_etiket, yeni_kok + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(satirlar) + ("\n" if satirlar else ""))
        if not satirlar:
            bos += 1
        for s in satirlar:
            kutu_sayisi[int(s.split()[0])] += 1

    print(f"{len(secilen)} görüntü yazıldı -> {args.hedef}")
    print(f"  boş (yangın yok): {bos} | yangın/duman içeren: {len(secilen) - bos}")
    print(f"  kutular -> duman: {kutu_sayisi[0]}, ates: {kutu_sayisi[1]}")
    print(f"  görüntülerin toplam boyutu: {toplam_bayt / 1e6:.1f} MB")
    if haric:
        print(f"  kişisel veri nedeniyle çıkarılan: {len(cikarilan)} | yerine eklenen: {len(eklenen)}")
        liste_yolu = "/tmp/yeni_eklenenler.txt"  # repo dışında
        with open(liste_yolu, "w", encoding="utf-8") as f:
            f.write("\n".join(os.path.splitext(a)[0].lower() for a in eklenen) + "\n")
        print(f"  yerine eklenenlerin listesi: {liste_yolu} (kontrol için)")


if __name__ == "__main__":
    main()
