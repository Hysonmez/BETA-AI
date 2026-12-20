#!/usr/bin/env python3
"""
Çatlak Radarı - COCO poligon etiketlerini PNG maskelere çevirir.

makesense.ai / CVAT / Label Studio'dan "COCO JSON" olarak dışa aktarılan poligon etiketlerini,
eğitimde kullanacağımız biçime çevirir:

    <cikti>/
    ├── goruntuler/<ad>.jpg   EXIF yönü uygulanmış görüntü (isteğe bağlı küçültülmüş)
    ├── maskeler/<ad>.png     tek kanal, 0 = arkaplan, 255 = çatlak, görüntüyle aynı boyut
    ├── onizleme/<ad>.jpg     etiketin görüntü üzerine bindirilmiş hali (GÖZLE KONTROL İÇİN)
    └── rapor.json            sayılar ve uyarılar

Nerede çalışır: kendi bilgisayarınızda. Gerekenler: python3, numpy, opencv-python(-headless)

Örnek:
    python3 coco_maske.py --json labels.json --goruntuler ~/veri/fotolar --cikti ~/veri/catlak_bizim
    python3 coco_maske.py --json labels.json --goruntuler ~/veri/fotolar --cikti ~/veri/catlak_bizim --uzun-kenar 1920
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp"}


def guvenli_ad(ad: str) -> str:
    ad = ad.lower()
    tr = str.maketrans("çğıöşüâî", "cgiosuai")
    ad = ad.translate(tr)
    return re.sub(r"[^a-z0-9_-]+", "_", ad).strip("_") or "foto"


def goruntu_oku(yol: Path, json_w: int, json_h: int):
    """Görüntüyü etiket aracının gördüğü yönde okur.
    Tarayıcı tabanlı araçlar EXIF yönünü uygular; önce onu deneriz."""
    exifli = cv2.imread(str(yol), cv2.IMREAD_COLOR)
    if exifli is not None and exifli.shape[1::-1] == (json_w, json_h):
        return exifli, "ok"
    ham = cv2.imread(str(yol), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if ham is not None and ham.shape[1::-1] == (json_w, json_h):
        return ham, "exif_yok_sayildi"
    img = exifli if exifli is not None else ham
    if img is None:
        return None, "okunamadi"
    h, w = img.shape[:2]
    # Aynı en-boy oranında farklı boyut (ör. görüntü sonradan küçültülmüş): ölçekleyerek kullanırız
    if abs(w / h - json_w / json_h) < 0.01:
        return img, "olcekli"
    return img, "boyut_uyumsuz"


def main() -> None:
    p = argparse.ArgumentParser(description="COCO poligon etiketlerini PNG maskelere çevirir.")
    p.add_argument("--json", type=Path, required=True)
    p.add_argument("--goruntuler", type=Path, required=True, help="Fotoğrafların bulunduğu klasör")
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--uzun-kenar", type=int, default=0,
                   help="Çıktıyı uzun kenarı bu piksel olacak şekilde küçült (0 = orijinal boyut)")
    p.add_argument("--onek", default="", help="Dosya adlarının başına eklenecek önek (ör. yer adı: kutuphane_)")
    p.add_argument("--etiketsizleri-negatif-say", action="store_true",
                   help="Klasörde olup JSON'da olmayan fotoğrafları çatlaksız (boş maske) olarak ekle. "
                        "YALNIZCA bu fotoğraflarda gerçekten çatlak olmadığından eminseniz kullanın.")
    p.add_argument("--uzerine-yaz", action="store_true")
    a = p.parse_args()

    if a.cikti.exists() and any(a.cikti.iterdir()) and not a.uzerine_yaz:
        sys.exit(f"HATA: {a.cikti} boş değil. Yeni bir klasör verin ya da --uzerine-yaz kullanın.")
    for alt in ("goruntuler", "maskeler", "onizleme"):
        (a.cikti / alt).mkdir(parents=True, exist_ok=True)

    d = json.loads(a.json.read_text(encoding="utf-8"))
    kategoriler = {c["id"]: c["name"] for c in d.get("categories", [])}
    poligonlar: dict[int, list] = {}
    rle_sayisi = 0
    for ann in d.get("annotations", []):
        seg = ann.get("segmentation")
        if isinstance(seg, list):
            poligonlar.setdefault(ann["image_id"], []).extend(seg)
        else:
            rle_sayisi += 1

    dosyalar = {f.name.lower(): f for f in a.goruntuler.rglob("*") if f.suffix.lower() in UZANTILAR}
    rapor = {"kategoriler": kategoriler, "json_goruntu": len(d.get("images", [])),
             "json_poligon": sum(len(v) for v in poligonlar.values()), "rle_atlandi": rle_sayisi,
             "yazilan": 0, "etiketsiz_goruntu": [], "bulunamayan": [], "okuma": {}, "uyarilar": []}
    kullanilan, adlar = set(), set()

    for im in d.get("images", []):
        ad_json = im["file_name"]
        yol = dosyalar.get(Path(ad_json).name.lower())
        if yol is None:
            rapor["bulunamayan"].append(ad_json)
            continue
        kullanilan.add(yol.name.lower())
        img, durum = goruntu_oku(yol, im["width"], im["height"])
        rapor["okuma"][durum] = rapor["okuma"].get(durum, 0) + 1
        if img is None or durum == "boyut_uyumsuz":
            rapor["uyarilar"].append(f"{ad_json}: görüntü boyutu etiketle uyuşmuyor ({durum}); atlandı")
            continue

        h, w = img.shape[:2]
        sx, sy = w / im["width"], h / im["height"]
        maske = np.zeros((h, w), np.uint8)
        polys = poligonlar.get(im["id"], [])
        if not polys:
            rapor["etiketsiz_goruntu"].append(ad_json)
        for poly in polys:
            if len(poly) < 6:
                continue
            pts = np.array(poly, np.float64).reshape(-1, 2) * (sx, sy)
            cv2.fillPoly(maske, [np.round(pts).astype(np.int32)], 255, lineType=cv2.LINE_8)

        if a.uzun_kenar and max(h, w) > a.uzun_kenar:
            olcek = a.uzun_kenar / max(h, w)
            yeni = (round(w * olcek), round(h * olcek))
            img = cv2.resize(img, yeni, interpolation=cv2.INTER_AREA)
            kaplama = cv2.resize(maske.astype(np.float32) / 255, yeni, interpolation=cv2.INTER_AREA)
            maske = ((kaplama >= 0.25) * 255).astype(np.uint8)

        ad = guvenli_ad(a.onek + Path(ad_json).stem)
        if ad in adlar:
            rapor["uyarilar"].append(f"{ad_json}: ad çakışması ({ad}); atlandı")
            continue
        adlar.add(ad)
        cv2.imwrite(str(a.cikti / "goruntuler" / f"{ad}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(a.cikti / "maskeler" / f"{ad}.png"), maske)

        # Önizleme: çatlak kırmızı, sınırları sarı
        k = 1280 / max(img.shape[:2])
        kucuk = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else img.copy()
        mk = cv2.resize(maske, kucuk.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        renk = kucuk.copy()
        renk[mk > 0] = (0, 0, 255)
        oniz = cv2.addWeighted(kucuk, 0.55, renk, 0.45, 0)
        kont, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(oniz, kont, -1, (0, 255, 255), 1)
        cv2.putText(oniz, f"{ad}  catlak %{100 * (maske > 0).mean():.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imwrite(str(a.cikti / "onizleme" / f"{ad}.jpg"), oniz, [cv2.IMWRITE_JPEG_QUALITY, 85])
        rapor["yazilan"] += 1

    rapor["jsonda_olmayan_foto"] = sorted(n for n in dosyalar if n not in kullanilan)
    rapor["negatif_eklenen"] = 0
    if a.etiketsizleri_negatif_say:
        for n in rapor["jsonda_olmayan_foto"]:
            img = cv2.imread(str(dosyalar[n]), cv2.IMREAD_COLOR)
            if img is None:
                continue
            if a.uzun_kenar and max(img.shape[:2]) > a.uzun_kenar:
                k = a.uzun_kenar / max(img.shape[:2])
                img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            ad = guvenli_ad(a.onek + Path(n).stem)
            if ad in adlar:
                continue
            adlar.add(ad)
            cv2.imwrite(str(a.cikti / "goruntuler" / f"{ad}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(a.cikti / "maskeler" / f"{ad}.png"), np.zeros(img.shape[:2], np.uint8))
            rapor["negatif_eklenen"] += 1
    (a.cikti / "rapor.json").write_text(json.dumps(rapor, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Kategoriler: {kategoriler}")
    print(f"JSON'da {rapor['json_goruntu']} görüntü, {rapor['json_poligon']} poligon")
    print(f"Yazılan görüntü-maske çifti: {rapor['yazilan']}")
    print(f"Okuma durumları: {rapor['okuma']}")
    if rapor["bulunamayan"]:
        print(f"UYARI: JSON'da olup klasörde bulunamayan {len(rapor['bulunamayan'])} dosya: {rapor['bulunamayan'][:10]}")
    if rapor["negatif_eklenen"]:
        print(f"Çatlaksız (boş maske) olarak eklenen: {rapor['negatif_eklenen']}")
    elif rapor["jsonda_olmayan_foto"]:
        print(f"UYARI: Klasörde olup JSON'da olmayan (etiketlenmemiş) {len(rapor['jsonda_olmayan_foto'])} foto: "
              f"{rapor['jsonda_olmayan_foto'][:10]}")
    if rapor["rle_atlandi"]:
        print(f"UYARI: {rapor['rle_atlandi']} etiket poligon değil (RLE/fırça); bu betik yalnızca poligon okur.")
    for u in rapor["uyarilar"][:20]:
        print("UYARI:", u)
    print(f"\nŞimdi {a.cikti / 'onizleme'} klasöründeki görüntülere bakın: kırmızı alanlar çatlağın üstünde mi?")


if __name__ == "__main__":
    main()
