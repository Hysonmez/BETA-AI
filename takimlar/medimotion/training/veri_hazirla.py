"""RDD2022 (VOC XML), YOLO (.txt) ve COCO JSON kaynaklarını birleştirip 3 sınıflı (cukur, kasis, arac) COCO veri seti üretir."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SINIFLAR = ("cukur", "kasis", "arac")
SINIF_TO_ID = {ad: idx for idx, ad in enumerate(SINIFLAR)}
GORUNTU_UZANTILARI = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def gorsel_boyutu_oku(yol: Path) -> tuple[int, int]:
    """JPEG/PNG/BMP boyutunu harici bağımlılık olmadan (gerekirse PIL/cv2 ile) okur."""
    try:
        from PIL import Image
        with Image.open(yol) as im:
            return im.size
    except ImportError:
        pass
    try:
        import cv2
        kare = cv2.imread(str(yol))
        if kare is not None:
            h, w = kare.shape[:2]
            return int(w), int(h)
    except ImportError:
        pass
    raise RuntimeError(f"Görüntü boyutu okunamadı (Pillow veya OpenCV gerekli): {yol}")


def esleme_coz(deger: str) -> dict[str, str]:
    """'D40=cukur,0=kasis' biçimindeki sınıf eşleme metnini sözlüğe çevirir."""
    sonuc: dict[str, str] = {}
    for parca in deger.split(","):
        parca = parca.strip()
        if not parca:
            continue
        if "=" not in parca:
            raise ValueError(f"Geçersiz eşleme: {parca} (beklenen: kaynak=hedef)")
        kaynak, hedef = (x.strip() for x in parca.split("=", 1))
        if hedef not in SINIF_TO_ID:
            raise ValueError(f"Bilinmeyen hedef sınıf: {hedef}. Geçerliler: {SINIFLAR}")
        sonuc[kaynak] = hedef
    return sonuc


def voc_xml_oku(kok: Path, sinif_esle: dict[str, str], grup_etiketi: str) -> list[dict[str, Any]]:
    """RDD2022 gibi Pascal VOC XML klasörlerinden görüntü + kutu kayıtlarını okur."""
    kayitlar: list[dict[str, Any]] = []
    xml_dosyalari = sorted(kok.rglob("*.xml"))
    for xml_yolu in xml_dosyalari:
        try:
            agac = ET.parse(xml_yolu)
        except ET.ParseError:
            continue
        kok_node = agac.getroot()
        dosya_adi = (kok_node.findtext("filename") or "").strip()

        gorsel_yolu = None
        aday_adlar = [dosya_adi] if dosya_adi else []
        aday_adlar.extend(f"{xml_yolu.stem}{uz}" for uz in GORUNTU_UZANTILARI)
        aday_klasorler = [xml_yolu.parent]
        for ust in xml_yolu.parents[:3]:
            aday_klasorler.extend((ust / "images", ust / "JPEGImages"))
        for klasor in aday_klasorler:
            if not klasor.is_dir():
                continue
            for ad in aday_adlar:
                aday = klasor / Path(ad).name
                if aday.is_file():
                    gorsel_yolu = aday
                    break
            if gorsel_yolu is not None:
                break
        if gorsel_yolu is None:
            continue

        size_node = kok_node.find("size")
        w = int(float(size_node.findtext("width", "0"))) if size_node is not None else 0
        h = int(float(size_node.findtext("height", "0"))) if size_node is not None else 0
        if w <= 0 or h <= 0:
            w, h = gorsel_boyutu_oku(gorsel_yolu)

        kutular: list[dict[str, Any]] = []
        for obj in kok_node.findall("object"):
            ham_ad = (obj.findtext("name") or "").strip()
            hedef = sinif_esle.get(ham_ad)
            if hedef is None:
                continue
            bnd = obj.find("bndbox")
            if bnd is None:
                continue
            xmin = max(0.0, float(bnd.findtext("xmin", "0")))
            ymin = max(0.0, float(bnd.findtext("ymin", "0")))
            xmax = min(float(w), float(bnd.findtext("xmax", "0")))
            ymax = min(float(h), float(bnd.findtext("ymax", "0")))
            bw, bh = xmax - xmin, ymax - ymin
            if bw >= 2.0 and bh >= 2.0:
                kutular.append({"sinif": hedef, "bbox": [xmin, ymin, bw, bh]})

        if kutular:
            ulke_veya_klasor = xml_yolu.relative_to(kok).parts[0] if xml_yolu.parent != kok else grup_etiketi
            kayitlar.append({
                "gorsel": gorsel_yolu,
                "width": w,
                "height": h,
                "grup": f"{grup_etiketi}:{ulke_veya_klasor}",
                "kutular": kutular,
            })
    return kayitlar


def yolo_oku(kok: Path, sinif_esle: dict[str, str], grup_etiketi: str) -> list[dict[str, Any]]:
    """YOLO .txt etiketli klasörlerden (train/valid/test veya tek klasör) kayıtları okur."""
    kayitlar: list[dict[str, Any]] = []
    txt_dosyalari = sorted(p for p in kok.rglob("*.txt") if p.name.lower() not in ("classes.txt", "readme.txt"))
    for txt_yolu in txt_dosyalari:
        gorsel_yolu = None
        ebeveyn = txt_yolu.parent.parent
        for klasor in (ebeveyn / "images", txt_yolu.parent):
            for uz in GORUNTU_UZANTILARI:
                aday = klasor / f"{txt_yolu.stem}{uz}"
                if aday.is_file():
                    gorsel_yolu = aday
                    break
            if gorsel_yolu is not None:
                break
        if gorsel_yolu is None:
            continue

        w, h = gorsel_boyutu_oku(gorsel_yolu)
        kutular: list[dict[str, Any]] = []
        for satir in txt_yolu.read_text(encoding="utf-8", errors="ignore").splitlines():
            parcalar = satir.strip().split()
            if len(parcalar) < 5:
                continue
            hedef = sinif_esle.get(parcalar[0])
            if hedef is None:
                continue
            vals = [float(v) for v in parcalar[1:]]
            if len(vals) == 4:
                cx, cy, bw_n, bh_n = vals
                bw = bw_n * w
                bh = bh_n * h
                xmin = max(0.0, (cx * w) - bw / 2.0)
                ymin = max(0.0, (cy * h) - bh / 2.0)
                xmax = min(float(w), xmin + bw)
                ymax = min(float(h), ymin + bh)
            elif len(vals) >= 6 and len(vals) % 2 == 0:
                xs = [v * w for v in vals[0::2]]
                ys = [v * h for v in vals[1::2]]
                xmin = max(0.0, min(xs))
                ymin = max(0.0, min(ys))
                xmax = min(float(w), max(xs))
                ymax = min(float(h), max(ys))
            else:
                continue
            if xmax - xmin >= 2.0 and ymax - ymin >= 2.0:
                kutular.append({"sinif": hedef, "bbox": [xmin, ymin, xmax - xmin, ymax - ymin]})

        if kutular:
            alt_grup = txt_yolu.relative_to(kok).parts[0] if txt_yolu.parent != kok else "genel"
            kayitlar.append({
                "gorsel": gorsel_yolu,
                "width": w,
                "height": h,
                "grup": f"{grup_etiketi}:{alt_grup}",
                "kutular": kutular,
            })
    return kayitlar


def coco_oku(
    json_yolu: Path,
    gorsel_koku: Path,
    sinif_esle: dict[str, str],
    grup_etiketi: str,
    azami_gorsel: int | None = None,
    tohum: int = 42,
) -> list[dict[str, Any]]:
    """Mevcut bir COCO JSON dosyasından seçili sınıfları süzüp okur."""
    veri = json.loads(json_yolu.read_text(encoding="utf-8"))
    kategoriler = {cat["id"]: cat["name"] for cat in veri.get("categories", [])}
    gorseller = {img["id"]: img for img in veri.get("images", [])}

    gorsel_kutulari: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in veri.get("annotations", []):
        if ann.get("iscrowd", 0):
            continue
        kat_adi = kategoriler.get(ann["category_id"])
        hedef = sinif_esle.get(str(kat_adi)) or sinif_esle.get(str(ann["category_id"]))
        if hedef is None:
            continue
        x, y, bw, bh = (float(v) for v in ann["bbox"])
        if bw >= 2.0 and bh >= 2.0:
            gorsel_kutulari[ann["image_id"]].append({"sinif": hedef, "bbox": [x, y, bw, bh]})

    id_listesi = sorted(gorsel_kutulari)
    if azami_gorsel is not None and len(id_listesi) > azami_gorsel:
        rng = random.Random(tohum)
        id_listesi = rng.sample(id_listesi, azami_gorsel)

    kayitlar: list[dict[str, Any]] = []
    for img_id in id_listesi:
        img_bilgi = gorseller.get(img_id)
        if not img_bilgi:
            continue
        gorsel_yolu = gorsel_koku / img_bilgi["file_name"]
        if not gorsel_yolu.is_file():
            gorsel_yolu = gorsel_koku / Path(img_bilgi["file_name"]).name
        if not gorsel_yolu.is_file():
            continue
        kayitlar.append({
            "gorsel": gorsel_yolu,
            "width": int(img_bilgi["width"]),
            "height": int(img_bilgi["height"]),
            "grup": f"{grup_etiketi}:{Path(img_bilgi['file_name']).parent.name or 'coco'}",
            "kutular": gorsel_kutulari[img_id],
        })
    return kayitlar


def bolumle(
    kayitlar: list[dict[str, Any]],
    val_orani: float,
    test_orani: float,
    tohum: int,
) -> dict[str, list[dict[str, Any]]]:
    """Görüntü dosyası ve grup düzeyinde train/val/test bölünmesi üretir."""
    rng = random.Random(tohum)
    gruplar: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for kayit in kayitlar:
        gruplar[kayit["grup"]].append(kayit)

    bolumler: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for grup_adi in sorted(gruplar):
        oge_listesi = list(gruplar[grup_adi])
        rng.shuffle(oge_listesi)
        n = len(oge_listesi)
        n_test = int(round(n * test_orani)) if n >= 5 else 0
        n_val = int(round(n * val_orani)) if n >= 3 else 0
        if n_test + n_val >= n:
            n_test = max(0, min(n_test, n - 2))
            n_val = max(0, min(n_val, n - 1 - n_test))
        bolumler["test"].extend(oge_listesi[:n_test])
        bolumler["val"].extend(oge_listesi[n_test:n_test + n_val])
        bolumler["train"].extend(oge_listesi[n_test + n_val:])
    return bolumler


def coco_yaz(bolumler: dict[str, list[dict[str, Any]]], cikti_koku: Path, kopyala: bool = True) -> dict[str, Any]:
    """COCO 2017 dizin düzeninde görüntüleri ve JSON etiket dosyalarını yazar."""
    ann_dir = cikti_koku / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    ozet: dict[str, Any] = {"siniflar": list(SINIFLAR), "bolumler": {}}

    kategoriler = [{"id": idx, "name": ad, "supercategory": "road_scene"} for idx, ad in enumerate(SINIFLAR)]
    ad_haritasi = {"train": "train2017", "val": "val2017", "test": "test2017"}

    for bolum_adi, kayitlar in bolumler.items():
        alt_klasor = ad_haritasi[bolum_adi]
        gorsel_cikti_dir = cikti_koku / alt_klasor
        gorsel_cikti_dir.mkdir(parents=True, exist_ok=True)

        images_json = []
        anns_json = []
        sinif_sayac: Counter[str] = Counter()
        ann_id = 1

        for img_id, kayit in enumerate(kayitlar, start=1):
            src = kayit["gorsel"]
            kisa_hash = hashlib.sha1(str(src).encode("utf-8")).hexdigest()[:8]
            yeni_ad = f"{bolum_adi}_{img_id:06d}_{kisa_hash}{src.suffix.lower()}"
            hedef_gorsel = gorsel_cikti_dir / yeni_ad
            if not hedef_gorsel.exists():
                if kopyala:
                    shutil.copy2(src, hedef_gorsel)
                else:
                    hedef_gorsel.symlink_to(src.resolve())

            images_json.append({
                "id": img_id,
                "file_name": yeni_ad,
                "width": kayit["width"],
                "height": kayit["height"],
            })

            for kutu in kayit["kutular"]:
                x, y, bw, bh = kutu["bbox"]
                sinif = kutu["sinif"]
                sinif_sayac[sinif] += 1
                anns_json.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": SINIF_TO_ID[sinif],
                    "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                })
                ann_id += 1

        coco_sozluk = {"images": images_json, "annotations": anns_json, "categories": kategoriler}
        json_yolu = ann_dir / f"instances_{alt_klasor}.json"
        json_yolu.write_text(json.dumps(coco_sozluk, ensure_ascii=False), encoding="utf-8")

        ozet["bolumler"][bolum_adi] = {
            "gorsel_sayisi": len(images_json),
            "kutu_sayisi": len(anns_json),
            "sinif_dagilimi": dict(sinif_sayac),
            "json": str(json_yolu),
        }

    (cikti_koku / "veri_ozeti.json").write_text(json.dumps(ozet, indent=2, ensure_ascii=False), encoding="utf-8")
    return ozet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cikti", type=Path, required=True, help="Çıktı COCO veri seti klasörü")
    parser.add_argument("--voc-kaynak", action="append", default=[],
                        help="yol::esleme biçiminde VOC XML kaynağı (ör. /data/RDD2022::D40=cukur)")
    parser.add_argument("--yolo-kaynak", action="append", default=[],
                        help="yol::esleme biçiminde YOLO kaynağı (ör. /data/kasis::0=kasis)")
    parser.add_argument("--coco-kaynak", action="append", default=[],
                        help="json::gorsel_koku::esleme[::azami] biçiminde COCO kaynağı")
    parser.add_argument("--val-orani", type=float, default=0.15)
    parser.add_argument("--test-orani", type=float, default=0.10)
    parser.add_argument("--tohum", type=int, default=42)
    parser.add_argument("--symlink", action="store_true", help="Kopyalamak yerine sembolik bağ oluştur")
    args = parser.parse_args()

    tum_kayitlar: list[dict[str, Any]] = []
    for idx, spec in enumerate(args.voc_kaynak):
        yol_str, esle_str = spec.split("::", 1)
        tum_kayitlar.extend(voc_xml_oku(Path(yol_str), esleme_coz(esle_str), f"voc_{idx}"))

    for idx, spec in enumerate(args.yolo_kaynak):
        yol_str, esle_str = spec.split("::", 1)
        tum_kayitlar.extend(yolo_oku(Path(yol_str), esleme_coz(esle_str), f"yolo_{idx}"))

    for idx, spec in enumerate(args.coco_kaynak):
        parcalar = spec.split("::")
        json_yolu, gorsel_koku, esle_str = Path(parcalar[0]), Path(parcalar[1]), parcalar[2]
        azami = int(parcalar[3]) if len(parcalar) > 3 and parcalar[3] else None
        tum_kayitlar.extend(
            coco_oku(json_yolu, gorsel_koku, esleme_coz(esle_str), f"coco_{idx}", azami_gorsel=azami, tohum=args.tohum + idx)
        )

    if not tum_kayitlar:
        raise SystemExit("Hiç geçerli etiketli görüntü bulunamadı.")

    bolumler = bolumle(tum_kayitlar, val_orani=args.val_orani, test_orani=args.test_orani, tohum=args.tohum)
    ozet = coco_yaz(bolumler, args.cikti, kopyala=not args.symlink)
    print(json.dumps(ozet, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
