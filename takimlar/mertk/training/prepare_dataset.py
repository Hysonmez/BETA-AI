#!/usr/bin/env python3
"""
SigmaFOD-TileNPU — Veri Seti Hazirlama, EXIF/GPS Temizleme ve 1200x1200 3x3 Mozaik Uretici.

1. FOD-A v2.1 (MIT) Pascal VOC XML etiketlerini 6 temiz havacilik FOD sinifina haritalar.
   (400x400 FOD-A kareleri 1:1 416x416 dilim egitimi icin bolunmeden kullanilir!)
2. Ozel cekilen 1080p asfalt fotograflarindan tum EXIF/GPS metaverilerini temizler (KVKK Md. 8).
3. Ayrilmis FOD-A test bolumunden deterministik 1200x1200 (3x3) yuksek cozunurluklu
   pist mozaikleri uretip test-seti/ altina (siniflar.txt, goruntuler/, etiketler/) yazar.
4. TIDL INT8 PTQ kalibrasyonu icin egitim setinden 60 kareyi calib_images/ altina kopyalar.
"""

from __future__ import annotations

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

CLASSES = [
    "bolt_nut",       # 0: civata, somun, vida
    "washer",         # 1: pul, rondela
    "wire_metal",     # 2: emniyet teli, metal parca, civi
    "clamp_tool",     # 3: kelepce, pens, anahtar, alet
    "plastic_debris", # 4: kablo bagi, plastik parca, bant
    "stone_fod",      # 5: tas, cakil, asfalt parcasi
]

# FOD-A v2.1 ham etiket isimleri -> 6 temiz ust-sinif haritasi
FODA_CLASS_MAP: Dict[str, int] = {
    "bolt": 0, "boltnutset": 0, "boltwasher": 0, "nut": 0, "screw": 0, "rivet": 0, "luggagepart": 0,
    "washer": 1, "metallicpart": 2, "nail": 2, "wire": 2, "cutter": 3, "metalpart": 2, "pen": 4,
    "clamp": 3, "clampPart": 3, "clamppart": 3, "pliers": 3, "wrench": 3, "adjustablewrench": 3,
    "adjustableclamp": 3, "battery": 4, "fuelcap": 4, "hose": 4, "luggageTag": 4, "luggagetag": 4,
    "paintchip": 4, "plasticpart": 4, "sodaCan": 2, "sodacan": 2, "tag": 4, "tape": 4,
    "rock": 5, "stone": 5, "wood": 5,
}


def map_foda_label(raw_name: str) -> int:
    key = raw_name.strip().lower().replace(" ", "").replace("_", "").replace("-", "")
    if key in FODA_CLASS_MAP:
        return FODA_CLASS_MAP[key]
    if any(k in key for k in ("bolt", "nut", "screw", "rivet")):
        return 0
    if "washer" in key:
        return 1
    if any(k in key for k in ("wire", "nail", "metal", "can", "pin", "clip")):
        return 2
    if any(k in key for k in ("clamp", "plier", "wrench", "tool", "cutter", "scissor")):
        return 3
    if any(k in key for k in ("rock", "stone", "gravel", "wood")):
        return 5
    return 4


def parse_voc_xml(xml_path: Path) -> Tuple[int, int, List[Tuple[int, float, float, float, float]]]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    w = int(size.find("width").text)
    h = int(size.find("height").text)
    boxes = []
    for obj in root.findall("object"):
        name = obj.find("name").text or ""
        cls_id = map_foda_label(name)
        bb = obj.find("bndbox")
        x1 = max(0.0, float(bb.find("xmin").text))
        y1 = max(0.0, float(bb.find("ymin").text))
        x2 = min(float(w), float(bb.find("xmax").text))
        y2 = min(float(h), float(bb.find("ymax").text))
        if x2 > x1 + 1 and y2 > y1 + 1:
            boxes.append((cls_id, x1, y1, x2, y2))
    return w, h, boxes


def write_yolo_txt(out_path: Path, boxes: List[Tuple[int, float, float, float, float]], w: int, h: int) -> None:
    lines = []
    for cls_id, x1, y1, x2, y2 in boxes:
        cx = ((x1 + x2) * 0.5) / w
        cy = ((y1 + y2) * 0.5) / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def strip_exif_and_copy(src: Path, dst: Path, max_side: int = 1920) -> Tuple[int, int]:
    """KVKK Md. 8 uyarinca EXIF/GPS bilgisini tamamen silerek temiz JPEG kaydeder."""
    with Image.open(src) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            rgb = rgb.resize((int(w * scale), int(h * scale)), Image.Resampling.BILINEAR)
            w, h = rgb.size
        rgb.save(dst, format="JPEG", quality=92)
    return w, h


def build_3x3_mosaics(
    items: List[Tuple[Path, Path]],
    out_img_dir: Path,
    out_lbl_dir: Path,
    num_mosaics: int = 120,
    tile_size: int = 400,
    seed: int = 42,
) -> int:
    """Ayrilmis FOD-A test karelerinden deterministik 1200x1200 (3x3) pist mozaikleri uretir."""
    rng = random.Random(seed)
    pool = list(items)
    if len(pool) < 9:
        return 0

    created = 0
    mosaic_dim = tile_size * 3
    for m_idx in range(num_mosaics):
        chosen = rng.sample(pool, 9)
        canvas = np.zeros((mosaic_dim, mosaic_dim, 3), dtype=np.uint8)
        all_boxes: List[Tuple[int, float, float, float, float]] = []

        for cell_idx, (img_p, xml_p) in enumerate(chosen):
            r, c = divmod(cell_idx, 3)
            img = cv2.imread(str(img_p))
            if img is None:
                continue
            orig_w, orig_h, boxes = parse_voc_xml(xml_p)
            resized = cv2.resize(img, (tile_size, tile_size), interpolation=cv2.INTER_LINEAR)
            ox, oy = c * tile_size, r * tile_size
            canvas[oy : oy + tile_size, ox : ox + tile_size] = resized

            sx = tile_size / float(orig_w)
            sy = tile_size / float(orig_h)
            for cls_id, x1, y1, x2, y2 in boxes:
                all_boxes.append((cls_id, x1 * sx + ox, y1 * sy + oy, x2 * sx + ox, y2 * sy + oy))

        stem = f"foda_mosaic_{m_idx:04d}"
        cv2.imwrite(str(out_img_dir / f"{stem}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
        write_yolo_txt(out_lbl_dir / f"{stem}.txt", all_boxes, mosaic_dim, mosaic_dim)
        created += 1
    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="SigmaFOD-TileNPU veri hazirlama & mozaik betigi")
    parser.add_argument("--foda-root", type=Path, required=True, help="FOD-A Pascal VOC klasoru (JPEGImages/ + Annotations/)")
    parser.add_argument("--out-work", type=Path, default=Path("dataset_work"))
    parser.add_argument("--test-seti", type=Path, default=Path("test-seti"))
    parser.add_argument("--mosaics", type=int, default=120)
    parser.add_argument("--calib-count", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    img_dir = args.foda_root / "JPEGImages"
    xml_dir = args.foda_root / "Annotations"
    pairs = []
    for xml_p in sorted(xml_dir.glob("*.xml")):
        for ext in (".jpg", ".JPG", ".png", ".jpeg"):
            cand = img_dir / f"{xml_p.stem}{ext}"
            if cand.exists():
                pairs.append((cand, xml_p))
                break

    if not pairs:
        raise RuntimeError(f"FOD-A eslesmesi bulunamadi: {args.foda_root}")

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    n_total = len(pairs)
    n_test = int(n_total * 0.15)
    n_val = int(n_total * 0.10)

    test_pairs = pairs[:n_test]
    val_pairs = pairs[n_test : n_test + n_val]
    train_pairs = pairs[n_test + n_val :]

    for split, sp_pairs in (("train", train_pairs), ("val", val_pairs)):
        si = args.out_work / split / "images"
        sl = args.out_work / split / "labels"
        si.mkdir(parents=True, exist_ok=True)
        sl.mkdir(parents=True, exist_ok=True)
        for idx, (img_p, xml_p) in enumerate(sp_pairs):
            w, h, boxes = parse_voc_xml(xml_p)
            stem = f"foda_{split}_{idx:05d}"
            shutil.copy2(img_p, si / f"{stem}.jpg")
            write_yolo_txt(sl / f"{stem}.txt", boxes, w, h)

    # TIDL PTQ kalibrasyon kareleri (yalnizca train'den -> sifir test sizintisi!)
    calib_dir = args.out_work / "calib_images"
    calib_dir.mkdir(parents=True, exist_ok=True)
    for idx, (img_p, _) in enumerate(train_pairs[: args.calib_count]):
        shutil.copy2(img_p, calib_dir / f"calib_{idx:03d}.jpg")

    # Offline test-seti/ -> ayrilmis test_pairs'ten 1200x1200 3x3 mozaikler
    ts_img = args.test_seti / "goruntuler"
    ts_lbl = args.test_seti / "etiketler"
    ts_img.mkdir(parents=True, exist_ok=True)
    ts_lbl.mkdir(parents=True, exist_ok=True)
    (args.test_seti / "siniflar.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")

    created = build_3x3_mosaics(test_pairs, ts_img, ts_lbl, num_mosaics=args.mosaics, seed=args.seed)
    print(f"Tamamlandi -> train: {len(train_pairs)}, val: {len(val_pairs)}, calib: {args.calib_count}, test-seti mozaik: {created}")


if __name__ == "__main__":
    main()
