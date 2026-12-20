#!/usr/bin/env python3
"""Open Images V7 doğrulama bölümünden 7 araç tipine uyan, tek araçlı görüntüleri seçer.

Etiket kaynağı tamamen Open Images'tır (insanlarca çizilmiş kutular + insanlarca doğrulanmış görüntü
düzeyi etiketler); sınıf bu etiketlerden kurallı olarak türetilir, model kullanılmaz.

Çıktı (<cikti>/):
  aday.csv        ImageID, sinif, kutu (0-1), lisans/yazar bilgisi
  etiketler/      <ImageID>.txt (YOLO, modelin sınıf sırası)
  bulanik/        <ImageID>.txt Open Images'ın plaka (0) ve insan yüzü (1) kutuları (YOLO biçimi)
  indir.txt       görüntü adresleri

  python oi_sec.py <meta klasörü> <cikti> --egitim-adlari <eğitim görüntü adları listesi> --sinif-basi 45
"""
import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

SINIFLAR = ["hatchback", "kamyon", "minibus", "panelvan", "pickup", "sedan", "suv"]
M = {
    "car": "/m/0k4j", "truck": "/m/07r04", "van": "/m/0h2r6", "bus": "/m/01bjv", "taxi": "/m/0pg52",
    "ambulance": "/m/012n7d", "limousine": "/m/01lcw4", "land_vehicle": "/m/01prls", "vehicle": "/m/07yv9",
    "hatchback": "/m/01cmcs", "sedan": "/m/021mp2", "suv": "/m/0ctrp", "compact_suv": "/m/0539n0",
    "pickup": "/m/0cvq3", "minibus": "/m/045jsc", "microvan": "/m/02vmj2h", "minivan": "/m/057gn",
    "trailer_truck": "/m/078my", "coupe": "/m/01d1dj", "convertible": "/m/019qw9", "wagon": "/m/016gvg",
    "sports_car": "/m/012mq4", "kei_car": "/m/01h5hb", "plate": "/m/01jfm_", "face": "/m/0dzct",
}
ARAC_KUTU = {M[k]: k for k in ("car", "truck", "van", "bus", "taxi", "ambulance", "limousine", "land_vehicle", "vehicle")}
TIP = {M[k]: k for k in ("hatchback", "sedan", "suv", "compact_suv", "pickup", "minibus", "microvan", "minivan",
                         "van", "truck", "trailer_truck", "coupe", "convertible", "wagon", "sports_car",
                         "kei_car", "limousine", "taxi", "ambulance", "bus")}
DISLA = {"coupe", "convertible", "wagon", "kei_car", "limousine", "taxi", "ambulance", "bus", "minivan"}


def iou(a, b):
    ix = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[2], b[2]))
    i = ix * iy
    u = (a[1] - a[0]) * (a[3] - a[2]) + (b[1] - b[0]) * (b[3] - b[2]) - i
    return i / u if u > 0 else 0.0


def sinif_bul(pozitif, kutu_turu):
    T = pozitif
    if T & DISLA:
        return None
    suv = bool(T & {"suv", "compact_suv"})
    binek = {"sedan", "hatchback"} & T
    if "pickup" in T:
        return "pickup" if not (suv or binek or T & {"van", "minibus", "microvan"}) and kutu_turu in ("car", "truck", "land_vehicle", "vehicle") else None
    if suv:
        return "suv" if not (binek or T & {"van", "minibus", "microvan", "truck"}) and kutu_turu in ("car", "land_vehicle", "vehicle") else None
    if "sedan" in T:
        return "sedan" if not (T & {"hatchback", "van", "minibus", "microvan", "truck"}) and kutu_turu in ("car", "land_vehicle", "vehicle") else None
    if "hatchback" in T:
        return "hatchback" if not (T & {"van", "minibus", "microvan", "truck"}) and kutu_turu in ("car", "land_vehicle", "vehicle") else None
    if T & {"minibus", "microvan"}:
        return "minibus" if not (T & {"truck", "trailer_truck"}) and kutu_turu in ("van", "car", "land_vehicle", "vehicle") else None
    if "van" in T or kutu_turu == "van":
        return "panelvan" if not (T & {"truck", "trailer_truck"}) and kutu_turu in ("van", "land_vehicle", "vehicle") else None
    if T & {"truck", "trailer_truck"} or kutu_turu == "truck":
        return "kamyon" if kutu_turu in ("truck", "land_vehicle", "vehicle") else None
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("meta")
    ap.add_argument("cikti")
    ap.add_argument("--egitim-adlari", required=True, help="eğitim/doğrulama/test görüntü adlarının listesi (txt)")
    ap.add_argument("--sinif-basi", type=int, default=45)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--min-genislik", type=float, default=0.12)
    ap.add_argument("--bolum", nargs="+", default=["validation", "test"])
    a = ap.parse_args()
    meta, cikti = Path(a.meta), Path(a.cikti)

    egitimde = set()
    for ad in Path(a.egitim_adlari).read_text(encoding="utf-8", errors="replace").split():
        for parca in ad.replace("-", "_").split("_"):
            if len(parca) == 16 and all(c in "0123456789abcdef" for c in parca):
                egitimde.add(parca)

    kutular = defaultdict(list)       # ImageID -> [(tur, x0, x1, y0, y1, grup, tasvir, ic)]
    gizle = defaultdict(list)         # ImageID -> [(0/1, x0, x1, y0, y1)]
    bolum_of = {}
    for bolum in a.bolum:
      with open(meta / f"{bolum}-annotations-bbox.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            bolum_of[r["ImageID"]] = bolum
            lab = r["LabelName"]
            kutu = (float(r["XMin"]), float(r["XMax"]), float(r["YMin"]), float(r["YMax"]))
            if lab in ARAC_KUTU:
                kutular[r["ImageID"]].append((ARAC_KUTU[lab], *kutu, r["IsGroupOf"] == "1",
                                              r["IsDepiction"] == "1", r["IsInside"] == "1"))
            elif lab == M["plate"]:
                gizle[r["ImageID"]].append((0, *kutu))
            elif lab == M["face"]:
                gizle[r["ImageID"]].append((1, *kutu))

    pozitif = defaultdict(set)
    for bolum in a.bolum:
      kisa = "val" if bolum == "validation" else bolum
      with open(meta / f"oidv7-{kisa}-annotations-human-imagelabels.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["LabelName"] in TIP and float(r["Confidence"]) == 1.0:
                pozitif[r["ImageID"]].add(TIP[r["LabelName"]])

    neden = Counter()
    adaylar = defaultdict(list)
    for img, kl in kutular.items():
        if img in egitimde:
            neden["egitimde"] += 1
            continue
        birlesik = []
        for k in sorted(kl, key=lambda k: -(k[2] - k[1]) * (k[4] - k[3])):
            if all(iou(k[1:5], b[1:5]) < 0.6 for b in birlesik):
                birlesik.append(k)
        if len(birlesik) != 1:
            neden["arac_sayisi_1_degil"] += 1
            continue
        tur, x0, x1, y0, y1, grup, tasvir, ic = birlesik[0]
        if grup or tasvir or ic:
            neden["grup/tasvir/ic"] += 1
            continue
        if x1 - x0 < a.min_genislik:
            neden["kucuk"] += 1
            continue
        s = sinif_bul(pozitif.get(img, set()), tur)
        if s is None:
            neden["tip_belirsiz"] += 1
            continue
        adaylar[s].append((img, (x0, x1, y0, y1)))

    print("elenme nedenleri:", dict(neden))
    print("sınıf başına aday:", {s: len(adaylar[s]) for s in SINIFLAR})

    lisans = {}
    for bolum in a.bolum:
      with open(meta / f"{bolum}-images-with-rotation.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            lisans[r["ImageID"]] = r

    random.seed(a.tohum)
    (cikti / "etiketler").mkdir(parents=True, exist_ok=True)
    (cikti / "bulanik").mkdir(parents=True, exist_ok=True)
    satirlar, adresler = [], []
    for s in SINIFLAR:
        uygun = [(img, k) for img, k in adaylar[s]
                 if lisans.get(img, {}).get("OriginalURL") and lisans[img].get("Rotation") == "0.0"]
        secim = random.sample(uygun, min(a.sinif_basi, len(uygun)))
        for img, (x0, x1, y0, y1) in secim:
            l = lisans[img]
            c = SINIFLAR.index(s)
            (cikti / "etiketler" / f"{img}.txt").write_text(
                f"{c} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}\n", encoding="utf-8")
            (cikti / "bulanik" / f"{img}.txt").write_text("".join(
                f"{t} {(gx0 + gx1) / 2:.6f} {(gy0 + gy1) / 2:.6f} {gx1 - gx0:.6f} {gy1 - gy0:.6f}\n"
                for t, gx0, gx1, gy0, gy1 in gizle.get(img, [])), encoding="utf-8")
            satirlar.append({"ImageID": img, "bolum": bolum_of[img], "sinif": s, "Rotation": l.get("Rotation", ""),
                             "OriginalURL": l.get("OriginalURL", ""),
                             "OriginalLandingURL": l.get("OriginalLandingURL", ""),
                             "License": l.get("License", ""), "Author": l.get("Author", ""),
                             "AuthorProfileURL": l.get("AuthorProfileURL", ""), "Title": l.get("Title", "")})
            adresler.append(f"https://s3.amazonaws.com/open-images-dataset/{bolum_of[img]}/{img}.jpg")
    with open(cikti / "aday.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)
    (cikti / "indir.txt").write_text("\n".join(adresler) + "\n", encoding="utf-8")
    print(f"seçilen: {len(satirlar)}", Counter(r["sinif"] for r in satirlar))
    print("lisanslar:", Counter(r["License"] for r in satirlar).most_common(5))
    print("döndürme:", Counter(r["Rotation"] for r in satirlar))


if __name__ == "__main__":
    main()
