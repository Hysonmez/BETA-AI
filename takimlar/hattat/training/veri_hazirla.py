"""Roboflow YOLOv8 dışa aktarımlarından eğitim setlerini üretir.

- Bölme video bazlıdır: test ve doğrulama videolarının hiçbir karesi eğitime girmez.
- direk: tam kareler (1280 genişliğe küçültülür), direk çokgenleri kutuya çevrilir.
- izolator: kart üzerindeki çıkarımla aynı 2x2 karo düzeni (1920x1080 kare -> 1024x576 karolar
  -> 640x360). izalatör setindeki 4K karoları aynı ölçeğe indirilir.
- hasar: deneysel; tek videodan geldiği için ayrık test yoktur (README'de yazılır).
- test_seti: jüri için tam kareler (1920x1080) + YOLO etiketleri + hangi sınıfın etiketli olduğu.

Kullanım: python veri_hazirla.py <ham_dizin> <cikis_dizin>
"""
import json
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

HAM = Path(sys.argv[1])
CIKIS = Path(sys.argv[2])

# En çok direk içeren 2026_0005 eğitimde kalır; her iki uçuş gününden birer video test için ayrılır.
TEST_VIDEOLARI = {"DJI_20261103122532_0002", "DJI_20240513114138_0028"}
DOGRULAMA_VIDEOLARI = {"DJI_20261103122814_0003", "DJI_20240513112356_0002"}

# Kart üzerindeki izolatör karolaması: 1920x1080 kare, 1024x576 karo, 640x360 ağ girişi
KARE_W, KARE_H = 1920, 1080
KARO_W, KARO_H = 1024, 576
KARO_X = (0, KARE_W - KARO_W)
KARO_Y = (0, KARE_H - KARO_H)
KARO_OLCEK = 640 / KARO_W
DIREK_GENISLIK = 1280
MIN_GORUNURLUK = 0.5

VIDEO_RE = re.compile(r"(DJI_\d{14}_\d{4})")
ROBOFLOW_EK = re.compile(r"_(jpg|jpeg|png)\.rf\.[0-9a-f]+\.(jpg|jpeg|png)$", re.I)


def kare_adi(dosya: str) -> str:
    return ROBOFLOW_EK.sub("", dosya)


def video(ad: str) -> str:
    m = VIDEO_RE.search(ad)
    return m.group(1) if m else "diger"


def bolme(ad: str) -> str:
    v = video(ad)
    if v in TEST_VIDEOLARI:
        return "test"
    if v in DOGRULAMA_VIDEOLARI:
        return "val"
    return "train"


def yolo_kutular(etiket: Path, W: int, H: int, siniflar=None):
    """YOLO satırlarını (sınıf, x1, y1, x2, y2) piksel kutularına çevirir; çokgenleri kutuya indirger."""
    kutular = []
    if not etiket.exists():
        return kutular
    for satir in etiket.read_text().split("\n"):
        p = satir.split()
        if not p:
            continue
        c = int(p[0])
        if siniflar is not None and c not in siniflar:
            continue
        if len(p) == 5:
            cx, cy, w, h = (float(v) for v in p[1:])
            x1, y1, x2, y2 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
        else:
            xs = [float(v) * W for v in p[1::2]]
            ys = [float(v) * H for v in p[2::2]]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        kutular.append((c, max(0.0, x1), max(0.0, y1), min(W, x2), min(H, y2)))
    return kutular


def kaynak_kareler(set_adi: str):
    """{kare_adi: (goruntu_yolu, etiket_yolu)} — Roboflow'un kendi bölmesi yok sayılır."""
    kareler = {}
    for img in sorted((HAM / set_adi).glob("*/images/*")):
        etiket = img.parent.parent / "labels" / (img.stem + ".txt")
        kareler[kare_adi(img.name)] = (img, etiket)
    return kareler


class Coco:
    def __init__(self, siniflar):
        self.siniflar = siniflar
        self.veri = defaultdict(lambda: {"images": [], "annotations": [],
                                         "categories": [{"id": i + 1, "name": s} for i, s in enumerate(siniflar)]})
        self.sayac = defaultdict(int)

    def ekle(self, bol: str, dosya: str, W: int, H: int, kutular):
        d = self.veri[bol]
        img_id = len(d["images"]) + 1
        d["images"].append({"id": img_id, "file_name": dosya, "width": W, "height": H})
        for c, x1, y1, x2, y2 in kutular:
            w, h = x2 - x1, y2 - y1
            if w < 1 or h < 1:
                continue
            d["annotations"].append({"id": len(d["annotations"]) + 1, "image_id": img_id, "category_id": c + 1,
                                     "bbox": [round(x1, 2), round(y1, 2), round(w, 2), round(h, 2)],
                                     "area": round(w * h, 2), "iscrowd": 0})
            self.sayac[(bol, self.siniflar[c])] += 1

    def yaz(self, kok: Path):
        for bol, d in self.veri.items():
            (kok / f"{bol}.json").write_text(json.dumps(d), encoding="utf-8")
            print(f"  {kok.name}/{bol}: {len(d['images'])} görüntü, {len(d['annotations'])} kutu")


def direk_seti():
    kok = CIKIS / "direk"
    coco = Coco(["direk"])
    for ad, (img_yol, etiket) in kaynak_kareler("MergeKabloDirek.v1i.yolov8").items():
        img = Image.open(img_yol).convert("RGB")
        W, H = img.size
        olcek = DIREK_GENISLIK / W
        yeni = img.resize((DIREK_GENISLIK, round(H * olcek)), Image.BILINEAR)
        bol = bolme(ad)
        (kok / bol).mkdir(parents=True, exist_ok=True)
        dosya = f"{bol}/{ad}.jpg"
        yeni.save(kok / dosya, quality=92)
        kutular = [(0, x1 * olcek, y1 * olcek, x2 * olcek, y2 * olcek)
                   for c, x1, y1, x2, y2 in yolo_kutular(etiket, W, H, siniflar={0})]
        coco.ekle(bol, dosya, *yeni.size, kutular)
    coco.yaz(kok)


def karo_kutulari(kutular, x0, y0):
    """Karoya düşen kutuları kırpar; görünür alanı yarıdan az olanları atar."""
    sonuc = []
    for c, x1, y1, x2, y2 in kutular:
        kx1, ky1 = max(x1, x0), max(y1, y0)
        kx2, ky2 = min(x2, x0 + KARO_W), min(y2, y0 + KARO_H)
        if kx2 <= kx1 or ky2 <= ky1:
            continue
        if (kx2 - kx1) * (ky2 - ky1) < MIN_GORUNURLUK * (x2 - x1) * (y2 - y1):
            continue
        sonuc.append((c, (kx1 - x0) * KARO_OLCEK, (ky1 - y0) * KARO_OLCEK,
                      (kx2 - x0) * KARO_OLCEK, (ky2 - y0) * KARO_OLCEK))
    return sonuc


def izolator_seti():
    kok = CIKIS / "izolator"
    coco = Coco(["izolator"])
    # 1) insulator seti: tam kareler -> 1920x1080 -> 2x2 karo
    for ad, (img_yol, etiket) in kaynak_kareler("insulator.v1i.yolov8").items():
        img = Image.open(img_yol).convert("RGB")
        W, H = img.size
        kutular = yolo_kutular(etiket, W, H, siniflar={0})
        if (W, H) != (KARE_W, KARE_H):
            sx, sy = KARE_W / W, KARE_H / H
            img = img.resize((KARE_W, KARE_H), Image.BILINEAR)
            kutular = [(c, x1 * sx, y1 * sy, x2 * sx, y2 * sy) for c, x1, y1, x2, y2 in kutular]
        bol = bolme(ad)
        (kok / bol).mkdir(parents=True, exist_ok=True)
        for ix, x0 in enumerate(KARO_X):
            for iy, y0 in enumerate(KARO_Y):
                karo = img.crop((x0, y0, x0 + KARO_W, y0 + KARO_H)).resize((640, 360), Image.BILINEAR)
                dosya = f"{bol}/{ad}_k{iy}{ix}.jpg"
                karo.save(kok / dosya, quality=92)
                coco.ekle(bol, dosya, 640, 360, karo_kutulari(kutular, x0, y0))
    # 2) izalatör seti: 4K'dan kesilmiş 1280x1280 karolar -> aynı ölçek (4K -> 1080p: x0.5, sonra x0.625)
    for ad, (img_yol, etiket) in kaynak_kareler("izalator.v2i.yolov8").items():
        img = Image.open(img_yol).convert("RGB")
        W, H = img.size
        olcek = 0.5 * KARO_OLCEK
        yeni = img.resize((round(W * olcek), round(H * olcek)), Image.BILINEAR)
        bol = bolme(ad)
        (kok / bol).mkdir(parents=True, exist_ok=True)
        dosya = f"{bol}/{ad}.jpg"
        yeni.save(kok / dosya, quality=92)
        kutular = [(0, x1 * olcek, y1 * olcek, x2 * olcek, y2 * olcek)
                   for c, x1, y1, x2, y2 in yolo_kutular(etiket, W, H, siniflar={0})]
        coco.ekle(bol, dosya, *yeni.size, kutular)
    coco.yaz(kok)


def test_seti():
    """Jüri test seti: test videolarının tam kareleri, 1920x1080. Sınıflar: 0 direk, 1 izolator.
    etiketli_siniflar.json her karede hangi sınıfın tam etiketli olduğunu söyler."""
    kok = CIKIS / "test_seti"
    (kok / "goruntuler").mkdir(parents=True, exist_ok=True)
    (kok / "etiketler").mkdir(parents=True, exist_ok=True)
    (kok / "siniflar.txt").write_text("direk\nizolator\n", encoding="utf-8")
    merge = kaynak_kareler("MergeKabloDirek.v1i.yolov8")
    ins = kaynak_kareler("insulator.v1i.yolov8")
    etiketli = {}
    for ad in sorted(set(merge) | set(ins)):
        if bolme(ad) != "test":
            continue
        kaynak = merge.get(ad) or ins.get(ad)
        img = Image.open(kaynak[0]).convert("RGB")
        W, H = img.size
        satirlar, siniflar = [], []
        if ad in merge:
            siniflar.append("direk")
            satirlar += [(0, *k[1:]) for k in yolo_kutular(merge[ad][1], W, H, siniflar={0})]
        if ad in ins:
            Wi, Hi = Image.open(ins[ad][0]).size
            siniflar.append("izolator")
            sx, sy = W / Wi, H / Hi
            satirlar += [(1, x1 * sx, y1 * sy, x2 * sx, y2 * sy)
                         for c, x1, y1, x2, y2 in yolo_kutular(ins[ad][1], Wi, Hi, siniflar={0})]
        img = img.resize((KARE_W, KARE_H), Image.BILINEAR)
        sx, sy = KARE_W / W, KARE_H / H
        dosya = ad.lower()  # test seti dosya adı kuralı: küçük harf, rakam, tire, alt çizgi
        img.save(kok / "goruntuler" / f"{dosya}.jpg", quality=90)
        with open(kok / "etiketler" / f"{dosya}.txt", "w") as f:
            for c, x1, y1, x2, y2 in satirlar:
                x1, x2, y1, y2 = x1 * sx, x2 * sx, y1 * sy, y2 * sy
                f.write(f"{c} {(x1 + x2) / 2 / KARE_W:.6f} {(y1 + y2) / 2 / KARE_H:.6f} "
                        f"{(x2 - x1) / KARE_W:.6f} {(y2 - y1) / KARE_H:.6f}\n")
        etiketli[dosya] = siniflar
    (kok / "etiketli_siniflar.json").write_text(json.dumps(etiketli, ensure_ascii=False, indent=1), encoding="utf-8")
    sayim = defaultdict(int)
    for s in etiketli.values():
        for c in s:
            sayim[c] += 1
    print(f"  test_seti: {len(etiketli)} kare; sınıf etiketli kare sayısı: {dict(sayim)}")


if __name__ == "__main__":
    if CIKIS.exists():
        shutil.rmtree(CIKIS)
    print("direk seti"); direk_seti()
    print("izolator seti"); izolator_seti()
    print("test seti"); test_seti()
