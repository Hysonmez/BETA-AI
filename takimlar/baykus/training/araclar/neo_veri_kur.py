"""Kendi Neo kayıtlarımızdan eğitim/test setleri ve kes-yapıştır (sentetik) görüntüler kurar.

Girdi: araclar/neo_etiketle.py etiketleri (egitim/cikti/neo_etiket/*.json). Yalnız güvenilir etiketler
kullanılır: kaynağı hareketle doğrulanmış ("hareket+model" / "hareket"), Neo boyunda ve biçiminde
(genişlik 30–200 px, en/boy 1,1–3,0). Gözle denetimde (24.11.2026) bu süzgeçten geçen etiketler 133107
kaydında doğru, 132601 ve 133005'in başında yanlıştı (kamera oynuyor, el/çanta/saat) → kayıt ve kare
aralığı aşağıda elle seçildi.

Çıktı (COCO, sınıf "drone"):
  veri/kendi/neo_coco/egitim   gerçek kareler (her 2. kare)
  veri/kendi/neo_coco/test     ayrı kayıttan gerçek kareler (eğitimde YOK)
  veri/kendi/neo_sentetik/egitim  Neo kesitleri drone'suz arka planlara (AOT gökyüzü, ofis) farklı
                                  boylarda yapıştırılmış görüntüler (uzak drone benzetimi dahil)
"""

import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parents[1]
ETIKET = KOK / "egitim" / "cikti" / "neo_etiket"
# (kayıt, ilk kare, son kare, bölüm)
SECIM = [("neo_2026-11-24_133107", 0, 10**9, "egitim"), ("neo_2026-11-24_133005", 1340, 10**9, "test")]
ADIM = {"egitim": 2, "test": 1}


def uygun(v):
    x1, y1, x2, y2, kaynak = v
    w, h = x2 - x1, y2 - y1
    return kaynak != "model" and 30 <= w <= 200 and 15 <= h <= 130 and 1.1 <= w / max(h, 1) <= 3.0


def coco_yaz(kok: Path, ad: str, kayitlar):
    """kayitlar: [(dosya adı, en, boy, [kutu x1y1x2y2, ...])]"""
    imgs, anns = [], []
    for i, (dosya, en, boy, kutular) in enumerate(kayitlar, 1):
        imgs.append({"id": i, "file_name": dosya, "width": en, "height": boy})
        for x1, y1, x2, y2 in kutular:
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": 1, "bbox": [x1, y1, x2 - x1, y2 - y1],
                         "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
    (kok / "annotations").mkdir(parents=True, exist_ok=True)
    (kok / "annotations" / ad).write_text(json.dumps(
        {"images": imgs, "annotations": anns, "categories": [{"id": 1, "name": "drone"}]}))


def gercek_kareler():
    kesitler, bolum_kayit = [], {"egitim": [], "test": []}
    for kayit, ilk, son, bolum in SECIM:
        d = json.loads((ETIKET / f"{kayit}.json").read_text())
        etiket = {int(k): v for k, v in d["kareler"].items() if uygun(v) and ilk <= int(k) <= son}
        secilen = sorted(etiket)[:: ADIM[bolum]]
        hedef = set(secilen)
        kok = KOK / "veri" / "kendi" / "neo_coco" / bolum
        (kok / "images").mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(d["video"])
        n = -1
        while hedef:
            ok, img = cap.read()
            if not ok:
                break
            n += 1
            if n not in hedef:
                continue
            hedef.discard(n)
            x1, y1, x2, y2, _ = etiket[n]
            dosya = f"{kayit}_{n:05d}.jpg"
            cv2.imwrite(str(kok / "images" / dosya), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            bolum_kayit[bolum].append((dosya, img.shape[1], img.shape[0], [[x1, y1, x2, y2]]))
            if bolum == "egitim" and n % 6 == 0:
                kes = neo_kes(img, (x1, y1, x2, y2))
                if kes is not None:
                    kesitler.append(kes)
    for bolum, kayitlar in bolum_kayit.items():
        coco_yaz(KOK / "veri" / "kendi" / "neo_coco" / bolum, f"{bolum}.json", kayitlar)
        print(f"gerçek {bolum}: {len(kayitlar)} kare", flush=True)
    return kesitler


def neo_kes(img, kutu):
    """Kutunun çevresinden arka plan rengini kestirip Neo'yu maskeyle keser: (BGR, alfa) ya da None."""
    x1, y1, x2, y2 = (int(round(v)) for v in kutu)
    w, h = x2 - x1, y2 - y1
    px, py = int(0.3 * w), int(0.3 * h)
    X1, Y1, X2, Y2 = max(0, x1 - px), max(0, y1 - py), min(img.shape[1], x2 + px), min(img.shape[0], y2 + py)
    bolge = img[Y1:Y2, X1:X2].astype(np.int16)
    kenar = np.concatenate([bolge[0], bolge[-1], bolge[:, 0], bolge[:, -1]])
    zemin = np.median(kenar, axis=0)
    if kenar.std(axis=0).max() > 25:  # zemin düz değil (tavan değil) → temiz kesilemez
        return None
    fark = np.abs(bolge - zemin).max(axis=2).astype(np.uint8)
    maske = (fark > 28).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    maske = cv2.morphologyEx(cv2.morphologyEx(maske, cv2.MORPH_CLOSE, k, iterations=2), cv2.MORPH_OPEN, k)
    say, etiketler, ist, _ = cv2.connectedComponentsWithStats(maske)
    if say < 2:
        return None
    en_buyuk = 1 + int(np.argmax(ist[1:, cv2.CC_STAT_AREA]))
    x, y, ww, hh, alan = ist[en_buyuk]
    if alan < 0.3 * w * h or ww < 0.6 * w:
        return None
    m = (etiketler == en_buyuk).astype(np.uint8)[y:y + hh, x:x + ww]
    alfa = cv2.GaussianBlur(m.astype(np.float32), (3, 3), 0)
    return img[Y1 + y:Y1 + y + hh, X1 + x:X1 + x + ww].copy(), alfa


def yapistir(zemin, kesit, genislik, rnd):
    bgr, alfa = kesit
    olcek = genislik / bgr.shape[1]
    yeni = (max(3, int(bgr.shape[1] * olcek)), max(2, int(bgr.shape[0] * olcek)))
    bgr = cv2.resize(bgr, yeni, interpolation=cv2.INTER_AREA)
    alfa = cv2.resize(alfa, yeni, interpolation=cv2.INTER_AREA)[..., None]
    if rnd.random() < 0.5:
        bgr, alfa = bgr[:, ::-1], alfa[:, ::-1]
    # parlaklığı zemine yaklaştır (uzakta drone daha soluk/koyu görünür)
    bgr = np.clip(bgr.astype(np.float32) * rnd.uniform(0.6, 1.1), 0, 255)
    H, W = zemin.shape[:2]
    if yeni[0] >= W - 4 or yeni[1] >= H - 4:
        return None
    x, y = rnd.randint(2, W - yeni[0] - 2), rnd.randint(2, int(0.85 * H) - yeni[1])
    parca = zemin[y:y + yeni[1], x:x + yeni[0]].astype(np.float32)
    zemin[y:y + yeni[1], x:x + yeni[0]] = (alfa * bgr + (1 - alfa) * parca).astype(np.uint8)
    return [x, y, x + yeni[0], y + yeni[1]]


def sentetik(kesitler, rnd):
    kok = KOK / "veri" / "kendi" / "neo_sentetik" / "egitim"
    (kok / "images").mkdir(parents=True, exist_ok=True)
    zeminler = [(p, (8, 60)) for p in sorted((KOK / "veri" / "aot" / "egitim" / "goruntuler").glob("*.jpg"))]
    zeminler += [(p, (14, 140)) for p in sorted((KOK / "veri" / "ofis_neg" / "egitim" / "images").glob("*.jpg"))] * 2
    kayitlar = []
    for i, (yol, (gmin, gmax)) in enumerate(zeminler):
        z = cv2.imread(str(yol))
        if z is None:
            continue
        kutular = []
        for _ in range(rnd.choice([1, 1, 2])):
            # küçük boylar daha sık: uzak drone (20–30 m) benzetimi
            g = int(round(np.exp(rnd.uniform(np.log(gmin), np.log(gmax)))))
            k = yapistir(z, rnd.choice(kesitler), g, rnd)
            if k is not None:
                kutular.append(k)
        if not kutular:
            continue
        dosya = f"sentetik_{i:05d}.jpg"
        cv2.imwrite(str(kok / "images" / dosya), z, [cv2.IMWRITE_JPEG_QUALITY, 92])
        kayitlar.append((dosya, z.shape[1], z.shape[0], kutular))
    coco_yaz(kok, "train.json", kayitlar)
    print(f"sentetik: {len(kayitlar)} görüntü, {sum(len(k[3]) for k in kayitlar)} Neo", flush=True)


def main():
    rnd = random.Random(24)
    kesitler = gercek_kareler()
    print(f"temiz Neo kesiti: {len(kesitler)}", flush=True)
    if not kesitler:
        sys.exit("kesit yok")
    sentetik(kesitler, rnd)


if __name__ == "__main__":
    main()
