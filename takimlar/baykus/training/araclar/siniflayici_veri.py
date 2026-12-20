"""İkinci aşama sınıflandırıcı için kırpma veri seti: drone / kuş / diğer (29.11.2026, aday).

Tespit modelinin adayını (kutu) çevresiyle birlikte kare kırpar ve 48×48'e indirir; sınıflandırıcı kuşu ve arka
planı drone'dan ayırmayı öğrenir. Kırpma kuralı kartta da aynı olmalı: kare kenarı = BAGLAM × max(w, h), en az
EN_AZ piksel, merkez kutunun merkezi, görüntü dışı 114 gri ile doldurulur.

SIZINTI KURALI: yalnız eğitim bölümleri. Ölçüm verileri (jüri test seti teslim/test-seti, kendi kuş videoları
veri/kendi/kuslar, AOT test bölümü veri/aot/test, tüm *_val / *_test bölümleri) GİRMEZ.

Kaynaklar:
  drone: DUT det_train (temiz), Halmstad train (temiz), Anti-UAV300 train (yarı), kendi Neo eğitim kaydı
  kuş:   Halmstad train bölümündeki V_BIRD videoları (internet kaynaklılar hariç), AOT eğitim bölümü Bird
  diğer: Halmstad train V_AIRPLANE / V_HELICOPTER, AOT eğitim Airplane / Helicopter,
         + (madenci_ekle) tespit modelinin eğitim tarafı negatiflerinde (AOT eğitim, araç negatif, ofis boş)
           verdiği yanlış alarm kutuları

Çıktı: veri/siniflayici/{egitim,dogrulama}/<sinif>/*.png ve etiketler.csv. Doğrulama kaynak videolarına göre ayrılır.
Kullanım: .venv/bin/python araclar/siniflayici_veri.py [--madenci]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "araclar"))
BOYUT = 48
BAGLAM = 2.5
EN_AZ = 24
SINIFLAR = ["drone", "kus", "diger"]
CIKTI = KOK / "veri" / "siniflayici"


def kirp(img: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    """Kartla aynı kural (rust/calistir/src/ikinci_asama.rs ile eşleşmeli)."""
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    k = max(EN_AZ, BAGLAM * max(x2 - x1, y2 - y1))
    a = int(round(cx - k / 2))
    b = int(round(cy - k / 2))
    k = int(round(k))
    h, w = img.shape[:2]
    tuval = np.full((k, k, 3), 114, np.uint8)
    xa, ya, xb, yb = max(a, 0), max(b, 0), min(a + k, w), min(b + k, h)
    if xb > xa and yb > ya:
        tuval[ya - b:yb - b, xa - a:xb - a] = img[ya:yb, xa:xb]
    return cv2.resize(tuval, (BOYUT, BOYUT), interpolation=cv2.INTER_AREA)


class Yazici:
    def __init__(self):
        self.say = Counter()
        self.satirlar = []

    def yaz(self, bolum: str, sinif: str, kirpma: np.ndarray, kaynak: str):
        d = CIKTI / bolum / sinif
        d.mkdir(parents=True, exist_ok=True)
        ad = f"{sinif}_{self.say[(bolum, sinif)]:06d}.png"
        cv2.imwrite(str(d / ad), kirpma)
        self.say[(bolum, sinif)] += 1
        self.satirlar.append({"bolum": bolum, "sinif": sinif, "dosya": f"{bolum}/{sinif}/{ad}", "kaynak": kaynak})


def bolum_sec(anahtar: str, oran: float = 0.12) -> str:
    """Kaynak (video/dizi) bazında belirlenimci bölme."""
    return "dogrulama" if (hash_ := sum(map(ord, anahtar)) * 2654435761 % 1000) < oran * 1000 else "egitim"


def coco_drone(y: Yazici, kok: Path, js: str, klasor: str, en_cok: int, rng: random.Random, ad: str):
    d = json.load(open(kok / "annotations" / js))
    yol = {i["id"]: i["file_name"] for i in d["images"]}
    anns = [a for a in d["annotations"] if a["bbox"][2] >= 2 and a["bbox"][3] >= 2]
    rng.shuffle(anns)
    for a in anns[:en_cok]:
        f = yol[a["image_id"]]
        img = cv2.imread(str(kok / klasor / f))
        if img is None:
            continue
        x, yy, w, h = a["bbox"]
        # kaynak: video/dizi adı (klasör) ya da dosya adı öneki
        kaynak = f"{ad}:{f.split('/')[0] if '/' in f else f.rsplit('_', 1)[0]}"
        y.yaz(bolum_sec(kaynak), "drone", kirp(img, x, yy, x + w, yy + h), kaynak)


def halmstad_diger(y: Yazici, rng: random.Random, kus_en_cok: int, diger_en_cok: int):
    from halmstad_coco import etiketleri_oku
    veri = KOK / "veri" / "halmstad"
    vklasor = next(veri.glob("*/Data/Video_V"))
    egitim_img = KOK / "veri" / "halmstad_coco" / "train" / "images"
    internet = set((KOK / "veri" / "halmstad_coco" / "internet_kaynakli_videolar.txt").read_text().split())
    adaylar = defaultdict(list)  # sınıf → (video, kare dosyası, kutu)
    for vd in sorted(egitim_img.iterdir()):
        tur = vd.name.split("_")[1]
        if tur not in ("BIRD", "AIRPLANE", "HELICOPTER") or vd.name in internet:
            continue
        etiket = etiketleri_oku(vklasor / f"{vd.name}_LABELS.mat")
        for f in sorted(vd.glob("*.jpg")):
            i = int(f.stem)
            if i >= len(etiket):
                continue
            for x, yy, w, h in etiket[i].get(tur, []):
                if w >= 2 and h >= 2:
                    adaylar["kus" if tur == "BIRD" else "diger"].append((vd.name, f, (x, yy, x + w, yy + h)))
    for sinif, en_cok in (("kus", kus_en_cok), ("diger", diger_en_cok)):
        liste = adaylar[sinif]
        rng.shuffle(liste)
        for video, f, k in liste[:en_cok]:
            img = cv2.imread(str(f))
            y.yaz(bolum_sec("halmstad:" + video), sinif, kirp(img, *k), "halmstad:" + video)
        print(f"halmstad {sinif}: {min(len(liste), en_cok)}/{len(liste)}", flush=True)


def aot_egitim(y: Yazici):
    kok = KOK / "veri" / "aot" / "egitim"
    for r in csv.DictReader(open(kok / "parcalar.csv")):
        img = cv2.imread(str(kok / "goruntuler" / r["dosya"]))
        if img is None:
            continue
        sinif = "kus" if r["sinif"] == "Bird" else "diger"
        k = [float(r[a]) for a in ("x1", "y1", "x2", "y2")]
        y.yaz(bolum_sec("aot:" + r["flight_id"]), sinif, kirp(img, *k), "aot:" + r["flight_id"])


def madenci(y: Yazici, model_adi: str, esik: float, en_cok_kaynak: int):
    """Tespit modelinin drone'suz EĞİTİM tarafı görüntülerindeki yanlış alarmları 'diger' olarak ekler (CPU)."""
    import torch
    from ekran_dene import model_yukle
    from yolox.data import ValTransform
    from yolox.utils import postprocess
    m = model_yukle(model_adi, torch.device("cpu"))
    tf = ValTransform(legacy=False)
    kaynaklar = [("aot_egitim", sorted((KOK / "veri/aot/egitim/goruntuler").glob("*.jpg"))),
                 ("arac_negatif", sorted((KOK / "veri/kendi/arac_negatif/goruntuler").glob("*.jpg"))),
                 ("ofis_neg", sorted((KOK / "veri/ofis_neg/egitim/images").rglob("*.jpg")))]
    aot_kutu = defaultdict(list)
    for r in csv.DictReader(open(KOK / "veri/aot/egitim/parcalar.csv")):
        aot_kutu[r["dosya"]].append([float(r[a]) for a in ("x1", "y1", "x2", "y2")])
    torch.set_num_threads(4)  # QAT eğitimi GPU'da; veri yükleyicisine işlemci bırak
    for ad, dosyalar in kaynaklar:
        n = 0
        with torch.no_grad():
            for f in dosyalar[:en_cok_kaynak]:
                img = cv2.imread(str(f))
                if img is None:
                    continue
                x, _ = tf(img, None, (640, 640))
                out = postprocess(m(torch.from_numpy(x)[None].float()), 1, esik, 0.65)[0]
                if out is None:
                    continue
                r = min(640 / img.shape[0], 640 / img.shape[1])
                for o in out.numpy():
                    k = (o[:4] / r).tolist()
                    # AOT'ta gerçek kuş/uçak üstündeki tespitler zaten sınıflı kırpma olarak var: atla
                    if ad == "aot_egitim" and any(not (k[2] < g[0] - 8 or k[0] > g[2] + 8 or k[3] < g[1] - 8 or k[1] > g[3] + 8)
                                                  for g in aot_kutu[f.name]):
                        continue
                    kaynak = f"madenci_{ad}:{f.parent.name}"
                    y.yaz(bolum_sec(kaynak + f.stem[:6]), "diger", kirp(img, *k), kaynak)
                    n += 1
        print(f"madenci {ad}: {n} yanlış alarm kırpması", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--madenci", action="store_true", help="tespit modeli yanlış alarmlarını da ekle (CPU, yavaş)")
    ap.add_argument("--model", default="s_lite_v1")
    a = ap.parse_args()
    rng = random.Random(29112026)
    y = Yazici()
    if CIKTI.exists():
        import shutil
        shutil.rmtree(CIKTI)
    V = KOK / "veri"
    coco_drone(y, V / "dut/det_train/train", "train_temiz.json", "img", 2500, rng, "dut")
    coco_drone(y, V / "halmstad_coco/train", "train_temiz.json", "images", 1500, rng, "halmstad")
    coco_drone(y, V / "antiuav300_coco/train", "train_yari.json", "images", 2500, rng, "antiuav")
    coco_drone(y, V / "kendi/neo_coco/egitim", "egitim.json", "images", 500, rng, "neo")
    print("drone:", sum(v for (b, s), v in y.say.items() if s == "drone"), flush=True)
    halmstad_diger(y, rng, 2500, 2500)
    aot_egitim(y)
    if a.madenci:
        madenci(y, a.model, 0.1, 1500)
    with open(CIKTI / "etiketler.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["bolum", "sinif", "dosya", "kaynak"])
        w.writeheader()
        w.writerows(y.satirlar)
    print(json.dumps({f"{b}/{s}": v for (b, s), v in sorted(y.say.items())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
