"""RTK ve 'Cracks and Potholes in Road Images' (DNIT) setlerini tarayıcıdan indirilmiş
zip dosyalarının içinden (diske açmadan) okuyup çıktı veri setine yazar.

Kullanım: python mendeley_yaz.py <RTK.zip> <t576ydh9v8-4.zip> <cikti>

Zip yapıları (8 Aralık 2026'da kontrol edildi):
  RTK.zip: RTK/image/<no>.png (RGB 352x288), RTK/label/<no>.png (L, 0-12),
           RTK/codes.txt, RTK/trainpaths.txt, RTK/valpaths.txt ("image/<no>.png")
  t576ydh9v8-4.zip: Dataset/Cracks-and-Potholes-in-Road-Images.zip içinde
           v1/<kök>/<kök>_{RAW.jpg,LANE.png,CRACK.png,POTHOLE.png} (maskeler 0/255)
"""
import io
import json
import os
import random
import sys
import zipfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import kayit_ekle, yaz  # noqa: E402
from siniflar import DNIT_BIT, DNIT_LUT, RTK_ADLAR, RTK_LUT  # noqa: E402

RTK_ZIP, DNIT_ZIP, CIKTI = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(f"{CIKTI}/meta", exist_ok=True)
DNIT_CUKURSUZ_ORAN = 0.15  # çukursuz karelerin yalnızca bu kadarı alınır
# Doğrulama ayrımı RTK için kare bloklarına, DNIT için yol kesitlerine dayanır.
_BOL = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rtk_dnit_val.json")))
VAL = set(_BOL["val"])
TAMPON = set(_BOL.get("cikarilan_tampon", []))  # val kesitinden olup train'e düşen, çıkarılan kareler


def rtk():
    kayit_yolu = f"{CIKTI}/meta/kayitlar_rtk.jsonl"
    z = zipfile.ZipFile(RTK_ZIP)
    codes = [line.split(",")[1].strip() for line in z.read("RTK/codes.txt").decode().splitlines()[1:] if line.strip()]
    if codes != RTK_ADLAR:
        raise SystemExit(f"RTK codes.txt beklenenden farklı: {codes}")
    goruntuler = sorted(a for a in z.namelist() if a.startswith("RTK/image/") and a.endswith(".png"))
    n = 0
    for ga in goruntuler:
        ad = os.path.basename(ga)
        la = "RTK/label/" + ad
        cikti_ad = "rtk_" + ad[:-4]
        bolum = "val" if cikti_ad in VAL else "train"
        if os.path.exists(f"{CIKTI}/masks/{bolum}/{cikti_ad}.png"):
            continue
        rgb = np.array(Image.open(io.BytesIO(z.read(ga))).convert("RGB"))
        lbl = np.array(Image.open(io.BytesIO(z.read(la))))
        if lbl.ndim != 2 or lbl.max() >= len(RTK_ADLAR) or lbl.shape != rgb.shape[:2]:
            raise ValueError(f"RTK beklenmeyen etiket: {la} {lbl.shape} {lbl.max()}")
        k = yaz(CIKTI, bolum, cikti_ad, rgb, RTK_LUT[lbl], None, kaynak_maske=lbl.astype(np.uint8))
        k.update({"kaynak": "RTK", "lisans": "CC BY 4.0", "etiket_turu": "HUMAN_ANNOTATED"})
        kayit_ekle(kayit_yolu, k)
        n += 1
    print("RTK yazılan:", n, "toplam görüntü:", len(goruntuler))


def dnit():
    """Kaynak maske bitleri: 1 LANE, 2 CRACK, 4 POTHOLE. Hedef: çukur 4, şerit 0, kalan 255."""
    kayit_yolu = f"{CIKTI}/meta/kayitlar_dnit.jsonl"
    dis = zipfile.ZipFile(DNIT_ZIP)
    ic = [a for a in dis.namelist() if a.lower().endswith(".zip")]
    if len(ic) != 1:
        raise SystemExit(f"DNIT zip içinde tek zip bekleniyordu: {ic}")
    z = zipfile.ZipFile(io.BytesIO(dis.read(ic[0])))
    adlar = set(z.namelist())
    raw = sorted(a[: -len("_RAW.jpg")] for a in adlar if a.endswith("_RAW.jpg"))
    rnd = random.Random(0)
    n = atlanan = eksik = 0
    for kok in raw:
        yollar = {s: f"{kok}_{s}.png" for s in DNIT_BIT}
        if not all(p in adlar for p in yollar.values()):
            eksik += 1
            continue
        maskeler = {s: np.array(Image.open(io.BytesIO(z.read(p))).convert("L")) > 127 for s, p in yollar.items()}
        # örnekleme kararı dosya varlığından bağımsız olsun diye her karede rastgele sayı çekilir
        sans = rnd.random()
        if maskeler["POTHOLE"].sum() == 0 and sans > DNIT_CUKURSUZ_ORAN:
            atlanan += 1
            continue
        temel = os.path.basename(kok)
        grup = "_".join(temel.split("_")[1:4])  # gerçek yol kesiti, ör. RS_290_290RS294095
        cikti_ad = "dnit_" + temel
        bolum = "val" if cikti_ad in VAL else "train"
        if cikti_ad in TAMPON or os.path.exists(f"{CIKTI}/masks/{bolum}/{cikti_ad}.png"):
            continue
        rgb = np.array(Image.open(io.BytesIO(z.read(kok + "_RAW.jpg"))).convert("RGB"))
        bit = np.zeros(rgb.shape[:2], np.uint8)
        for s, m in maskeler.items():
            if m.shape != bit.shape:
                raise ValueError(f"DNIT maske boyutu farklı: {kok} {s}")
            bit[m] |= DNIT_BIT[s]
        k = yaz(CIKTI, bolum, cikti_ad, rgb, DNIT_LUT[bit], None, kaynak_maske=bit)
        k.update({"kaynak": "DNIT_CracksPotholes", "lisans": "CC BY 4.0",
                  "etiket_turu": "HUMAN_ANNOTATED", "yol_kesiti": grup})
        kayit_ekle(kayit_yolu, k)
        n += 1
    print("DNIT yazılan:", n, "çukursuz atlanan:", atlanan, "eksik maske:", eksik, "toplam:", len(raw))


if __name__ == "__main__":
    hangi = sys.argv[4:] or ["rtk", "dnit"]
    if "rtk" in hangi:
        rtk()
    if "dnit" in hangi:
        dnit()
