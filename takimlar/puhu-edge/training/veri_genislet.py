"""Open Images eğitim bölümünden gece karelerini ve iki sınıfı doğrulanmış gündüz karelerini ekler."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

import cv2
import numpy as np

from open_images import kayitlar
from veri_hazirla import Kopyalar, oku, ozet, parlaklik, phash, piksel, yaz, yollar


def yazarlar(r):
    yazar = r.get("yazar")
    if not isinstance(yazar, list) or not yazar or not all(isinstance(y, str) and y.strip() for y in yazar):
        raise ValueError(f"{r['ad']} için yazar eksik")
    return set(yazar)


def isle(r, yalniz_gece=False, yerel=None):
    try:
        veri = piksel(r, yerel) if yerel else piksel(r)
    except IOError:
        return None
    kip = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    im = cv2.imdecode(np.frombuffer(veri, np.uint8), kip) if veri else None
    if im is None or min(im.shape[:2]) < 200:
        return None
    im = np.ascontiguousarray(np.rot90(im, r["aci"]//90))
    ort, karanlik = parlaklik(im)
    if (yalniz_gece or not r["tam"]) and not karanlik:
        return None
    iz = phash(im)
    s = 960/max(im.shape[:2])
    if s < 1:
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    tamam, jpg = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92 if yalniz_gece else 88])
    if not tamam:
        return None
    bilgi = dict(isik=int(karanlik), parlaklik=ort, iz=iz, son_iz=iz,
                 kaynak_sha256=hashlib.sha256(veri).hexdigest(), sha256=hashlib.sha256(jpg).hexdigest())
    return bilgi, jpg.tobytes()


def adaylar(liste, var, yasak):
    gece, gun = [], []
    for r in liste:
        if r["ad"] in var or yasak & yazarlar(r) or not r["kutu"]:
            continue
        if r["gece"]:
            gece.append(r)
        elif r["tam"]:
            gun.append(r)
    gun.sort(key=lambda r: (not any(k[0] == 1 for k in r["kutu"]), r["ad"]))
    return gece, gun


def genislet(kok, kaynak, hedef, manifest=None, tohum=67, isci=32, ayrilan=None):
    cv2.setNumThreads(1)
    kaynak.mkdir(parents=True, exist_ok=True)
    yol = kok/"manifest.json"
    mevcut = oku(yol)
    tum = oku(manifest) + mevcut if manifest else mevcut
    aday = oku(ayrilan) if ayrilan else []
    if not aday and not any(r["split"] == "test" for r in tum):
        raise ValueError("Manifestte test bölümü yok. --ayrilan ayrilan.json gerekli")
    korunan = [r for r in tum if r["split"] in ("val", "test")] + aday
    yasak = {y for r in korunan for y in yazarlar(r)}

    def denetle(liste):
        for r in liste:
            if r["split"] == "train" and yasak & yazarlar(r):
                raise ValueError(f"{r['ad']} eğitim ve doğrulama/test ile ortak yazar içeriyor")

    denetle(mevcut)
    kopyalar = Kopyalar(tum+aday)
    var = {r["ad"] for r in tum+aday}
    diger = {y for r in tum if r["split"] not in ("train", "val", "test") for y in yazarlar(r)}
    gece, gun = adaylar(kayitlar(kaynak, "train", tohum), var, yasak | diger)
    print(f"Aday gece {len(gece)}, gündüz {len(gun)}", flush=True)
    yeni = []

    def tara(liste, sinir):
        ilk = len(yeni)
        with ThreadPoolExecutor(isci) as havuz:
            for i in range(0, len(liste), 256):
                parti = liste[i:i+256]
                for r, sonuc in zip(parti, havuz.map(isle, parti)):
                    if not sonuc or not kopyalar.ekle(sonuc[0]):
                        continue
                    bilgi, veri = sonuc
                    jpg, txt = yollar(kok, "train", r["ad"])
                    jpg.write_bytes(veri)
                    txt.write_text("".join("%d %.8f %.8f %.8f %.8f\n" % tuple(k) for k in r["kutu"]))
                    satir = {k: r[k] for k in ("ad", "tam", "grup", "kaynak", "aci", "yazar")}
                    yeni.append(dict(satir, split="train", sinif=sorted({k[0] for k in r["kutu"]}),
                                     etiket_sha256=ozet(txt), **bilgi))
                if len(yeni)-ilk >= sinir:
                    break

    tara(gece, hedef)
    # Gece hedefi dolsa bile en az 4000 gündüz karesi ara.
    tara(gun, max(4000, hedef-len(yeni)))
    denetle(mevcut+yeni)
    yaz(yol, mevcut+yeni)
    print(f"Eklenen {len(yeni)}, karanlık {sum(r['isik'] for r in yeni)}, araçlı {sum(1 in r['sinif'] for r in yeni)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kok", type=Path, help="Hazır veri dizini")
    p.add_argument("kaynak", type=Path, help="Open Images üstveri dizini")
    p.add_argument("hedef", type=int, help="Eklenecek yaklaşık kare sayısı")
    p.add_argument("--manifest", type=Path, help="Test adaylarını da içeren asıl manifest.json")
    p.add_argument("--ayrilan", type=Path, help="Test bölümü yoksa zorunlu aday listesi")
    p.add_argument("--tohum", type=int, default=67)
    p.add_argument("--isci", type=int, default=32)
    genislet(**vars(p.parse_args()))
