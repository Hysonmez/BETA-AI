"""Bulanıksız test havuzu, eğitim temizliği ve elle seçilen karelerin aktarımı."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import re
import shutil

import cv2

from open_images import kayitlar
from veri_genislet import isle, yazarlar
from veri_hazirla import Kopyalar, atif_yaz, oku, yollar, yaz as json_yaz


def ayir(manifest, havuz):
    sayi = Counter(y for r in manifest if r["split"] == "train" for y in yazarlar(r))
    resmi = [r for r in havuz if r["kaynak"] != "train"]
    ek = []
    for r in havuz:
        if r["kaynak"] == "train" and r["kutu"]:
            n = max(sayi[y] for y in yazarlar(r))
            if n <= 4:
                ek.append((n, r["ad"], r))
    return resmi + [r for _, _, r in sorted(ek)[:450]]


def temizle(manifest, ayrilan):
    korunan = ayrilan + [r for r in manifest if r["split"] in ("val", "test")]
    adlar = {r["ad"] for r in korunan}
    yasak = {y for r in korunan for y in yazarlar(r)}
    kopyalar = Kopyalar(korunan)

    def ortak(r):
        return r["ad"] in adlar or yasak & yazarlar(r) or kopyalar.var(r)

    yeni = [r for r in manifest if r["split"] != "train" or not ortak(r)]
    if any(ortak(r) for r in yeni if r["split"] == "train"):
        raise ValueError("Eğitimde ortak kimlik, yazar veya kopya kaldı")
    return yeni


def havuz(manifest, kaynak, dizin, cikti, tohum=67, yerel=False):
    cv2.setNumThreads(1)
    if cikti.exists() or dizin.exists() or cikti.resolve() == dizin.resolve():
        raise ValueError("Havuz ve çıktı için ayrı, yeni dizinler gerekli")
    liste = oku(manifest)
    adlar = {r["ad"] for r in liste}
    ust = {r["ad"]: r for b in ("validation", "test", "train")
           for r in kayitlar(kaynak, b, tohum, yerel) if b != "train" or r["ad"] in adlar}
    for r in liste:
        if not r.get("yazar"):
            r["yazar"] = ust.get(r["ad"], {}).get("yazar")
        r["yazar"] = sorted(yazarlar(r))

    val = [r for r in liste if r["split"] == "val"]
    yasak = {y for r in val for y in r["yazar"]}
    disla = {r["ad"] for r in val}
    gece = {r["ad"] for r in liste if r["split"] == "train" and r["isik"] and r["tam"] and not r["grup"]}
    aday = [r for r in ust.values() if r["kaynak"] != "train"]
    aday += [ust[a] for a in sorted(gece) if a in ust and ust[a]["kaynak"] == "train"]
    aday = [r for r in aday if r["tam"] and not r["grup"] and r["ad"] not in disla
            and not yasak & yazarlar(r)]

    cikti.mkdir(parents=True)
    dizin.mkdir(parents=True)
    for alt in ("goruntuler", "etiketler"):
        (dizin/alt).mkdir()
    kopyalar = Kopyalar(val)
    sonuc = []
    al = partial(isle, yalniz_gece=True, yerel=kaynak if yerel else None)
    with ThreadPoolExecutor(8) as isler:
        for i in range(0, len(aday), 128):
            parti = aday[i:i+128]
            for r, veri in zip(parti, isler.map(al, parti)):
                if not veri or not kopyalar.ekle(veri[0]):
                    continue
                bilgi, jpeg = veri
                jpg, txt = yollar(dizin, "", r["ad"])
                jpg.write_bytes(jpeg)
                txt.write_text("".join("%d %.8f %.8f %.8f %.8f\n" % tuple(k) for k in r["kutu"]))
                sonuc.append(dict(r, **bilgi))
    json_yaz(dizin/"kayit.json", sonuc)
    ayrilan = ayir(liste, sonuc)
    yeni = temizle(liste, ayrilan)
    json_yaz(dizin/"ayrilan.json", ayrilan)
    json_yaz(cikti/"manifest.json", yeni)
    print(f"Havuz {len(sonuc)}, ayrılan {len(ayrilan)}, çıkarılan {len(liste)-len(yeni)}")


def yaz(dizin, secim, takim, gizli_incelendi=False):
    test = takim/"test-seti"
    if test.exists() and any(test.iterdir()):
        raise ValueError("Test dizini boş değil")
    liste = oku(dizin/"ayrilan.json")
    kayit = {r["ad"]: r for r in liste}
    adlar = [s.strip() for s in secim.read_text().splitlines() if s.strip()]
    if len(kayit) != len(liste) or len(set(adlar)) != len(adlar):
        raise ValueError("Yinelenen kimlik")
    atif = []
    for ad in sorted(adlar):
        if ad not in kayit or Path(ad).name != ad:
            raise ValueError(f"Ayrılmamış kimlik {ad}")
        r = kayit[ad]
        if r["gizli"] and not gizli_incelendi:
            raise ValueError(f"{ad} için --gizli-incelendi gerekli")
        y, b, u, l = r["atif"]
        if not re.fullmatch(r"https?://creativecommons\.org/licenses/by/(?:[1-4]\.0|2\.5)/?", l):
            raise ValueError(f"{ad} lisansı CC-BY değil")
        if not y.strip() or not u.startswith(("http://", "https://")):
            raise ValueError(f"{ad} atfı eksik")
        jpg, txt = yollar(dizin, "", ad)
        im = cv2.imread(str(jpg))
        if im is None or max(im.shape[:2]) > 960 or not txt.is_file():
            raise ValueError(f"{ad} görüntü veya etiket hatası")
        degisim = (f"Saat yönünün tersine {r['aci']} derece, uzun kenar en çok 960 px, "
                   "JPEG, kutular YOLO biçiminde")
        atif.append((ad, y, b, u, l, degisim))

    for alt in ("goruntuler", "etiketler"):
        (test/alt).mkdir(parents=True)
    for ad in adlar:
        for ilk, son in zip(yollar(dizin, "", ad), yollar(test, "", ad)):
            shutil.copyfile(ilk, son)
    (takim/"docs").mkdir(exist_ok=True)
    atif_yaz(takim/"docs/atif.csv", atif)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    alt = p.add_subparsers(required=True)
    h = alt.add_parser("havuz", help="Adayları ayır, temiz manifesti yeni dizine yaz")
    h.add_argument("manifest", type=Path)
    h.add_argument("kaynak", type=Path)
    h.add_argument("dizin", type=Path, help="Yeni havuz dizini")
    h.add_argument("cikti", type=Path)
    h.add_argument("--tohum", type=int, default=67)
    h.add_argument("--yerel", action="store_true", help="Tablo ve görüntüleri kaynaktan oku")
    h.set_defaults(islem=havuz)
    y = alt.add_parser("yaz", help="İncelenen kimlikleri takım dizinine aktar")
    y.add_argument("dizin", type=Path, help="Havuz dizini")
    y.add_argument("secim", type=Path)
    y.add_argument("takim", type=Path)
    y.add_argument("--gizli-incelendi", action="store_true")
    y.set_defaults(islem=yaz)
    args = vars(p.parse_args())
    args.pop("islem")(**args)
