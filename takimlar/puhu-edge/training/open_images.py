"""Open Images V7 kaynakları ve doğrulanmış kutuların seçimi."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from http.client import IncompleteRead
import io
import json
import random
import re
import time
import urllib.request
from urllib.parse import urlsplit

import requests

KOK = "https://storage.googleapis.com/openimages/"
ADLAR = "v7/oidv7-class-descriptions.csv"
KUTULU = "v7/oidv7-class-descriptions-boxable.csv"
AGAC = "2018_04/bbox_labels_600_hierarchy.json"
INSAN = {"Person", "Man", "Woman"}
ARAC = set("Car Taxi Limousine Van Truck Bus Motorcycle Bicycle Ambulance".split())
OZEL = {"Human face", "Human head", "Vehicle registration plate"}
GECE = {"Night", "Darkness", "Evening", "Dusk", "Midnight", "Dawn", "Sunrise",
        "Sunset", "Moonlight", "Nightclub", "Nightlight", "Street light", "Christmas lights",
        "Neon sign", "Fireworks", "Rock concert", "Concert", "Silhouette", "Landscape lighting"}
COCUK = re.compile(r"\b(boys?|girls?|child(?:ren|birth)?|baby|toddler|infant|newborn|youth|"
                   r"adolescent|teen(?:ager|age)?|preteen|juvenile|kindergarten|preschool|"
                   r"school uniform|sweet sixteen|pageboy|high school|kids?|quinceañera|first communion|prom|scout)\b", re.I)
LISANS = "https://creativecommons.org/licenses/by/2.0/"


def adresler(b):
    ek = "val" if b == "validation" else b
    kutu = "v6/oidv6-train-annotations-bbox.csv" if b == "train" else f"v5/{b}-annotations-bbox.csv"
    return [kutu, *[f"v7/oidv7-{ek}-annotations-{tur}-imagelabels.csv"
                    for tur in ("human", "machine")]]


def ustveri(b):
    ek = "-boxable" if b == "train" else ""
    return f"2018_04/{b}/{b}-images{ek}-with-rotation.csv"


def indir(kaynak, dosyalar):
    kaynak.mkdir(parents=True, exist_ok=True)

    def al(ad):
        yol = kaynak / ad
        if yol.exists():
            return
        yol.parent.mkdir(exist_ok=True, parents=True)
        parca = yol.with_suffix(".parca")
        for i in range(5):
            n = parca.stat().st_size if parca.exists() else 0
            try:
                with requests.get(KOK+ad, headers={"Range": f"bytes={n}-", "Accept-Encoding": "identity"},
                                  stream=True, timeout=(10, 90)) as r:
                    if r.status_code == 416:
                        parca.unlink(missing_ok=True)
                        continue
                    r.raise_for_status()
                    if r.status_code == 206:
                        aralik, boy = r.headers["Content-Range"].split("/")
                        if not aralik.startswith(f"bytes {n}-"):
                            raise ValueError("İndirme aralığı tutarsız")
                    else:
                        n, boy = 0, r.headers["Content-Length"]
                    with parca.open("ab" if n else "wb") as f:
                        for veri in r.iter_content(2**20):
                            f.write(veri)
                            if f.tell() >= 2**28 and f.tell()//2**20 % 256 == 0:
                                print(f"{ad} {f.tell()//2**20} MiB", flush=True)
                    if parca.stat().st_size == int(boy):
                        parca.replace(yol)
                        print(f"İndirildi {ad}", flush=True)
                        return
            except requests.RequestException:
                time.sleep(2**i)
        raise IOError(f"İndirme tamamlanamadı {ad}")

    with ThreadPoolExecutor(4) as havuz:
        list(havuz.map(al, dosyalar))


def sozluk(kaynak):
    def adlar(ad):
        with (kaynak / ad).open(encoding="utf-8-sig", newline="") as f:
            return {r["LabelName"].encode(): r["DisplayName"] for r in csv.DictReader(f)}

    isim, kutulu = adlar(ADLAR), adlar(KUTULU)
    if not (INSAN | ARAC | OZEL) <= set(kutulu.values()) or any(
            isim.get(k) != v for k, v in kutulu.items()):
        raise ValueError("Sınıf sözlüğü tutarsız")
    ust = defaultdict(set)

    def gez(dugum, yol):
        ad = isim.get(dugum["LabelName"].encode())
        if ad:
            ust[ad].update(yol)
        for alt in dugum.get("Subcategory", []):
            gez(alt, yol | {ad} if ad else yol)

    gez(json.loads((kaynak / AGAC).read_text()), set())
    if not all("Person" in ust[c] for c in INSAN-{"Person"}) or not all(
            "Vehicle" in ust[c] for c in ARAC):
        raise ValueError("Sınıf ağacı eksik")
    return isim, ust


def tara(ac, bolum, isim, ust):
    kutu, insan, makine = adresler(bolum)
    cocuk = {k for k, ad in isim.items() if COCUK.search(ad)}
    gece = {k for k, ad in isim.items() if ad in GECE}
    hedef = INSAN | ARAC
    ilgili = hedef.union(*(ust[c] for c in hedef))
    etiket = {k: ad for k, ad in isim.items() if ad in ilgili}
    kutulu = {k for k, ad in isim.items() if ad in hedef | OZEL}
    ham, red, secili = defaultdict(list), set(), set()
    # Bu üç dosyanın kimlik, sayı ve bayrak alanlarında kaçışlı metin yoktur.
    with ac(kutu) as f:
        if not next(f).startswith(b"ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,IsGroupOf,IsDepiction"):
            raise ValueError("Kutu sütunları değişmiş")
        for satir in f:
            ad, _, kod, veri = satir.split(b",", 3)
            if kod in cocuk:
                red.add(ad)
            elif kod in kutulu:
                if isim[kod] in hedef:
                    secili.add(ad)
                ham[ad].append((isim[kod], veri))
    poz, neg, karanlik = defaultdict(set), defaultdict(set), set()
    for dosya in (insan, makine):
        print(f"Taranıyor {dosya}", flush=True)
        with ac(dosya) as f:
            if next(f).strip() != b"ImageID,Source,LabelName,Confidence":
                raise ValueError("Etiket sütunları değişmiş")
            for i, satir in enumerate(f):
                if i and i % 20000000 == 0:
                    print(f"{dosya} {i} satır", flush=True)
                ad, _, kod, guven = satir.split(b",")
                # Resmî ölçüm bölümlerinde iki grubu da olumsuz doğrulanmış
                # zor negatifleri de bul. Makine tablosunda aynı dışlamayı uygula.
                if ad not in secili and (bolum == "train" or dosya == makine):
                    continue
                if kod in cocuk and (dosya == makine or float(guven) > 0):
                    red.add(ad)
                if kod in gece and float(guven) > 0:
                    karanlik.add(ad)
                if dosya == insan and kod in etiket:
                    if float(guven) == 1:
                        poz[ad].add(etiket[kod])
                    elif float(guven) == 0:
                        neg[ad].add(etiket[kod])
        if dosya == insan and bolum != "train":
            secili.update(ad for ad, sinif in neg.items()
                          if "Person" in sinif and sinif & {"Vehicle", "Land vehicle"})
    return {ad.decode(): (ham[ad], poz.get(ad, set()), neg.get(ad, set()), ad in karanlik)
            for ad in secili-red}


def ayni(a, b):
    x, y, w, h = a
    u, v, s, t = b
    ortak = max(0, min(w, s, (w+s)/2-abs(x-u))) * max(0, min(h, t, (h+t)/2-abs(y-v)))
    return ortak >= .8*(w*h+s*t-ortak)


def don(k, aci):
    x, y, w, h = k
    for _ in range(aci//90):
        x, y, w, h = y, 1-x, h, w
    return x, y, w, h


def kutular(veri, ust, aci):
    ham, poz, neg, gece = veri
    normal, grup, gizli = [], [], []
    for ad, alan in ham:
        guven, l, r, t, b, _, _, toplu, tasvir = map(float, alan.split(b",", 9)[:9])
        if not (0 <= l < r <= 1 and 0 <= t < b <= 1):
            return
        k = don(((l+r)/2, (t+b)/2, r-l, b-t), aci)
        if ad in OZEL:
            gizli.append(k)
            continue
        if guven != 1 or toplu not in (0, 1) or tasvir not in (0, 1):
            return
        if tasvir:
            if toplu:
                return
            continue
        if neg & (ust[ad] | {ad}):
            return
        (grup if toplu else normal).append((ad, k))
    if not normal and any(ad not in OZEL for ad, _ in ham):
        return
    normal = [(ad, k) for ad, k in normal
              if not any(ad in ust[alt] and ayni(k, diger) for alt, diger in normal)]
    turler = {ad for ad, _ in normal+grup}
    # Alt sınıfın varlığı üst sınıfı doğrular. Yokluk ters yönde yayılır.
    kapsanan = turler.union(*(ust[c] for c in turler))
    if (poz & (INSAN | ARAC)) - kapsanan:
        return

    def dogrul(sinif):
        var = sinif & turler
        if var:
            return all((ust[c] | {c}) & poz & sinif for c in var)
        return all((ust[c] | {c}) & neg for c in sinif)

    tam = dogrul(INSAN) and dogrul(ARAC)
    sonuc = []
    for ad, k in normal:
        satir = (int(ad in ARAC), *k)
        if satir not in sonuc:
            sonuc.append(satir)
    return dict(kutu=sonuc, grup=[(int(ad in ARAC), *k) for ad, k in grup],
                gizli=gizli, tam=tam, gece=gece, aci=aci)


def bilgi(r):
    yazar = r["Author"].strip()
    url, lisans = r["OriginalLandingURL"].strip(), r["License"].strip()
    if (lisans not in (LISANS, LISANS.replace("https:", "http:")) or
            yazar.casefold() in ("", "nan", "null") or not re.match(r"^https?://[^/\s]+/", url)):
        return
    aci = r["Rotation"].strip().lower()
    try:
        aci = float(aci) if aci not in ("", "nan") else 0
    except ValueError:
        return
    if aci not in (0, 90, 180, 270):
        return
    profil = urlsplit(r.get("AuthorProfileURL", "")).path.rstrip("/")
    kimlik = {yazar.casefold(), profil.split("/")[-1].casefold()}
    hesap = re.search(r"/photos/([^/]+)/", url)
    if hesap:
        kimlik.add(hesap[1].casefold())
    iz = sorted(hashlib.sha256(s.encode()).hexdigest() for s in kimlik if s)
    return int(aci), iz, (yazar, r.get("Title", ""), url, lisans)


def liste(satirlar, dizin, ust, bolum, tohum):
    uret = random.Random(tohum)
    havuz, oncelik, n = [], [], 0
    for i, r in enumerate(satirlar):
        if i and i % 250000 == 0:
            print(f"{bolum} üstveri {i} satır", flush=True)
        ad = r["ImageID"]
        if ad not in dizin or not re.fullmatch("[a-f0-9]{16}", ad):
            continue
        meta = bilgi(r)
        if not meta:
            continue
        aci, iz, atif = meta
        k = kutular(dizin[ad], ust, aci)
        if not k or (not k["tam"] and not k["gece"]):
            continue
        if bolum != "train" and (not k["tam"] or k["grup"]):
            continue
        k.update(ad=ad, kaynak=bolum, yazar=iz, atif=atif)
        if k["gece"]:
            oncelik.append(k)
        else:
            # Etiketsiz normal adayların belleğini sınırlı tut.
            n += 1
            if len(havuz) < 40000:
                havuz.append(k)
            else:
                i = uret.randrange(n)
                if i < len(havuz):
                    havuz[i] = k
    uret.shuffle(havuz)
    uret.shuffle(oncelik)
    print(f"{bolum} ışık etiketli {len(oncelik)}, diğer {n}", flush=True)
    if bolum != "train":
        return oncelik+havuz
    # Gece etiketli karelerin çoğu yalnız insan içerir. Araçlı en çok 6000 kareyi öne al.
    tum = oncelik+havuz
    arac = [r for r in tum if any(k[0] == 1 for k in r["kutu"])][:6000]
    once = {r["ad"] for r in arac}
    print(f"train araç öncelikli {len(arac)}", flush=True)
    return arac+[r for r in tum if r["ad"] not in once]


def kayitlar(kaynak, bolum, tohum, yerel=False):
    if not yerel:
        indir(kaynak, [ADLAR, KUTULU, AGAC, *adresler(bolum)])
    isim, ust = sozluk(kaynak)
    dizin = tara(lambda ad: (kaynak / ad).open("rb"), bolum, isim, ust)
    ad = ustveri(bolum)
    if yerel:
        with (kaynak / ad).open(encoding="utf8", newline="") as f:
            return liste(csv.DictReader(f), dizin, ust, bolum, tohum)
    # Serbest metinli tam üstveri tablosunu diske kaydetme.
    for i in range(4):
        try:
            with urllib.request.urlopen(KOK+ad, timeout=90) as yanit:
                with io.TextIOWrapper(yanit, encoding="utf8", newline="") as f:
                    sonuc = liste(csv.DictReader(f), dizin, ust, bolum, tohum)
                    if yanit.length in (None, 0):
                        return sonuc
        except (OSError, IncompleteRead):
            time.sleep(2**i)
    raise IOError(f"Üstveri tamamlanamadı {ad}")
