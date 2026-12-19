"""Open Images V7 dönüşümü, anonimleştirme ve inceleme havuzu."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
import threading
import time

import cv2
import numpy as np
import requests

from open_images import adresler, indir, kayitlar

CVDF = "https://open-images-dataset.s3.amazonaws.com"
ISCI = threading.local()


def ozet(yol):
    return hashlib.sha256(yol.read_bytes()).hexdigest()


def yaz(yol, veri):
    gecici = yol.with_suffix(".gecici")
    gecici.write_text(json.dumps(veri, ensure_ascii=False, indent=2, allow_nan=False))
    gecici.replace(yol)


def oku(yol):
    return json.loads(yol.read_text())


def algilayicilar():
    modeller = [cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_" + ad + ".xml")
                for ad in ("frontalface_default", "russian_plate_number")]
    if any(m.empty() for m in modeller):
        raise RuntimeError("Gizlilik modelleri yüklenemedi")
    return modeller


def bulanik(bolge):
    bh, bw = bolge.shape[:2]
    if bh and bw:
        kucuk = cv2.resize(bolge, (6, 4), interpolation=cv2.INTER_AREA)
        bolge[:] = cv2.resize(cv2.GaussianBlur(kucuk, (5, 5), 1.5), (bw, bh))


def gizle(im, modeller, kutular, gizli=()):
    h, w = im.shape[:2]
    s = min(1., 416/max(h, w))
    gri = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    kucuk = cv2.resize(gri, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    gri = cv2.equalizeHist(kucuk)
    alanlar = [((x-a/2)*w, (y-b/2)*h, a*w, b*h) for x, y, a, b in gizli]
    for m in modeller:
        for x, y, a, b in m.detectMultiScale(gri, scaleFactor=1.12, minNeighbors=2):
            alanlar.append((x/s, y/s, a/s, b/s))
    for c, x, y, a, b in kutular:
        if c == 0:
            alanlar.append(((x-a/2)*w, (y-b/2)*h, a*w, .27*b*h))
    for x, y, a, b in alanlar:
        bulanik(im[max(0, int(y-.18*b)):int(y+1.18*b)+1,
                   max(0, int(x-.18*a)):int(x+1.18*a)+1])
    return len(alanlar)


def phash(im):
    gri = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    d = cv2.dct(cv2.resize(gri, (32, 32), interpolation=cv2.INTER_AREA).astype("f"))[:8, :8]
    return int.from_bytes(np.packbits(d > np.median(d)).tobytes(), "big")


def sec(kayitlar, n, tohum):
    if len(kayitlar) < n:
        raise ValueError("Yeterli aday yok")
    gruplar = defaultdict(list)
    for r in sorted(kayitlar, key=lambda r: r["ad"]):
        gruplar[tuple(r["sinif"]), r["isik"]].append(r)
    uret = random.Random(tohum)
    for grup in gruplar.values():
        uret.shuffle(grup)
    # Önce dolu tabakalara birer örnek, sonra oransal açığı en büyük olana.
    sayi = {k: 0 for k in gruplar}
    sonuc = []
    for i in range(n):
        k = max((k for k, g in gruplar.items() if sayi[k] < len(g)),
                key=lambda k: (sayi[k] == 0, (i+1)*len(gruplar[k])/len(kayitlar)-sayi[k]))
        sonuc.append(gruplar[k][sayi[k]])
        sayi[k] += 1
    return sonuc


def yollar(kok, bolum, ad):
    dizin = kok / bolum
    return dizin / "goruntuler" / (ad+".jpg"), dizin / "etiketler" / (ad+".txt")


def dizin_ac(kok, bolum):
    for d in ("goruntuler", "etiketler"):
        (kok / bolum / d).mkdir(exist_ok=True, parents=True)
    (kok / bolum / "siniflar.txt").write_text("Insan\nArac\n")


def sayfalar(kok, aday):
    for i in range(0, len(aday), 20):
        sayfa = np.zeros((5*240, 4*320, 3), np.uint8)
        for j, r in enumerate(aday[i:i+20]):
            im = cv2.imread(str(yollar(kok, "aday", r["ad"])[0]))
            h, w = im.shape[:2]
            s = min(320/w, 210/h)
            x, y = j%4*320, j//4*240
            k = cv2.resize(im, (round(s*w), round(s*h)))
            sayfa[y:y+k.shape[0], x:x+k.shape[1]] = k
            cv2.putText(sayfa, r["ad"]+".jpg", (x+4, y+232), 0, .6, (255,)*3)
        if not cv2.imwrite(str(kok / f"inceleme_{i//20:02}.jpg"), sayfa):
            raise IOError("İnceleme sayfası yazılamadı")


def piksel(r, yerel=None):
    yol = f"{r['kaynak']}/{r['ad']}.jpg"
    if yerel:
        return (yerel / yol).read_bytes()
    if not hasattr(ISCI, "oturum"):
        ISCI.oturum = requests.Session()
    for i in range(4):
        try:
            with ISCI.oturum.get(f"{CVDF}/{yol}", timeout=(6, 25)) as yanit:
                if yanit.status_code in (403, 404, 410):
                    return b""
                yanit.raise_for_status()
                return yanit.content
        except requests.RequestException:
            if i == 3:
                raise IOError(f"Görüntü indirilemedi {yol}") from None
            time.sleep(2**i)


def parlaklik(im):
    gri = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    ort = float(gri.mean())
    karanlik = ort <= 78 and cv2.countNonZero(cv2.inRange(gri, 0, 65))*2 >= gri.size
    return round(ort, 3), karanlik


def isle(r, veri, yalniz_gece):
    kip = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    im = cv2.imdecode(np.frombuffer(veri, np.uint8), kip) if veri else None
    if im is None or min(im.shape[:2]) < 24:
        return {"red": "bozuk veya eksik"}, None
    im = np.ascontiguousarray(np.rot90(im, r["aci"]//90))
    ort, karanlik = parlaklik(im)
    if yalniz_gece and not karanlik:
        return {"red": "aydınlık"}, None
    iz = phash(im)
    s = 960/max(im.shape[:2])
    if s < 1:
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    if not hasattr(ISCI, "modeller"):
        ISCI.modeller = algilayicilar()
    sayi = gizle(im, ISCI.modeller, r["kutu"]+r["grup"], r["gizli"])
    for kalite in (92, 86, 78, 65, 50):
        tamam, jpg = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, kalite])
        if tamam and jpg.size <= 290000:
            break
    else:
        return {"red": "JPEG boyutu"}, None
    son = phash(cv2.imdecode(jpg, cv2.IMREAD_COLOR))
    return dict(isik=int(karanlik), parlaklik=ort, iz=iz, son_iz=son, gizlenen=sayi,
                kaynak_sha256=hashlib.sha256(veri).hexdigest(),
                sha256=hashlib.sha256(jpg).hexdigest()), jpg.tobytes()


class Kopyalar:
    def __init__(self, korunan=()):
        self.ozetler = set()
        self.indis = defaultdict(list)
        # Yakınlık geçişli değil. Korunan karelerin tümünü dizine al.
        for r in korunan:
            self.kaydet(r)

    def parcalar(self, r):
        # En fazla altı bit fark varsa yedi parçanın en az biri aynıdır.
        for k in ("iz", "son_iz"):
            for i in range(7):
                yield (k, i, (r[k] >> (9*i)) & 511), r[k]

    def var(self, r):
        return (any(r[k] in self.ozetler for k in ("kaynak_sha256", "sha256")) or
                any((iz ^ eski).bit_count() <= 6 for anahtar, iz in self.parcalar(r)
                    for eski in self.indis.get(anahtar, ())))

    def kaydet(self, r):
        for anahtar, iz in self.parcalar(r):
            self.indis[anahtar].append(iz)
        self.ozetler.update([r["kaynak_sha256"], r["sha256"]])

    def ekle(self, r):
        if self.var(r):
            return False
        self.kaydet(r)
        return True


def onbellek(kok, r, yerel):
    yol = kok / "havuz" / (r["ad"]+".json")
    jpg, _ = yollar(kok, "havuz", r["ad"])
    yalniz_gece = r["kaynak"] != "train" or not r["tam"]
    anahtar = hashlib.sha256(json.dumps([r[k] for k in (
        "kaynak", "aci", "kutu", "grup", "gizli", "tam")]).encode()).hexdigest()
    if yol.exists():
        kayit = oku(yol)
        if kayit["anahtar"] == anahtar and ("red" in kayit or
                                             jpg.exists() and ozet(jpg) == kayit["sha256"]):
            return kayit
    kayit, veri = isle(r, piksel(r, yerel), yalniz_gece)
    if veri:
        jpg.write_bytes(veri)
    elif kayit["red"] == "bozuk veya eksik":
        return kayit
    kayit["anahtar"] = anahtar
    yaz(yol, kayit)
    return kayit


def tara(kok, liste, yerel, atilan, basla):
    def gorev(r):
        return onbellek(kok, r, yerel)

    hata = 0
    with ThreadPoolExecutor(12) as havuz:
        for i in range(0, len(liste), 120):
            parca = liste[i:i+120]
            for r, sonuc in zip(parca, havuz.map(gorev, parca)):
                hata = hata+1 if sonuc.get("red") == "bozuk veya eksik" else 0
                if hata >= 20:
                    raise IOError("Art arda 20 görüntü alınamadı. Kaynağı denetleyip yeniden başlatın.")
                if "red" in sonuc:
                    atilan[r["ad"]] = sonuc["red"]
                    continue
                r.update(sonuc, sinif=sorted({k[0] for k in r["kutu"]}))
                yield r
            print(f"{parca[0]['kaynak']} {i+len(parca)}/{len(liste)} görüntü, "
                  f"{time.monotonic()-basla:.0f} sn", flush=True)


def sirala(aday):
    # Işık etiketi ve düşük parlaklık öncelikli. Az temsil edilen sınıfı sırayla destekle.
    sirali = sorted(aday, key=lambda r: (not r["gece"], r["parlaklik"], r["ad"]))
    kalan = [r for r in sirali if r["sinif"]]
    negatif = [r for r in sirali if not r["sinif"]][:len(kalan)//5]
    sayi = [0, 0]
    sonuc = []
    while kalan:
        c = int(sayi[1] < sayi[0])
        i = next((i for i, r in enumerate(kalan) if c in r["sinif"]), 0)
        r = kalan.pop(i)
        for c in r["sinif"]:
            sayi[c] += 1
        sonuc.append(r)
        if len(sonuc) % 6 == 5 and negatif:
            sonuc.append(negatif.pop(0))
    return sonuc


def atif_yaz(yol, satirlar):
    with yol.open("w", newline="", encoding="utf8") as f:
        csv.writer(f).writerows([("kimlik", "yazar", "başlık", "kaynak_url", "lisans", "değişiklikler"),
                                *satirlar])


def kaydet(kok, bolum, grup):
    dizin_ac(kok, bolum)
    atif = []
    for r in grup:
        ad = r["ad"]
        jpg, txt = yollar(kok, bolum, ad)
        shutil.copyfile(yollar(kok, "havuz", ad)[0], jpg)
        txt.write_text("".join("%d %.8f %.8f %.8f %.8f\n" % k for k in r["kutu"]))
        r.update(split=bolum, etiket_sha256=ozet(txt))
        degisim = (f"Saat yönünün tersine {r['aci']} derece, uzun kenar en çok 960 px, "
                   f"{r['gizlenen']} bölge bulanıklaştırıldı, JPEG, kutular YOLO biçiminde")
        atif.append((ad, *r.pop("atif"), degisim))
        for k in ("kutu", "gizli", "anahtar"):
            del r[k]
    atif_yaz(kok / bolum / "ATIF.csv", atif)
    sayi = [sum(c in r["sinif"] for r in grup) for c in (0, 1)]
    print(f"{bolum} {len(grup)} kare, Insan {sayi[0]}, Arac {sayi[1]}, "
          f"karanlık {sum(r['isik'] for r in grup)}", flush=True)


def hazirla(kaynak, kok, duman=False, tohum=67, yerel=False):
    basla = time.monotonic()
    cv2.setNumThreads(1)
    yerel = yerel or duman
    dizin_ac(kok, "havuz")
    atilan, kopya = {}, Kopyalar()

    def getir(b):
        liste = kayitlar(kaynak, b, tohum, yerel)
        return tara(kok, liste, kaynak if yerel else None, atilan, basla)

    def benzersiz(r):
        if kopya.ekle(r):
            return True
        atilan[r["ad"]] = "kopya"
        return False

    # Büyük eğitim CSV'leri inerken resmî ölçüm bölümlerini tara.
    with ThreadPoolExecutor(1) as isler:
        indirme = None if yerel else isler.submit(indir, kaynak, adresler("train"))
        havuz = sirala([r for b in ("validation", "test") for r in getir(b) if benzersiz(r)])
        if indirme:
            indirme.result()
    print(f"Kopya denetiminden sonra {len(havuz)} karanlık aday", flush=True)
    if len(havuz) < (6 if duman else 170):
        raise ValueError(f"İnceleme için yeterli karanlık aday yok ({len(havuz)})")
    n, m, hedef = (6, 4, 10) if duman else (210, 400, 15000)
    aday, val = havuz[:n], havuz[n:n+m]
    yazar = {s for r in aday for s in r["yazar"]}
    karanlik = [r for r in havuz[n+m:] if not yazar.intersection(r["yazar"])]
    normal = []
    for r in getir("train"):
        if len(karanlik)+len(normal) >= hedef and len(val) >= m:
            break
        if not benzersiz(r):
            continue
        if len(val) < m and r["tam"] and r["isik"] and not r["grup"]:
            val.append(r)
        elif yazar.intersection(r["yazar"]):
            atilan[r["ad"]] = "aday ile ortak yazar"
        elif r["isik"]:
            karanlik.append(r)
        else:
            normal.append(r)
    train = karanlik + normal[:max(0, hedef-len(karanlik))]
    yaz(kok / "atilan.json", atilan)
    if len(train) < (10 if duman else 12000) or len(val) < (4 if duman else 300):
        raise ValueError(f"Yetersiz veri, eğitim {len(train)}, doğrulama {len(val)}")
    if len(train) > 18000:
        print("Tüm uygun karanlık kareleri tutmak için 18 bin eğitim örneği aşıldı.", flush=True)
    for bolum, grup in (("train", train), ("val", val), ("aday", aday)):
        alt_sinir = 40 if bolum == "aday" and not duman else 1
        if any(sum(c in r["sinif"] for r in grup) < alt_sinir for c in (0, 1)):
            raise ValueError(f"{bolum} sınıf temsili yetersiz")
        kaydet(kok, bolum, grup)
    sayfalar(kok, aday)
    (kok / "disla.txt").touch()
    (kok / "kalibrasyon.txt").write_text("".join(
        f"train/goruntuler/{r['ad']}.jpg\n" for r in sec(train, min(128, len(train)), tohum+2)))
    yaz(kok / "manifest.json", aday+val+train)
    print(f"Hazırlama {time.monotonic()-basla:.1f} sn", flush=True)


def kesinlestir(kok, duman=False):
    kayit = oku(kok / "manifest.json")
    if any(r["split"] == "test" for r in kayit):
        raise ValueError("Test zaten sabitlendi")
    aday = [r for r in kayit if r["split"] == "aday"]
    disla = set((kok / "disla.txt").read_text().split())
    if disla - {r["ad"] for r in aday}:
        raise ValueError("Bilinmeyen dışlama kimliği")
    n = 4 if duman else 130
    test = [r for r in aday if r["ad"] not in disla][:n]
    if len(test) != n or any(sum(c in r["sinif"] for r in test) < (1 if duman else 40) for c in (0, 1)):
        raise ValueError("Test için yeterli sayıda veya dengeli aday kalmadı")
    yazar = {s for r in kayit if r["split"] == "train" for s in r["yazar"]}
    if any(yazar.intersection(r["yazar"]) for r in test):
        raise ValueError("Eğitim ve testte aynı yazar var")
    with (kok / "aday/ATIF.csv").open(newline="", encoding="utf8") as f:
        atif = {r[0]: r for r in csv.reader(f)}
    with TemporaryDirectory(prefix="test-hazirlik-", dir=kok) as gecici:
        test_yaz(kok, Path(gecici).name, test, atif)
    for r in aday:
        r["split"] = "dislandi" if r["ad"] in disla else "yedek"
    for r in test:
        r["split"] = "test"
    yaz(kok / "manifest.json", kayit)


def test_yaz(kok, gecici, test, atif):
    dizin_ac(kok, gecici)
    for r in test:
        if r["grup"] or not r["tam"] or not r["isik"] or r["kaynak"] not in ("validation", "test"):
            raise ValueError("Uygunsuz test adayı")
        for p, hedef, anahtar in zip(yollar(kok, "aday", r["ad"]),
                                     yollar(kok, gecici, r["ad"]), ("sha256", "etiket_sha256")):
            if ozet(p) != r[anahtar]:
                raise ValueError("Aday dosyası değişmiş")
            shutil.copyfile(p, hedef)
    dizin = kok / gecici
    atif_yaz(dizin / "ATIF.csv", [atif[r["ad"]] for r in test])
    for alt in ("goruntuler", "etiketler"):
        if len(list((dizin / alt).iterdir())) != len(test):
            raise ValueError("Test dosya sayısı tutarsız")
    if sum(p.stat().st_size for p in dizin.rglob("*") if p.is_file()) >= 40000000:
        raise ValueError("Test boyutu 40 MB sınırına ulaştı")
    dizin.rename(kok / "test-seti")
