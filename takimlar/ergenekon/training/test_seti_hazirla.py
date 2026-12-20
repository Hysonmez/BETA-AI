#!/usr/bin/env python3
"""YOLO biçimindeki bir veri setinin test bölümünden yarışmanın test-seti/ klasörünü hazırlar.

  python training/test_seti_hazirla.py --goruntuler veri/test/images --etiketler veri/test/labels \
      --veri-yaml veri/data.yaml --cikti test-seti --adet 300 --tohum 0 --anonimlestir \
      --eslesme ../yerel/eslesme.csv --onizleme ../yerel/onizleme

- Yalnızca eğitimde KULLANILMAMIŞ (test bölümü) görüntüler verilmelidir.
- --veri-yaml verilirse veri setindeki sınıf numaraları ada göre modelin sırasına (SINIFLAR) çevrilir.
- Dosyalar ornek_0001.jpg / ornek_0001.txt biçiminde yeniden adlandırılır (küçük harf, rakam, alt çizgi).
- Sınıflar arasında dengeli seçim yapılır; en fazla --adet örnek (yarışma önerisi <= 500).
- Görüntülerin uzun kenarı --uzun-kenar pikselden büyükse INTER_AREA ile küçültülür. Model girdisi 640
  olduğundan 640 değeri modelin gördüğü görüntüyü değiştirmez (Ultralytics doğrulaması da INTER_AREA kullanır),
  repoyu küçültür ve plaka/yüz ayrıntısını azaltır.
- --anonimlestir: OpenCV ile gelen Haar sınıflandırıcılarıyla plaka ve yüz arar, bulduklarını tam
  çözünürlükte bulanıklaştırır (şartname: repoda kişiyi tanımlayabilecek bilgi bulunmamalı).
  Haar sezicileri her plakayı bulamaz; --onizleme ile üretilen kontrol sayfalarına mutlaka göz atın.
- --bulanik-kutular: elle işaretlenmiş plaka/yüz alanlarının YOLO etiket klasörü (aynı dosya adlarıyla).
- --plaka-bandi PX: çıktı ölçeğinde genişliği PX pikselden büyük her aracın plaka bölgesini (kutunun alt
  orta bandı) pikselleştirir. Küçük araçlarda plaka 640 pikselde zaten okunamaz.
- --eslesme: yeni ad -> özgün ad tablosu (CSV). Repoya EKLEMEYİN; yalnızca yerel izlenebilirlik içindir.
"""
import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

SINIFLAR = ["hatchback", "kamyon", "minibus", "panelvan", "pickup", "sedan", "suv"]
UZANTILAR = (".jpg", ".jpeg", ".png")


def sinif_eslemesi(veri_yaml):
    """data.yaml'daki sınıf numarası -> modelin sınıf numarası."""
    import yaml

    veri = yaml.safe_load(Path(veri_yaml).read_text(encoding="utf-8"))
    adlar = veri["names"]
    if isinstance(adlar, dict):
        adlar = [adlar[k] for k in sorted(adlar, key=int)]
    esleme = {}
    for i, ad in enumerate(adlar):
        ad = str(ad).strip().lower()
        if ad not in SINIFLAR:
            raise SystemExit(f"data.yaml'daki '{ad}' sınıfı modelde yok: {SINIFLAR}")
        esleme[i] = SINIFLAR.index(ad)
    return esleme


def etiket_oku(yol, esleme):
    satirlar = []
    for s in Path(yol).read_text(encoding="utf-8").splitlines():
        p = s.split()
        if len(p) < 5:
            continue
        c = int(float(p[0]))
        if esleme is not None:
            if c not in esleme:
                raise SystemExit(f"{yol}: data.yaml'da olmayan sınıf numarası {c}")
            c = esleme[c]
        satirlar.append((c, *map(float, p[1:5])))
    return satirlar


def bulaniklastir(img, x1, y1, x2, y2):
    import cv2

    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    bolge = img[y1:y2, x1:x2]
    # Pikselleştir + bulanıklaştır: geri döndürülemez ve okunamaz
    k = max(2, min(x2 - x1, y2 - y1) // 6)
    kucuk = cv2.resize(bolge, (max(1, (x2 - x1) // k), max(1, (y2 - y1) // k)), interpolation=cv2.INTER_AREA)
    bolge = cv2.resize(kucuk, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    img[y1:y2, x1:x2] = cv2.GaussianBlur(bolge, (0, 0), max(2.0, k / 2))


class Anonimlestirici:
    """OpenCV ile gelen Haar sınıflandırıcıları: plaka (AB tipi) ve yüz (ön + profil)."""

    def __init__(self):
        import cv2

        if not hasattr(cv2, "CascadeClassifier"):
            raise SystemExit(f"OpenCV {cv2.__version__} içinde CascadeClassifier yok (5.x'te çıkarıldı); "
                             "opencv-python-headless 4.x ile çalıştırın")
        d = cv2.data.haarcascades
        self.plaka = [cv2.CascadeClassifier(d + "haarcascade_russian_plate_number.xml"),
                      cv2.CascadeClassifier(d + "haarcascade_license_plate_rus_16stages.xml")]
        self.yuz = [cv2.CascadeClassifier(d + "haarcascade_frontalface_default.xml"),
                    cv2.CascadeClassifier(d + "haarcascade_frontalface_alt2.xml"),
                    cv2.CascadeClassifier(d + "haarcascade_profileface.xml")]

    def bul(self, img):
        import cv2

        gri = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        h, w = gri.shape
        kutular = []
        for sc in self.plaka:
            for x, y, bw, bh in sc.detectMultiScale(gri, 1.05, 3, minSize=(max(16, w // 80), max(6, w // 240))):
                # plakayı tamamen örtmek için biraz genişlet
                kutular.append(("plaka", x - bw * 0.1, y - bh * 0.25, x + bw * 1.1, y + bh * 1.25))
        for sc in self.yuz:
            for x, y, bw, bh in sc.detectMultiScale(gri, 1.1, 4, minSize=(max(12, w // 100),) * 2):
                kutular.append(("yuz", x - bw * 0.2, y - bh * 0.2, x + bw * 1.2, y + bh * 1.2))
        return kutular


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--goruntuler", required=True)
    ap.add_argument("--etiketler", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--veri-yaml", default=None, help="Veri setinin data.yaml'ı (sınıf adlarıyla eşleme için)")
    ap.add_argument("--adet", type=int, default=300)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--uzun-kenar", type=int, default=640, help="0: küçültme yok")
    ap.add_argument("--kalite", type=int, default=92, help="JPEG kalitesi")
    ap.add_argument("--anonimlestir", action="store_true")
    ap.add_argument("--bulanik-kutular", default=None,
                    help="Bulanıklaştırılacak bölgelerin YOLO etiket klasörü (aynı dosya adlarıyla)")
    ap.add_argument("--plaka-bandi", type=float, default=0,
                    help="Çıktı ölçeğinde genişliği bu kadar pikselden büyük araçların plaka bandını pikselleştir (0: kapalı)")
    ap.add_argument("--eslesme", default=None, help="Yeni ad -> özgün ad CSV'si (repo DIŞINA yazın)")
    ap.add_argument("--onizleme", default=None, help="Kontrol sayfalarının yazılacağı klasör (repo DIŞI)")
    a = ap.parse_args()

    import cv2

    esleme = sinif_eslemesi(a.veri_yaml) if a.veri_yaml else None
    goruntuler = sorted(p for p in Path(a.goruntuler).iterdir() if p.suffix.lower() in UZANTILAR)
    sinif_gor, etiketler = defaultdict(list), {}
    for g in goruntuler:
        e = Path(a.etiketler) / (g.stem + ".txt")
        if not e.exists():
            continue
        etiketler[g] = etiket_oku(e, esleme)
        for c in {s[0] for s in etiketler[g]} or {-1}:
            sinif_gor[c].append(g)

    # Sınıflar arasında sırayla seç (dengeli): her turda her sınıftan henüz seçilmemiş bir görüntü
    random.seed(a.tohum)
    secilen, secilen_k = [], set()
    sira = {c: random.sample(v, len(v)) for c, v in sinif_gor.items()}
    while len(secilen) < a.adet and any(sira.values()):
        for c in sorted(sira):
            while sira[c]:
                g = sira[c].pop()
                if g not in secilen_k:
                    secilen.append(g)
                    secilen_k.add(g)
                    break
            if len(secilen) >= a.adet:
                break

    cikti = Path(a.cikti)
    if cikti.exists():
        shutil.rmtree(cikti)
    (cikti / "goruntuler").mkdir(parents=True)
    (cikti / "etiketler").mkdir(parents=True)
    (cikti / "siniflar.txt").write_text("\n".join(SINIFLAR) + "\n", encoding="utf-8")

    anon = Anonimlestirici() if a.anonimlestir else None
    kayit, sayac, onizleme = [], defaultdict(int), []
    for i, g in enumerate(secilen, 1):
        ad = f"ornek_{i:04d}"
        img = cv2.imread(str(g))
        if img is None:
            raise SystemExit(f"okunamadı: {g}")
        h, w = img.shape[:2]
        bulunan = []
        if anon:
            bulunan += anon.bul(img)
        if a.bulanik_kutular and (Path(a.bulanik_kutular) / (g.stem + ".txt")).exists():
            for _, xc, yc, bw, bh in etiket_oku(Path(a.bulanik_kutular) / (g.stem + ".txt"), None):
                bulunan.append(("elle", (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h))
        if a.plaka_bandi > 0:
            r_cikti = a.uzun_kenar / max(h, w) if a.uzun_kenar and max(h, w) > a.uzun_kenar else 1.0
            for _, xc, yc, bw, bh in etiketler[g]:
                if bw * w * r_cikti >= a.plaka_bandi:
                    x1, y1, BW, BH = (xc - bw / 2) * w, (yc - bh / 2) * h, bw * w, bh * h
                    bulunan.append(
                        ("plaka_bandi", x1 + 0.10 * BW, y1 + 0.58 * BH, x1 + 0.90 * BW, y1 + 0.97 * BH))
        for tur, x1, y1, x2, y2 in bulunan:
            bulaniklastir(img, x1, y1, x2, y2)
            sayac[tur] += 1
        if a.uzun_kenar and max(h, w) > a.uzun_kenar:
            r = a.uzun_kenar / max(h, w)
            img = cv2.resize(img, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA)
        hedef = cikti / "goruntuler" / (ad + ".jpg")
        cv2.imwrite(str(hedef), img, [cv2.IMWRITE_JPEG_QUALITY, a.kalite])
        (cikti / "etiketler" / (ad + ".txt")).write_text(
            "".join(f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n" for c, xc, yc, bw, bh in etiketler[g]),
            encoding="utf-8")
        kayit.append((ad, g.name, w, h, len(etiketler[g]), len(bulunan)))
        if a.onizleme:
            onizleme.append((ad, img))

    if a.eslesme:
        Path(a.eslesme).parent.mkdir(parents=True, exist_ok=True)
        with open(a.eslesme, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([("yeni_ad", "ozgun_ad", "genislik", "yukseklik", "nesne", "bulaniklastirilan")]
                                    + kayit)
    if a.onizleme:
        kontrol_sayfalari(onizleme, Path(a.onizleme))

    dagilim = defaultdict(int)
    for g in secilen:
        for s in etiketler[g]:
            dagilim[SINIFLAR[s[0]]] += 1
    print(f"{len(secilen)} örnek yazıldı -> {cikti}")
    print("nesne dağılımı:", dict(sorted(dagilim.items())))
    if anon or a.bulanik_kutular or a.plaka_bandi:
        print("bulanıklaştırılan bölge:", dict(sayac))


def kontrol_sayfalari(liste, klasor, sutun=5, satir=4, kare=360):
    """Anonimleştirmeyi gözle denetlemek için 5x4'lük kontrol sayfaları yazar."""
    import cv2
    import numpy as np

    klasor.mkdir(parents=True, exist_ok=True)
    adet = sutun * satir
    for s in range(0, len(liste), adet):
        sayfa = np.full((satir * kare, sutun * kare, 3), 255, np.uint8)
        for j, (ad, img) in enumerate(liste[s:s + adet]):
            h, w = img.shape[:2]
            r = (kare - 4) / max(h, w)
            k = cv2.resize(img, (int(w * r), int(h * r)), interpolation=cv2.INTER_AREA)
            y, x = (j // sutun) * kare, (j % sutun) * kare
            sayfa[y:y + k.shape[0], x:x + k.shape[1]] = k
            cv2.putText(sayfa, ad, (x + 4, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(klasor / f"sayfa_{s // adet + 1:02d}.jpg"), sayfa, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
