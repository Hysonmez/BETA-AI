"""Hazırlanan veri setinin dosya, etiket ve bölüm tutarlılığını denetler.

Kullanım: python kontrol.py <cikti> <goose_label_mapping.csv>
  K1 maskelerde yalnızca 0..N-1 ve 255
  K2 görüntü / maske / kaynak maske / derinlik boyutları aynı
  K4 kaynak maske + eşleme tablosu == maske (birebir)
  K5 train/val sızıntısı yok (SANPO oturum, GOOSE sekans, DNIT yol kesiti)
  K8 bütün dosyalar okunabiliyor, kayıtsız ya da dosyasız kare yok
  K9 derinlik (uint16, metre*256): 0 (geçersiz) ya da 0,199-80 m
Hata bulunursa çıkış kodu 1.
"""
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from siniflar import BELIRSIZ, DNIT_LUT, N, RTK_LUT, SANPO_LUT, goose_lut  # noqa: E402

CIKTI, GOOSE_CSV = sys.argv[1], sys.argv[2]
GOOSE_LUT, _ = goose_lut(open(GOOSE_CSV).read().splitlines()[1:])
LUT = {"SANPO": SANPO_LUT, "GOOSE": GOOSE_LUT, "RTK": RTK_LUT, "DNIT_CracksPotholes": DNIT_LUT}
GECERLI = np.zeros(256, bool)
GECERLI[:N] = True
GECERLI[BELIRSIZ] = True

hatalar = []


def hata(s):
    hatalar.append(s)
    if len(hatalar) <= 30:
        print("HATA:", s)


K = []
for f in sorted(glob.glob(f"{CIKTI}/meta/kayitlar_*.jsonl")):
    K += [json.loads(line) for line in open(f)]
anahtarlar = Counter((k["bolum"], k["ad"]) for k in K)
for a, c in anahtarlar.items():
    if c > 1:
        hata(f"K8 tekrar eden kayıt: {a} x{c}")
kayitli = set(anahtarlar)
for b in ("train", "val"):
    for p in glob.glob(f"{CIKTI}/masks/{b}/*.png"):
        if (b, os.path.basename(p)[:-4]) not in kayitli:
            hata(f"K8 kaydı olmayan maske: {p}")

derinlik_min, derinlik_max, derinlik_gecersiz = [], [], []
deger_sayim = Counter()
for i, k in enumerate(K):
    b, ad = k["bolum"], k["ad"]
    img = cv2.imread(f"{CIKTI}/images/{b}/{ad}.jpg")
    m = cv2.imread(f"{CIKTI}/masks/{b}/{ad}.png", cv2.IMREAD_UNCHANGED)
    if img is None or m is None:
        hata(f"K8 okunamayan dosya: {b}/{ad}")
        continue
    if m.ndim != 2 or m.dtype != np.uint8:
        hata(f"K1 maske biçimi yanlış: {ad} {m.shape} {m.dtype}")
        continue
    u = np.unique(m)
    if not GECERLI[u].all():
        hata(f"K1 geçersiz maske değeri: {ad} {u.tolist()}")
    deger_sayim.update(u.tolist())
    if img.shape[:2] != m.shape:
        hata(f"K2 görüntü/maske boyutu farklı: {ad} {img.shape[:2]} {m.shape}")
    if (k["genislik"], k["yukseklik"]) != (m.shape[1], m.shape[0]):
        hata(f"K2 kayıttaki boyut farklı: {ad}")
    if k.get("kaynak_maske"):
        km = cv2.imread(f"{CIKTI}/masks_kaynak/{b}/{ad}.png", cv2.IMREAD_UNCHANGED)
        if km is None or km.shape != m.shape:
            hata(f"K2/K8 kaynak maske eksik ya da boyutu farklı: {ad}")
        elif not np.array_equal(LUT[k["kaynak"]][km], m):
            hata(f"K4 kaynak maske + eşleme != maske: {ad}")
    hist = np.bincount(m.ravel(), minlength=256)
    if [int(x) for x in hist[:N]] + [int(hist[255])] != k["hist"]:
        hata(f"K8 kayıttaki histogram maskeyle uyuşmuyor: {ad}")
    if k["derinlik_var"]:
        d = cv2.imread(f"{CIKTI}/depth/{b}/{ad}.png", cv2.IMREAD_UNCHANGED)
        if d is None or d.dtype != np.uint16 or d.shape != m.shape:
            hata(f"K2/K9 derinlik dosyası sorunlu: {ad}")
        else:
            v = d[d > 0]
            derinlik_gecersiz.append(1 - v.size / d.size)
            if v.size:
                derinlik_min.append(int(v.min()))
                derinlik_max.append(int(v.max()))
    if (i + 1) % 2000 == 0:
        print(f"  {i + 1}/{len(K)} kontrol edildi", flush=True)

# K5 sızıntı
grup = defaultdict(set)
for k in K:
    g = k.get("oturum") or k.get("sekans") or k.get("yol_kesiti")
    if g:
        grup[(k["kaynak"], g)].add(k["bolum"])
sizinti = [g for g, bs in grup.items() if len(bs) > 1]
for g in sizinti:
    hata(f"K5 aynı grup iki bölümde: {g}")

print(f"\nkare: {len(K)}  kaynaklar: {dict(Counter(k['kaynak'] for k in K))}")
print("maskelerde görülen değerler:", sorted(deger_sayim))
if derinlik_min:
    en_kucuk, en_buyuk = min(derinlik_min) / 256, max(derinlik_max) / 256
    print(f"derinlik (m): en küçük {en_kucuk:.2f}, en büyük {en_buyuk:.2f}, "
          f"ortalama geçersiz piksel %{np.mean(derinlik_gecersiz) * 100:.1f}")
    if en_kucuk < 0.19 or en_buyuk > 80.5:  # 0,199 m = SANPO sensörünün en yakın ölçümü
        hata(f"K9 derinlik aralığı beklenenin dışında: {en_kucuk:.2f}-{en_buyuk:.2f} m")
print(f"kontrol edilen grup: {len(grup)}, sızıntı: {len(sizinti)}")
print("SONUÇ:", "TEMİZ" if not hatalar else f"{len(hatalar)} HATA")
sys.exit(1 if hatalar else 0)
