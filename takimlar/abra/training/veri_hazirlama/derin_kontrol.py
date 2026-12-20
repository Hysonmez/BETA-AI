"""Eğitim öncesi derin kontroller (kontrol.py'nin yakalayamadıkları).

Kullanım: python derin_kontrol.py <cikti> <rapor.json>
  D1 birebir kopya görüntüler (md5)
  D2 train/val arasında neredeyse aynı görüntüler (dHash, kaynak içinde, Hamming <= ESIK)
  D3 kaynak başına görüntü boyutları
  D4 train renk ortalaması / std (normalizasyon için, örneklem)
  D5 belirsiz (255) payı çok yüksek kareler
  D6 tek işlemcide okuma hızı (görüntü + maske)
"""
import collections
import hashlib
import json
import os
import random
import sys
import time

import cv2
import numpy as np

CIKTI, RAPOR = sys.argv[1], sys.argv[2]
ESIK = 4  # 64 bitlik dHash'te en fazla 4 bit fark = neredeyse aynı görüntü

K = []
for f in sorted(os.listdir(f"{CIKTI}/meta")):
    if f.startswith("kayitlar_"):
        K += [json.loads(line) for line in open(f"{CIKTI}/meta/{f}")]


def dhash(g):
    s = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (s[:, 1:] > s[:, :-1]).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


md5 = collections.defaultdict(list)
hashler = []
boyut = collections.defaultdict(collections.Counter)
t0 = time.time()
for k in K:
    p = f"{CIKTI}/images/{k['bolum']}/{k['ad']}.jpg"
    raw = open(p, "rb").read()
    md5[hashlib.md5(raw).hexdigest()].append(k["ad"])
    g = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    hashler.append((k["kaynak"], k["bolum"], k["ad"], dhash(g)))
    boyut[k["kaynak"]][f"{k['genislik']}x{k['yukseklik']}"] += 1
sure_hash = time.time() - t0

# D1
kopyalar = [v for v in md5.values() if len(v) > 1]

# D2: kaynak içinde, her val görüntüsü için en yakın train görüntüsü
yakin = collections.Counter()
ornek = collections.defaultdict(list)
val_say = collections.Counter()
for kaynak in sorted({h[0] for h in hashler}):
    tr = np.array([h[3] for h in hashler if h[0] == kaynak and h[1] == "train"], dtype=np.uint64)
    tr_ad = [h[2] for h in hashler if h[0] == kaynak and h[1] == "train"]
    for _, b, ad, hv in (h for h in hashler if h[0] == kaynak and h[1] == "val"):
        val_say[kaynak] += 1
        x = np.bitwise_xor(tr, np.uint64(hv))
        mesafe = np.array([bin(int(v)).count("1") for v in x])
        i = int(mesafe.argmin())
        if mesafe[i] <= ESIK:
            yakin[kaynak] += 1
            if len(ornek[kaynak]) < 5:
                ornek[kaynak].append((ad, tr_ad[i], int(mesafe[i])))

# D4 + D6
random.seed(0)
tr_k = [k for k in K if k["bolum"] == "train"]
orn = random.sample(tr_k, 800)
toplam = np.zeros(3)
kare = np.zeros(3)
n = 0
t0 = time.time()
for k in orn:
    img = cv2.imread(f"{CIKTI}/images/train/{k['ad']}.jpg")[:, :, ::-1].astype(np.float64) / 255
    _ = cv2.imread(f"{CIKTI}/masks/train/{k['ad']}.png", cv2.IMREAD_UNCHANGED)
    toplam += img.reshape(-1, 3).sum(0)
    kare += (img.reshape(-1, 3) ** 2).sum(0)
    n += img.shape[0] * img.shape[1]
okuma = (time.time() - t0) / len(orn)
ort = toplam / n
std = np.sqrt(kare / n - ort ** 2)

# D5
bel = collections.Counter()
for k in K:
    h = k["hist"]
    if h[-1] / max(sum(h), 1) > 0.8:
        bel[k["kaynak"]] += 1

rapor = {
    "D1_birebir_kopya_grup": len(kopyalar), "D1_ornek": kopyalar[:5],
    "D2_esik_bit": ESIK, "D2_val_sayisi": dict(val_say), "D2_neredeyse_ayni_val": dict(yakin),
    "D2_ornek": dict(ornek),
    "D3_boyutlar": {k: dict(v) for k, v in boyut.items()},
    "D4_train_ortalama_rgb": [round(float(x), 4) for x in ort],
    "D4_train_std_rgb": [round(float(x), 4) for x in std],
    "D5_belirsiz_yuzde80_ustu": dict(bel),
    "D6_tek_islemci_okuma_ms": round(okuma * 1000, 1),
    "hash_suresi_sn": round(sure_hash, 1),
}
json.dump(rapor, open(RAPOR, "w"), ensure_ascii=False, indent=1)
print(json.dumps(rapor, ensure_ascii=False, indent=1))
