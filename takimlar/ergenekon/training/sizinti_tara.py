#!/usr/bin/env python3
"""Test bölümündeki görüntülerin eğitim/doğrulama bölümüne sızıp sızmadığını tarar (yalnızca okur).

İki ölçüt:
  1. Yakın kopya: 64 bitlik fark özeti (dHash); test görüntüsü ve aynalanmış hali, train+valid'deki
     herhangi bir görüntüye Hamming uzaklığı <= --esik ise "kopya".
  2. Aynı kaynak grubu: aynı videonun kareleri (..._mp4_400, ...mp4-0017, WhatsApp ..._out0011) ya da
     aynı dakikada çekilmiş zaman damgalı kareler; grup train/valid'de de varsa "grup".

  python sizinti_tara.py <veri kökü: images/{train,valid,test}> <çıktı.csv> [--esik 8] [--is 12]
"""
import argparse
import csv
import re
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RF = re.compile(r"_(?:jpg|jpeg|png|webp|bmp)\.rf\.[A-Za-z0-9]+$", re.I)


def ozgun_ad(stem):
    """'d2_xxx_jpg.rf.HASH' -> ('d2', 'xxx')"""
    kaynak, _, kalan = stem.partition("_")
    return kaynak, RF.sub("", kalan)


def grup(kaynak, ad):
    m = re.match(r"(.+?)[-_ ]mp4[-_ ]\d+", ad)
    if m:
        return f"{kaynak}:video:{m.group(1)}"
    m = re.match(r"(WhatsApp-Video-.+?)_out\d+", ad)
    if m:
        return f"{kaynak}:video:{m.group(1)}"
    m = re.match(r"[A-Za-z]+_(\d{12})\d*", ad)
    if m:
        return f"{kaynak}:dakika:{m.group(1)}"
    return None


def dhash(yol):
    im = cv2.imread(str(yol), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if im is None:
        return None
    k = cv2.resize(im, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bit = (k[:, 1:] > k[:, :-1]).flatten()
    bit_ayna = (k[:, ::-1][:, 1:] > k[:, ::-1][:, :-1]).flatten()
    return np.packbits(bit).view(">u8")[0], np.packbits(bit_ayna).view(">u8")[0]


def hamming_min(sorgu, havuz):
    """sorgu: (N,) uint64, havuz: (M,) uint64 -> her sorgu için en küçük Hamming uzaklığı."""
    sonuc = np.full(len(sorgu), 64, dtype=np.int64)
    havuz8 = havuz.view(np.uint8).reshape(-1, 8)
    for i in range(0, len(sorgu), 64):
        x = np.bitwise_xor(sorgu[i:i + 64, None], havuz[None, :])  # (b, M)
        bits = np.unpackbits(x.view(np.uint8).reshape(x.shape[0], -1, 8), axis=2).sum(axis=2)
        sonuc[i:i + 64] = bits.min(axis=1)
    del havuz8
    return sonuc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kok")
    ap.add_argument("cikti")
    ap.add_argument("--esik", type=int, default=8)
    ap.add_argument("--is", dest="is_sayisi", type=int, default=12)
    a = ap.parse_args()
    kok = Path(a.kok)

    bolum = {}
    for b in ("train", "valid", "test"):
        bolum[b] = sorted(p for p in (kok / "images" / b).iterdir() if p.suffix.lower() in UZANTILAR)
    with Pool(a.is_sayisi) as havuz:
        ozet = {b: havuz.map(dhash, bolum[b], chunksize=64) for b in bolum}

    egitim_h = np.array([h[0] for b in ("train", "valid") for h in ozet[b] if h is not None], dtype=np.uint64)
    egitim_grup = Counter()
    for b in ("train", "valid"):
        for p in bolum[b]:
            g = grup(*ozgun_ad(p.stem))
            if g:
                egitim_grup[g] += 1

    test = [(p, h) for p, h in zip(bolum["test"], ozet["test"]) if h is not None]
    d_normal = hamming_min(np.array([h[0] for _, h in test], dtype=np.uint64), egitim_h)
    d_ayna = hamming_min(np.array([h[1] for _, h in test], dtype=np.uint64), egitim_h)

    # Test bölümünün kendi içindeki yakın kopyalar (aynı sahne birden çok kez seçilmesin)
    test_h = np.array([h[0] for _, h in test], dtype=np.uint64)

    satirlar = []
    kaynak_say = defaultdict(Counter)
    for (p, _), dn, da in zip(test, d_normal, d_ayna):
        kaynak, ad = ozgun_ad(p.stem)
        g = grup(kaynak, ad)
        etiket = kok / "labels" / "test" / (p.stem + ".txt")
        kutu = sum(1 for s in etiket.read_text(errors="replace").splitlines() if s.strip()) if etiket.exists() else 0
        kopya = int(min(dn, da) <= a.esik)
        grup_sizinti = int(bool(g) and egitim_grup[g] > 0)
        satirlar.append({"dosya": p.name, "kaynak": kaynak, "grup": g or "", "min_hamming": int(min(dn, da)),
                         "kopya": kopya, "grup_sizinti": grup_sizinti, "kutu": kutu})
        s = kaynak_say[kaynak]
        s["toplam"] += 1
        s["kopya"] += kopya
        s["grup"] += grup_sizinti
        s["temiz"] += int(not kopya and not grup_sizinti and kutu > 0)
    with open(a.cikti, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows(satirlar)

    print(f"train+valid özet: {len(egitim_h)}, test: {len(test)}, eşik: Hamming <= {a.esik}")
    print(f"{'kaynak':<7}{'toplam':>8}{'kopya':>8}{'grup':>8}{'temiz(kutulu)':>15}")
    for k in sorted(kaynak_say):
        s = kaynak_say[k]
        print(f"{k:<7}{s['toplam']:>8}{s['kopya']:>8}{s['grup']:>8}{s['temiz']:>15}")
    dag = Counter(min(int(r['min_hamming']), 20) for r in satirlar)
    print("en küçük Hamming dağılımı (20 = 20+):", dict(sorted(dag.items())))
    print(f"test içi özet sayısı: {len(test_h)}, benzersiz: {len(set(test_h.tolist()))}")


if __name__ == "__main__":
    main()
