#!/usr/bin/env python3
"""
Küvet fotoğraflarındaki hortumu KLASİK görüntü işlemeyle etiketler (modelden tamamen bağımsız).

Neden klasik yöntem: etiketi modelin kendisi üretirse model kendini ölçmüş olur.
Hortumun iki ayırt edici özelliği var: sık halkaları (yüksek frekanslı doku) ve
zemine göre daha koyu olması. Gölge pürüzsüz, gider tıpası düz metal, kostikler
parlak; üç koşulu birlikte sağlayan tek şey hortum.

Adımlar
  1. Bant geçiren doku haritası (DoG 1.2 / 4.0, mutlak değer, σ7 bulanıklık)
  2. Aday = doku 80. yüzdelik üstü VE düzgünleştirilmiş parlaklık 45. yüzdelik altı
  3. Kapama 21, açma 9; yalnız uzun bileşenler (en/boy > 2,5, boy > kenarın 0,3'ü)
  4. GrabCut ile kenar inceltme (tohum: aday maskesi)
  5. Şerit düzeltme: her sütunda üst ve alt kenara sağlam 4. derece polinom
     (Tukey ağırlıklı); polinomdan sapan çentik ve taşmalar polinomla değiştirilir

Hangi fotoğrafların sete gireceği MODEL ÇALIŞTIRILMADAN, yalnız etiket kalitesine
bakılarak seçilir ve --dahil ile verilir. Çıktıdaki onay tablosu takımın
her kareyi gözle kontrol etmesi içindir.

    python3 kuvet_etiketle.py --girdi kuvet_ham/ --cikti ../kuvet-seti \\
        --dahil 1,2,3,6,7,8,9,11,12,13,14,16,17,18,19,20,22,23,24,25 --tablo onay.jpg
"""
import argparse
import csv
import glob
import os
import sys

import cv2
import numpy as np

GEN = 1008  # çıktı genişliği (4032x3024 → 1008x756)


def doku_haritasi(gri):
    g = gri.astype(np.float32)
    bant = cv2.GaussianBlur(g, (0, 0), 1.2) - cv2.GaussianBlur(g, (0, 0), 4.0)
    return cv2.GaussianBlur(np.abs(bant), (0, 0), 7)


def ham_maske(bgr, doku_yuzdelik=80, koyu_yuzdelik=45):
    H, W = bgr.shape[:2]
    k = cv2.resize(bgr, (GEN, int(H * GEN / W)), interpolation=cv2.INTER_AREA)
    h, w = k.shape[:2]
    gri = cv2.cvtColor(k, cv2.COLOR_BGR2GRAY)
    duz = cv2.divide(gri, cv2.GaussianBlur(gri, (0, 0), 60), scale=128).astype(np.float32)
    doku = doku_haritasi(gri)
    aday = ((doku > np.percentile(doku, doku_yuzdelik)) &
            (duz < np.percentile(duz, koyu_yuzdelik))).astype(np.uint8)
    aday = cv2.morphologyEx(aday, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    aday = cv2.morphologyEx(aday, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, et, ist, _ = cv2.connectedComponentsWithStats(aday)
    secilen = np.zeros_like(aday)
    for j in range(1, n):
        bilesen = (et == j).astype(np.uint8)
        kont, _ = cv2.findContours(bilesen, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        rw, rh = cv2.minAreaRect(kont[0])[1]
        uzun, kisa = max(rw, rh), max(min(rw, rh), 1)
        if ist[j, cv2.CC_STAT_AREA] > 0.004 * h * w and uzun / kisa > 2.5 and uzun > 0.3 * max(h, w):
            secilen |= bilesen
    if secilen.sum() == 0:
        return None, k
    gc = np.full((h, w), cv2.GC_BGD, np.uint8)
    gc[cv2.dilate(secilen, np.ones((25, 25), np.uint8)) > 0] = cv2.GC_PR_BGD
    gc[secilen > 0] = cv2.GC_PR_FGD
    gc[cv2.erode(secilen, np.ones((11, 11), np.uint8)) > 0] = cv2.GC_FGD
    bm, fm = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(k, gc, None, bm, fm, 4, cv2.GC_INIT_WITH_MASK)
    m = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, et, ist, _ = cv2.connectedComponentsWithStats(m)
    tut = np.zeros(n, bool)
    tut[1:] = ist[1:, cv2.CC_STAT_AREA] > 0.004 * h * w
    return tut[et].astype(np.uint8), k


def saglam_polinom(x, y, derece=4, tekrar=8, c=2.5):
    a = np.ones_like(y, dtype=float)
    xn = (x - x.mean()) / (x.std() + 1e-9)
    for _ in range(tekrar):
        p = np.polyfit(xn, y, derece, w=a)
        r = y - np.polyval(p, xn)
        s = 1.4826 * np.median(np.abs(r)) + 1e-6
        u = np.abs(r) / (c * s)
        a = np.where(u < 1, (1 - u ** 2) ** 2, 1e-3)
    return np.polyval(p, xn)


def serit_zarfi(m, tol_oran=0.06):
    h, w = m.shape
    n, et, ist, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return m
    ana = (et == 1 + np.argmax(ist[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    dolu = ana.any(axis=0)
    xs = np.where(dolu)[0]
    ust = ana.argmax(axis=0)[xs].astype(float)
    alt = (h - 1 - ana[::-1].argmax(axis=0))[xs].astype(float)
    tol = max(4.0, tol_oran * np.median(alt - ust) * 2)
    for kenar in (ust, alt):
        f = saglam_polinom(xs.astype(float), kenar)
        kenar[:] = np.where(np.abs(kenar - f) > tol, f, kenar)
    k = 9
    duz = np.ones(2 * k + 1) / (2 * k + 1)
    ust = np.convolve(np.pad(ust, k, mode="edge"), duz, "same")[k:-k]
    alt = np.convolve(np.pad(alt, k, mode="edge"), duz, "same")[k:-k]
    yeni = np.zeros_like(m)
    for x, u, a in zip(xs, ust, alt):
        yeni[max(0, int(round(u))):min(h, int(round(a)) + 1), x] = 1
    return yeni


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--girdi", required=True, help="ham fotoğraf klasörü")
    ap.add_argument("--cikti", required=True, help="oluşturulacak set klasörü (boş olmalı)")
    ap.add_argument("--dahil", required=True, help="sete girecek fotoğraf numaraları, 1'den başlar")
    ap.add_argument("--tablo", default=None, help="onay tablosu (jpg)")
    a = ap.parse_args()

    dosyalar = sorted(sum((glob.glob(os.path.join(a.girdi, u)) for u in ("*.JPG", "*.jpg", "*.jpeg", "*.png")), []))
    dahil = [int(x) for x in a.dahil.split(",") if x.strip()]
    if not dosyalar or max(dahil) > len(dosyalar):
        sys.exit(f"HATA: {len(dosyalar)} fotoğraf bulundu, --dahil en çok {max(dahil)}")
    if os.path.isdir(a.cikti) and os.listdir(a.cikti):
        sys.exit(f"HATA: {a.cikti} boş değil; üzerine yazmıyoruz")
    for alt in ("goruntuler", "maskeler"):
        os.makedirs(os.path.join(a.cikti, alt), exist_ok=True)
    with open(os.path.join(a.cikti, "siniflar.txt"), "w") as f:
        f.write("arka_plan\nboru\n")

    pan, satirlar = [], []
    for j, no in enumerate(dahil, 1):
        m, k = ham_maske(cv2.imread(dosyalar[no - 1]))
        if m is None:
            sys.exit(f"HATA: foto {no} için maske üretilemedi; --dahil listesinden çıkar")
        m = serit_zarfi(m)
        ad = f"ornek_{j:03d}"
        cv2.imwrite(os.path.join(a.cikti, "goruntuler", ad + ".jpg"), k, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(os.path.join(a.cikti, "maskeler", ad + ".png"), m)
        satirlar.append((ad, os.path.basename(dosyalar[no - 1]), no, round(100 * m.mean(), 2)))
        if a.tablo:
            dolgu = np.zeros_like(k)
            dolgu[:] = (255, 107, 47)
            o = np.where(m[..., None] > 0, (0.6 * k + 0.4 * dolgu).astype(np.uint8), k)
            kont, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(o, kont, -1, (0, 255, 255), 2)
            cv2.putText(o, f"{j:02d}  (foto {no:02d})", (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                        (0, 255, 255), 3, cv2.LINE_AA)
            pan.append(cv2.resize(o, (480, 360)))

    with open(os.path.join(a.cikti, "kaynak_eslesme.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ornek", "kaynak_dosya", "foto_no", "boru_yuzde"])
        w.writerows(satirlar)
    if a.tablo:
        while len(pan) % 4:
            pan.append(np.zeros_like(pan[0]))
        cv2.imwrite(a.tablo, np.vstack([np.hstack(pan[i:i + 4]) for i in range(0, len(pan), 4)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{len(satirlar)} kare yazıldı → {a.cikti}; ortalama boru alanı "
          f"%{np.mean([s[3] for s in satirlar]):.1f}")


if __name__ == "__main__":
    main()
