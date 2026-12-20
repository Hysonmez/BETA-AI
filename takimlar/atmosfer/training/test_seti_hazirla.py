"""test-seti/ klasörünü UAV-Anti-UAV Test bölümünden hazırlar.

Seçim kuralı sabittir ve sonuca bakılmadan verilmiştir: Test bölümünün 420 videosu ad sırasına
dizilir, sabit tohumla (20261220) karıştırılır ve sırayla şu iki koşulu sağlayan ilk 12 video
alınır: hedef ilk karede görünür ve ilk kutu en az 4x4 px (takipçi başlatılabilsin). Her
videonun ilk 900 karesi (30 sn) kullanılır; jürinin süre sınırı (1800 sn) içinde kalmak için.

Dedektör yalnız Train bölümünde eğitildi; seçici Test bölümünün BU 12 VİDEO DIŞINDAKİ videolarında
eğitilir (secici_veri.py bu listeyi okur). Böylece test videolarının hiçbiri eğitimde yoktur.

Video kesme yeniden kodlamadan yapılır (ffmpeg -c copy): kareler kaynaktakiyle bit bit aynıdır.

Kullanım:
  python test_seti_hazirla.py --kaynak <UAV-Anti-UAV/Test> --cikis ../test-seti --ffmpeg <ffmpeg>
"""
import argparse
import random
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

TOHUM = 20261220
ADET = 12
EN_COK_KARE = 900
PAY = 30          # B-karelerinin başvurduğu kareler kesilmesin diye fazladan kopyalanan paket


def gt_oku(dosya):
    satirlar = []
    for satir in open(dosya):
        p = [q for q in satir.replace("\t", ",").replace(" ", ",").strip().split(",") if q]
        satirlar.append([float(q) for q in p[:4]] if len(p) >= 4 else [0.0, 0.0, 0.0, 0.0])
    return np.nan_to_num(np.array(satirlar))


def secim(kaynak):
    videolar = sorted(p.name for p in kaynak.iterdir() if p.is_dir())
    random.Random(TOHUM).shuffle(videolar)
    secilen = []
    for v in videolar:
        d = kaynak / v
        gt = gt_oku(d / "groundtruth_rect.txt")
        yok = np.loadtxt(d / "absent.txt", ndmin=1).astype(int)
        if yok[0] != 0 or gt[0][2] < 4 or gt[0][3] < 4:
            continue
        secilen.append(v)
        if len(secilen) == ADET:
            break
    return secilen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", required=True)
    ap.add_argument("--cikis", required=True)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    a = ap.parse_args()
    kaynak, cikis = Path(a.kaynak), Path(a.cikis)
    (cikis / "girdi").mkdir(parents=True, exist_ok=True)
    (cikis / "hedef").mkdir(parents=True, exist_ok=True)

    secilen = secim(kaynak)
    ozet = []
    for v in secilen:
        d = kaynak / v
        ad = "uav_" + v.split("_")[-1]
        gt = gt_oku(d / "groundtruth_rect.txt")
        yok = np.loadtxt(d / "absent.txt", ndmin=1).astype(int)
        n = min(len(gt), len(yok), EN_COK_KARE)
        mp4 = next(d.glob("*.mp4"))
        hedef_mp4 = cikis / "girdi" / f"{ad}.mp4"
        kap = cv2.VideoCapture(str(mp4))
        toplam = int(kap.get(cv2.CAP_PROP_FRAME_COUNT))
        g, h = int(kap.get(3)), int(kap.get(4))
        ok, ilk_kaynak = kap.read()
        kap.release()
        if toplam <= n + PAY:
            shutil.copyfile(mp4, hedef_mp4)
        else:
            subprocess.run([a.ffmpeg, "-y", "-loglevel", "error", "-i", str(mp4), "-map", "0:v:0",
                            "-frames:v", str(n + PAY), "-c", "copy", "-an", str(hedef_mp4)], check=True)
        # doğrulama: ilk kare aynı ve en az n kare çözülebiliyor
        kap = cv2.VideoCapture(str(hedef_mp4))
        ok, ilk = kap.read()
        assert ok and np.array_equal(ilk, ilk_kaynak), f"{ad}: ilk kare kaynaktan farklı"
        sayi = 1
        while sayi < n and kap.read()[0]:
            sayi += 1
        kap.release()
        assert sayi >= n, f"{ad}: {sayi} kare çözüldü, {n} gerekiyordu"
        gor = (yok[:n] == 0) & (gt[:n, 2] > 0) & (gt[:n, 3] > 0)
        with open(cikis / "hedef" / f"{ad}.txt", "w") as f:
            for (x, y, w, hh), o in zip(gt[:n], gor):
                f.write("%.1f,%.1f,%.1f,%.1f,%d\n" % (x, y, w, hh, int(o)))
        boy = np.maximum(gt[:n, 2], gt[:n, 3])[gor]
        ozet.append((ad, v, n, f"{g}x{h}", int(gor.sum()), float(np.median(boy)) if len(boy) else 0.0,
                     hedef_mp4.stat().st_size / 1e6))
        print("%s  %-26s %4d kare  %s  görünür %4d  ortanca boy %.0f px  %.1f MB" % ozet[-1])

    with open(cikis / "liste.csv", "w") as f:
        f.write("ad,kaynak_video,kare,cozunurluk,gorunur_kare,ortanca_boy_px,boyut_mb\n")
        for r in ozet:
            f.write("%s,%s,%d,%s,%d,%.1f,%.2f\n" % r)
    print("toplam %d kare, %.1f MB" % (sum(r[2] for r in ozet), sum(r[6] for r in ozet)))


if __name__ == "__main__":
    main()
