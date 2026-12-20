#!/usr/bin/env python3
"""
Yarismanin istedigi test-seti/ klasorunu olusturur.

Bicim (dokumantasyondaki "Segmentasyon" bolumu):
    test-seti/
      siniflar.txt      0. satir arka_plan, 1. satir boru
      goruntuler/       ornek_001.jpg ...
      maskeler/         ornek_001.png ...

  - Maskeler TEK KANALLI 8 bit PNG, goruntuyle ayni boyutta,
    her pikselin degeri sinif numarasi (0 ya da 1).
  - Dosya adlarinda yalniz kucuk harf, rakam, - ve _ var.

Bolme veri.py'den cagriliyor, yani egitimdeki bolmenin AYNISI.
Buraya giren kareleri model hic gormedi: egitim ve dogrulamanin
disinda, aralarinda da tampon var.

Kullanim:
    python3 test_seti_olustur.py --veri ~/Downloads/SubPipeMini/SubPipeMini/DATA/Segmentation
"""
import argparse, csv, os, shutil
import numpy as np
from PIL import Image

from veri import ciftleri_bul, zamansal_bol, maske_oku, SINIFLAR

ATIF = (
    "SubPipe is a public dataset of a submarine outfall pipeline, property of "
    "Oceanscan-MST. This dataset was acquired with a Light Autonomous Underwater "
    "Vehicle by Oceanscan-MST, within the scope of Challenge Camp 1 of the "
    "H2020 REMARO project.\n"
    "Lisans: CC BY 4.0   https://zenodo.org/records/12666132\n"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True, help="Segmentation klasoru")
    ap.add_argument("--cikti", default="test-seti")
    ap.add_argument("--tampon", type=int, default=20)
    ap.add_argument("--en-fazla", type=int, default=500,
                    help="sartname 500 oneriyor")
    ap.add_argument("--boyut", type=int, default=0,
                    help="0 = orijinal cozunurluk korunur")
    a = ap.parse_args()

    ciftler = ciftleri_bul(a.veri)
    if not ciftler:
        raise SystemExit(f"veri yok: {a.veri}")
    b = zamansal_bol(ciftler, tampon=a.tampon)
    test = b["test"]
    if not test:
        raise SystemExit("test bolumu bos")
    if len(test) > a.en_fazla:
        adim = len(test) / a.en_fazla
        test = [test[int(i * adim)] for i in range(a.en_fazla)]

    g_dizin = os.path.join(a.cikti, "goruntuler")
    m_dizin = os.path.join(a.cikti, "maskeler")
    for d in (g_dizin, m_dizin):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)

    with open(os.path.join(a.cikti, "siniflar.txt"), "w") as f:
        f.write("\n".join(SINIFLAR) + "\n")

    eslesme = []
    toplam_boru = toplam_piksel = 0
    bos_kare = 0

    for i, (t, ip, lp) in enumerate(test, 1):
        ad = f"ornek_{i:03d}"
        im = Image.open(ip).convert("RGB")
        m = maske_oku(lp)

        if a.boyut:
            im = im.resize((a.boyut, a.boyut), Image.BILINEAR)
            m = np.array(Image.fromarray(m).resize((a.boyut, a.boyut),
                                                   Image.NEAREST))
        elif m.shape[::-1] != im.size:
            m = np.array(Image.fromarray(m).resize(im.size, Image.NEAREST))

        im.save(os.path.join(g_dizin, ad + ".jpg"), quality=95)
        # TEK KANALLI 8 bit, piksel degeri = sinif numarasi
        Image.fromarray(m.astype(np.uint8), mode="L").save(
            os.path.join(m_dizin, ad + ".png"))

        boru = int((m == 1).sum())
        toplam_boru += boru
        toplam_piksel += m.size
        if boru == 0:
            bos_kare += 1
        eslesme.append((ad, os.path.basename(ip), f"{t:.3f}"))

    with open(os.path.join(a.cikti, "kaynak_eslesme.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ornek", "kaynak_dosya", "zaman_damgasi"])
        w.writerows(eslesme)

    with open(os.path.join(a.cikti, "kaynak.txt"), "w") as f:
        f.write(ATIF)

    def kb(d):
        return sum(os.path.getsize(os.path.join(d, x))
                   for x in os.listdir(d)) / 1048576.0

    print(f"toplam kare         : {len(ciftler)}")
    print(f"  egitim            : {len(b['egitim'])}")
    print(f"  dogrulama         : {len(b['dogrulama'])}")
    print(f"  tampona atilan    : {b['atilan']}")
    print(f"  TEST (bu klasor)  : {len(test)}")
    print(f"\nsiniflar            : {', '.join(SINIFLAR)}")
    print(f"boru piksel orani   : %{toplam_boru / toplam_piksel * 100:.1f}")
    print(f"borusuz kare        : {bos_kare}/{len(test)}")
    print(f"\ngoruntuler          : {kb(g_dizin):.1f} MB")
    print(f"maskeler            : {kb(m_dizin):.1f} MB")

    ornek = Image.open(os.path.join(m_dizin, "ornek_001.png"))
    print(f"\nmaske denetimi      : kip={ornek.mode}  boyut={ornek.size}  "
          f"degerler={sorted(np.unique(np.array(ornek)))}")
    if ornek.mode != "L":
        print("  DIKKAT: maske tek kanalli degil")
    print(f"\nyazildi: {a.cikti}/")


if __name__ == "__main__":
    main()
