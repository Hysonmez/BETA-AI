"""Tek dizinde hazırlama, eğitim, sınama ve dışa aktarım."""
import argparse
import csv
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

from degerlendir_ablasyon import ablasyon
from disa_aktar import disa_aktar
from egit import egit
from modeller import Algilayici, BOYUTLAR
from veri_hazirla import hazirla, kesinlestir, oku, yaz


def sentetik(kok):
    from open_images import ADLAR, AGAC, ARAC, INSAN, KUTULU, LISANS, OZEL, adresler, ustveri

    def tablo(ad, satirlar):
        yol = kok / ad
        yol.parent.mkdir(parents=True, exist_ok=True)
        with yol.open("w", newline="") as f:
            csv.writer(f).writerows(satirlar)

    adlar = sorted(INSAN | ARAC | OZEL | {"Boy", "Girl", "Vehicle", "Land vehicle", "Night"})
    kod = {ad: f"/m/{i}" for i, ad in enumerate(adlar)}
    for yol in (ADLAR, KUTULU):
        tablo(yol, [("LabelName", "DisplayName"), *((k, ad) for ad, k in kod.items())])

    def dal(ad, *alt):
        return dict(LabelName=kod[ad], Subcategory=list(alt))
    agac = dict(LabelName="kök", Subcategory=[
        dal("Person", dal("Man"), dal("Woman"), dal("Boy"), dal("Girl")),
        dal("Vehicle", dal("Land vehicle", dal("Car", dal("Van"), dal("Limousine")),
                           *(dal(ad) for ad in sorted(ARAC-{"Car", "Van", "Limousine"}))))])
    (kok / AGAC).parent.mkdir(exist_ok=True)
    yaz(kok / AGAC, agac)
    rng = np.random.default_rng(67)
    for j, b in enumerate(("validation", "test", "train")):
        (kok / b).mkdir(exist_ok=True)
        meta = ["ImageID,Subset,OriginalLandingURL,License,AuthorProfileURL,Author,Title,Rotation".split(",")]
        kutu = [("ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,"
                 "IsOccluded,IsTruncated,IsGroupOf,IsDepiction,IsInside").split(",")]
        insan = [["ImageID", "Source", "LabelName", "Confidence"]]
        makine = insan.copy()
        for i in range(14 if j == 2 else 3):
            ad = f"{j*100+i:016x}"
            im = rng.integers(0, 65 if i < 4 else 180, (112, 160, 3), np.uint8)
            x, y = int(rng.integers(5, 75)), int(rng.integers(4, 45))
            cv2.rectangle(im, (x, y), (x+51, y+56), (91, 115, 180), -1)
            cv2.circle(im, tuple(map(int, rng.integers(10, 100, 2))), 17, (145, 110, 129), -1)
            cv2.imwrite(str(kok / b / (ad+".jpg")), im)
            tur = "Car" if i%2 else "Man"
            meta.append([ad, b, f"https://example.org/{ad}", LISANS, "", "örnek "+ad, "", 0])
            kutu.append([ad, "xclick", kod[tur], 1, x/160, (x+51)/160, y/112, (y+56)/112,
                         0, 0, 0, 0, 0])
            insan.extend([[ad, "verification", kod[tur], 1],
                          [ad, "verification", kod["Person" if i%2 else "Vehicle"], 0]])
            if i < 4:
                makine.append([ad, "machine", kod["Night"], .8])
        for ad, satir in zip([*adresler(b), ustveri(b)], [kutu, insan, makine, meta]):
            tablo(ad, satir)


class Komut(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Geçersiz parametre. --yardim ile kullanımı inceleyin.\n")

    def format_help(self):
        return super().format_help().replace("usage:", "Kullanım").replace("options:", "Seçenekler")


def calistir():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    p = Komut(description=__doc__, add_help=False)
    p.add_argument("--yardim", action="help", help="Kullanımı göster")
    p.add_argument("--cikti", required=True, type=Path)
    p.add_argument("--kaynak", type=Path)
    p.add_argument("--duman", action="store_true")
    p.add_argument("--hazirla", action="store_true")
    p.add_argument("--inceleme-onayli", action="store_true")
    p.add_argument("--algilayici", choices=sorted(BOYUTLAR), default="nano")
    p.add_argument("--dakika", type=float, default=150)
    p.add_argument("--parti", type=int, default=12)
    p.add_argument("--isci", type=int, default=2)
    p.add_argument("--tohum", type=int, default=67)
    a = p.parse_args()
    if a.parti < 1 or a.isci < 0 or not 0 < a.dakika < float("inf"):
        p.error("")
    kok = a.cikti
    kok.mkdir(exist_ok=True, parents=True)
    ayar = dict(veri="oidv7", kaynak=str(a.kaynak.resolve()) if a.kaynak else None,
                duman=a.duman, tohum=a.tohum, parti=a.parti, isci=a.isci)
    if a.algilayici != "nano":
        ayar["algilayici"] = a.algilayici
    Algilayici.boyut = a.algilayici
    if (kok / "ayar.json").exists() and oku(kok / "ayar.json") != ayar:
        raise ValueError("Farklı ayarlar için yeni bir çıktı dizini gerekli")
    if not (kok / "ayar.json").exists() and any(p.name not in ("nano.pth", "tiny.pth") for p in kok.iterdir()):
        raise ValueError("Yeni çalışma için boş bir çıktı dizini seçin")
    yaz(kok / "ayar.json", ayar)
    if a.duman:
        torch.set_num_threads(2)
    if not (kok / "manifest.json").exists():
        kaynak = a.kaynak or kok / "kaynak"
        if a.duman:
            if a.kaynak:
                raise ValueError("Duman kipinde dış veri kullanılamaz")
            sentetik(kaynak)
        hazirla(kaynak, kok, a.duman, a.tohum, yerel=bool(a.kaynak))
        if a.inceleme_onayli and not a.duman:
            raise ValueError("Yeni hazırlanan adayları önce inceleyin")
    if a.hazirla:
        print("Veri hazır")
        return
    cihaz = "cpu" if a.duman else "cuda"
    if not a.duman and not torch.cuda.is_available():
        raise RuntimeError("Eğitim için CUDA gerekli")
    tekrar = 50 if a.duman else 1000
    if not (kok / "ablasyon_val.json").exists():
        egit(kok, cihaz, max(.05, .88*a.dakika), a.duman,
             2 if a.duman else a.parti, 0 if a.duman else a.isci, a.tohum)
        ablasyon(kok, "val", cihaz, tekrar)
    if not (kok / "onnx.json").exists():
        disa_aktar(kok)
    if a.inceleme_onayli or a.duman:
        if not any(r["split"] == "test" for r in oku(kok / "manifest.json")):
            kesinlestir(kok, a.duman)
        ablasyon(kok, "test", cihaz, tekrar)
    else:
        print("Test bekliyor. Adayları inceleyip disla.txt dosyasını doldurun.")


if __name__ == "__main__":
    ilk = time.monotonic()
    try:
        calistir()
    finally:
        print(f"Toplam süre {time.monotonic()-ilk:.1f} sn", flush=True)
