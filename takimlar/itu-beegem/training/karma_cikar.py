# karma_cikar.py — eğitim kliplerinin bozulmalı (gürültü, bulanıklık, düşük parlaklık) kopyalarından özellik çıkarır.
# Kullanım (takım klasöründe):
#   python training/karma_cikar.py karma <çıktı> --veri <klip klasörü> --bolum train,val --her 3 --turler avuct,iskt
import csv
import os
import sys
import tempfile

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, KOK)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(KOK)
import bozulma          # noqa: E402
import ortak            # noqa: E402
import ozellik_cikar    # noqa: E402


def main():
    tur, cikti = sys.argv[1], sys.argv[2]
    assert tur in bozulma.TURLER and tur != "yok", tur     # temiz özellikler: ozellik/
    ek = sys.argv[3:]
    bolumler, her, turler, kaynak = ["test"], 1, "q90,avuct", os.path.join(KOK, "autsl")
    if "--veri" in ek:
        i = ek.index("--veri"); kaynak = os.path.abspath(ek[i + 1]); del ek[i:i + 2]
    if "--turler" in ek:
        i = ek.index("--turler"); turler = ek[i + 1]; del ek[i:i + 2]
    if "--bolum" in ek:
        i = ek.index("--bolum"); bolumler = ek[i + 1].split(","); del ek[i:i + 2]
    if "--her" in ek:
        i = ek.index("--her"); her = int(ek[i + 1]); del ek[i:i + 2]
    veri = tempfile.mkdtemp(prefix="bozuk_")
    for b in bolumler:
        os.symlink(os.path.join(kaynak, b), os.path.join(veri, b))
    with open(os.path.join(kaynak, "secim.csv"), encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))
    with open(os.path.join(veri, "secim.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        w.writeheader()
        w.writerows([s for s in satirlar if s["bolum"] in bolumler][::her])

    def yuv_kareleri(yol, hedef_fps=None):
        klip = os.path.basename(str(yol)).replace("_color.mp4", "")
        return bozulma.kareler(yol, tur, klip)
    ozellik_cikar.ortak.yuv_kareleri = yuv_kareleri
    assert ozellik_cikar.ortak is ortak
    sys.argv = ["ozellik_cikar.py", veri, cikti, "--gpu", "--turler", turler] + ek
    ozellik_cikar.main()


if __name__ == "__main__":
    main()
