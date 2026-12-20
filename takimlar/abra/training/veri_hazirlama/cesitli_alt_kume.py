"""Bir CVAT paketinden (goruntuler/ + on_etiket zip + secim.json) en farklı N kareyi seçip yeni bir pakete kopyalar.

Benzerlik ölçüsü: küçültülmüş renkli kare (16x10) + modelin sınıf oranları (x3 ağırlıklı).
Seçim: en uzak nokta örneklemesi (her adımda seçilenlere en az benzeyen kare eklenir). İlk kare: paketin ilk karesi.
Kaynak paket değişmez.

Kullanım: python cesitli_alt_kume.py <kaynak_paket> <hedef_paket> [--n 100]
"""
import argparse
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

SINIF = ["yaya_zemini", "arac_yolu", "dogal_zemin", "su_camur", "kaldirim_kenari_basamak", "cukur", "engel",
         "gokyuzu_diger"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kaynak")
    ap.add_argument("hedef")
    ap.add_argument("--n", type=int, default=100)
    arg = ap.parse_args()
    kaynak, hedef = Path(arg.kaynak), Path(arg.hedef)
    if hedef.exists():
        raise SystemExit(f"hedef zaten var: {hedef}")

    secim = json.loads((kaynak / "secim.json").read_text())
    oranlar = {s["ad"]: [s[k] for k in SINIF] for s in secim["secilen"]}
    adlar = sorted(p.stem for p in (kaynak / "goruntuler").glob("*.jpg"))
    oz = []
    for ad in adlar:
        kucuk = np.asarray(Image.open(kaynak / "goruntuler" / f"{ad}.jpg").convert("RGB").resize((16, 10)),
                           np.float32).ravel() / 255.0
        oz.append(np.concatenate([kucuk / np.sqrt(kucuk.size), 3 * np.asarray(oranlar[ad], np.float32)]))
    oz = np.stack(oz)

    secilen = [0]
    uzak = np.linalg.norm(oz - oz[0], axis=1)
    while len(secilen) < min(arg.n, len(adlar)):
        i = int(uzak.argmax())
        secilen.append(i)
        uzak = np.minimum(uzak, np.linalg.norm(oz - oz[i], axis=1))
    secilen = sorted(secilen)
    sec_adlar = [adlar[i] for i in secilen]

    (hedef / "goruntuler").mkdir(parents=True)
    for ad in sec_adlar:
        shutil.copy2(kaynak / "goruntuler" / f"{ad}.jpg", hedef / "goruntuler" / f"{ad}.jpg")
    with zipfile.ZipFile(kaynak / "on_etiket_segmentation_mask.zip") as zk, \
            zipfile.ZipFile(hedef / "on_etiket_segmentation_mask.zip", "w") as zh:
        zh.writestr("labelmap.txt", zk.read("labelmap.txt"))
        for ad in sec_adlar:
            zh.writestr(f"SegmentationClass/{ad}.png", zk.read(f"SegmentationClass/{ad}.png"))
        zh.writestr("ImageSets/Segmentation/default.txt", "\n".join(sec_adlar) + "\n")

    ort_hepsi = np.mean([oranlar[a] for a in adlar], 0)
    ort_secilen = np.mean([oranlar[a] for a in sec_adlar], 0)
    (hedef / "secim.json").write_text(json.dumps({
        "kaynak_paket": str(kaynak), "yontem": "en uzak nokta örneklemesi (16x10 renk + 3x sınıf oranı)",
        "n": len(sec_adlar), "secilen": sec_adlar}, indent=1, ensure_ascii=False))
    print(f"{len(sec_adlar)} / {len(adlar)} kare seçildi -> {hedef}")
    print(f"{'sınıf':26s} {'378 kare':>9s} {'seçilen':>9s}")
    for k, a, b in zip(SINIF, ort_hepsi, ort_secilen):
        print(f"{k:26s} {a * 100:8.1f}% {b * 100:8.1f}%")
    araliklar = np.diff([int(a.rsplit("_", 1)[1]) for a in sec_adlar])
    print(f"seçilen kareler arası kaynak kare farkı: en az {araliklar.min()}, ortalama {araliklar.mean():.0f}, "
          f"en çok {araliklar.max()}")


if __name__ == "__main__":
    main()
