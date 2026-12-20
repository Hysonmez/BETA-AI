"""GOOSE adım 2: seçilen karelerin RGB (vis) görüntüsünü zip'ten uzaktan okur,
yerel hedef maskesiyle birlikte çıktı veri setine yazar. Derinlik yok."""
import concurrent.futures as cf
import io
import json
import os
import re
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import kayit_ekle, yaz  # noqa: E402
from siniflar import goose_lut  # noqa: E402
from uzak_zip import dosya_oku, uzak_zip  # noqa: E402

SECIM, KOK, CIKTI = sys.argv[1], sys.argv[2], sys.argv[3]
URL = {s: f"https://goose-dataset.de/storage/goose_2d_{s}.zip" for s in ("train", "val")}
KAYIT = f"{CIKTI}/meta/kayitlar_goose.jsonl"
os.makedirs(f"{CIKTI}/meta", exist_ok=True)
LUT, _ = goose_lut(open(f"{KOK}/goose/label_mapping.csv").read().splitlines()[1:])
# Doğrulama için tam sekanslar ayırıyoruz. r["bolum"] kaynak ZIP dosyasını belirtir.
VAL_SEKANS = {
    "2022-11-29_campus_rain_2", "2022-10-14_hohenbrunn_feldwege_waldwege",
    "2023-05-17_neubiberg_sunny", "2022-09-21_garching_uebungsplatz_2",
}
KIMLIK = re.compile(r"^images/(.*__\d+_\d+)_.*_vis\.png$")
INFO = {}
for s, u in URL.items():
    INFO[s] = {}
    for zi in uzak_zip(u).infolist():
        m = KIMLIK.match(zi.filename)
        if m:
            INFO[s][m.group(1)] = zi


def isle(r):
    ad = "goose_" + r["ad"]
    zip_bolum = r["bolum"]
    bolum = "val" if r["sekans"] in VAL_SEKANS else "train"
    if os.path.exists(f"{CIKTI}/masks/{bolum}/{ad}.png"):
        return None
    kimlik = r["goruntu"][len("images/"):-len("_vis.png")]
    zi = INFO[zip_bolum][kimlik]
    rgb = np.array(Image.open(io.BytesIO(dosya_oku(URL[zip_bolum], zi))).convert("RGB"))
    ham = np.array(Image.open(f"{KOK}/goose/ham_maskeler/{r['ad']}.png"))
    kayit = yaz(CIKTI, bolum, ad, rgb, LUT[ham], None, kaynak_maske=ham)
    kayit.update({"kaynak": "GOOSE", "lisans": "CC BY-SA 4.0", "sekans": r["sekans"],
                  "etiket_turu": "HUMAN_ANNOTATED"})
    return kayit


if __name__ == "__main__":
    secim = [json.loads(line) for line in open(SECIM)]
    print("seçilen:", len(secim), flush=True)
    n = 0
    with cf.ThreadPoolExecutor(16) as ex:
        for kayit in ex.map(isle, secim):
            n += 1
            if kayit:
                kayit_ekle(KAYIT, kayit)
            if n % 250 == 0:
                print(n, flush=True)
    print("bitti", n)
