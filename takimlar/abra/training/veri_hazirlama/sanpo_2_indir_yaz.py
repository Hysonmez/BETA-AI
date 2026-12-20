"""SANPO adım 2: secim.jsonl'deki kareler için RGB + maske + derinliği indirir,
hedef şemaya çevirir ve çıktı veri setine yazar."""
import concurrent.futures as cf
import gzip
import io
import json
import os
import sys
import time
import urllib.request

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import kayit_ekle, yaz  # noqa: E402
from siniflar import SANPO_LUT  # noqa: E402

BASE = "https://storage.googleapis.com/gresearch/sanpo_dataset/v0/sanpo-real"
SECIM, CIKTI = sys.argv[1], sys.argv[2]
KAYIT = f"{CIKTI}/meta/kayitlar_sanpo.jsonl"
os.makedirs(f"{CIKTI}/meta", exist_ok=True)


def get(url, tries=6):
    for i in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=120).read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if i == tries - 1:
                raise
        except Exception:
            if i == tries - 1:
                raise
        time.sleep(3 * (i + 1))


def isle(r):
    sid, cam, k = r["oturum"], r["kamera"], r["kare"]
    cam_kisa = "bas" if cam == "camera_head" else "gogus"
    ad = f"sanpo_{sid[:12].replace('-', 'x')}_{cam_kisa}_{k:06d}"
    bolum = "train" if r["bolum"] == "train" else "val"
    if os.path.exists(f"{CIKTI}/masks/{bolum}/{ad}.png"):
        return None
    p = f"{BASE}/{sid}/{cam}/left"
    rgb = np.array(Image.open(io.BytesIO(get(f"{p}/video_frames/{k:06d}.png"))).convert("RGB"))
    sem = np.array(Image.open(io.BytesIO(get(f"{p}/segmentation_masks/{k:06d}.png"))))[..., 0]
    if sem.max() > 30:
        raise ValueError(f"{ad}: beklenmeyen SANPO sınıfı {sem.max()}")
    maske = SANPO_LUT[sem]
    derinlik = None
    raw = get(f"{p}/depth_maps/{k:06d}.float16.gz")
    if raw is not None:
        d = np.frombuffer(gzip.decompress(raw), "<f2")
        h, w = int(d[0]), int(d[1])
        derinlik = d[2:2 + h * w].reshape(h, w).astype(np.float32)
    kayit = yaz(CIKTI, bolum, ad, rgb, maske, derinlik, kaynak_maske=sem)
    kayit.update({"kaynak": "SANPO", "lisans": "CC BY 4.0", "oturum": sid, "kamera": cam,
                  "kare": k, "etiket_turu": "HUMAN_ANNOTATED"})
    return kayit


if __name__ == "__main__":
    secim = [json.loads(line) for line in open(SECIM)]
    print("seçilen:", len(secim), flush=True)
    n = 0
    with cf.ThreadPoolExecutor(int(os.environ.get("ISCI", "24"))) as ex:
        for kayit in ex.map(isle, secim):
            n += 1
            if kayit:
                kayit_ekle(KAYIT, kayit)
            if n % 250 == 0:
                print(n, flush=True)
    print("bitti", n)
