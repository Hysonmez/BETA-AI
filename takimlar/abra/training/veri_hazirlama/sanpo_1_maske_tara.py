"""SANPO adım 1: insan etiketli (HUMAN_ANNOTATED) karelerin maskelerini indirir,
hedef şemaya çevirir ve her karenin sınıf histogramını çıkarır.

Çıktı: <kok>/sanpo/maskeler_ham/<oturum>__<kamera>__<kare>.png (hedef şema, 1/4 boyut)
       <kok>/sanpo/kareler.jsonl  (her satır bir kare: oturum, kamera, kare, bölüm, histogram)
"""
import concurrent.futures as cf
import io
import json
import os
import sys
import time
import urllib.request

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from siniflar import SANPO_LUT, histogram  # noqa: E402

BASE = "https://storage.googleapis.com/gresearch/sanpo_dataset/v0/sanpo-real"
KOK = sys.argv[1]
SCAN = sys.argv[2]  # scan.json (hangi oturumda maske var)
os.makedirs(f"{KOK}/sanpo/maskeler_ham", exist_ok=True)


def get(url, tries=5):
    for i in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=60).read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def is_listesi():
    isler = []
    for r in json.load(open(SCAN)):
        for cam in ("camera_head", "camera_chest"):
            if not r[f"{cam}_seg"]:
                continue
            t = json.loads(get(f"{BASE}/{r['id']}/{cam}/left/frame_segmentation_annotation_type.json"))
            for k, v in t.items():
                if v == "HUMAN_ANNOTATED":
                    isler.append((r["id"], cam, int(k), r["split"]))
    return isler


def isle(job):
    sid, cam, k, split = job
    out = f"{KOK}/sanpo/maskeler_ham/{sid}__{cam}__{k:06d}.png"
    if os.path.exists(out):
        m = np.array(Image.open(out))
    else:
        raw = get(f"{BASE}/{sid}/{cam}/left/segmentation_masks/{k:06d}.png")
        sem = np.array(Image.open(io.BytesIO(raw)))[..., 0]
        # 1/4 boyutta saklanır, yalnızca seçim istatistiği için
        small = Image.fromarray(SANPO_LUT[sem]).resize((552, 310), Image.NEAREST)
        small.save(out)
        m = np.array(small)
    return {"oturum": sid, "kamera": cam, "kare": k, "bolum": split, "hist": histogram(m)}


if __name__ == "__main__":
    isler = is_listesi()
    print("insan etiketli kare:", len(isler), flush=True)
    done = 0
    with open(f"{KOK}/sanpo/kareler.jsonl", "w") as f, cf.ThreadPoolExecutor(48) as ex:
        for r in ex.map(isle, isler):
            f.write(json.dumps(r) + "\n")
            done += 1
            if done % 1000 == 0:
                print(done, flush=True)
    print("bitti", done)
