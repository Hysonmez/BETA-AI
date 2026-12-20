"""Bir model kontrol noktasını herhangi bir COCO biçimli sette ölçer (genelleme testi).

Kullanım:
  .venv/bin/python egitim/olc.py egitim/cikti/fred_v1/en_iyi.pth veri/dut/det_test/test test.json img [--boyut 640]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import model_agirliktan, yolox_lite, yolox_nano_lite  # noqa: E402

from yolox.data import COCODataset, ValTransform  # noqa: E402
from yolox.utils import postprocess  # noqa: E402


@torch.no_grad()
def olc(agirlik: Path, kok: Path, json_adi: str, resim_klasoru: str, boyut: int = 640, model=None) -> dict:
    """Kontrol noktasını bir COCO setinde ölçer; mAP değerlerini ve Mac'teki süreyi döndürür."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    cihaz = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if model is None:
        model = model_agirliktan(torch.load(agirlik, map_location="cpu", weights_only=False)["model"])
    m = model.to(cihaz).eval()
    ds = COCODataset(str(kok), json_adi, name=resim_klasoru, img_size=(boyut, boyut),
                     preproc=ValTransform(legacy=False))
    sonuc, sure = [], []
    for i in range(len(ds)):
        img, _, info, iid = ds[i]
        b = time.perf_counter()
        out = postprocess(m(torch.from_numpy(img)[None].float().to(cihaz)).cpu(), 1, 0.001, 0.65)[0]
        sure.append(time.perf_counter() - b)
        if out is None:
            continue
        r = min(boyut / info[0], boyut / info[1])
        for x1, y1, x2, y2, obj, cls, _ in out.numpy():
            sonuc.append({"image_id": int(iid), "category_id": 1, "score": float(obj * cls),
                          "bbox": [float(x1 / r), float(y1 / r), float((x2 - x1) / r), float((y2 - y1) / r)]})
    gt = COCO(str(kok / "annotations" / json_adi))
    ev = COCOeval(gt, gt.loadRes(sonuc), "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {"mAP50": float(ev.stats[1]), "mAP50_95": float(ev.stats[0]), "mAP50_kucuk": float(ev.stats[3]),
            "ms_goruntu": 1000 * float(np.mean(sure))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("agirlik", type=Path)
    ap.add_argument("kok", type=Path)
    ap.add_argument("json")
    ap.add_argument("resim_klasoru")
    ap.add_argument("--boyut", type=int, default=640)
    a = ap.parse_args()
    r = olc(a.agirlik, a.kok, a.json, a.resim_klasoru, a.boyut)
    print(f"\nmAP@0.5 = {r['mAP50']:.3f}   mAP@0.5:0.95 = {r['mAP50_95']:.3f}   küçük nesne mAP = {r['mAP50_kucuk']:.3f}   "
          f"{r['ms_goruntu']:.1f} ms/görüntü (Mac)")


if __name__ == "__main__":
    main()
