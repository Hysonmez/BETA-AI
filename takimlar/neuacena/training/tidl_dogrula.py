#!/usr/bin/env python3
"""Derlenen TIDL artifact'larini x86'da (emulasyon) dener ve float ONNX ile mAP karsilastirir.
~/tidl_env acik, 'source ./setup_env.sh am67a' yapilmis olmali.

  python3 tidl_dogrula.py --cikti ~/tidl_out/yolox_s_lite \
      --resimler ~/veri_rf/test --ann ~/veri_rf/test/_annotations.coco.json --adet 72

Iki kosu yapar: (1) float ONNX, CPU  (2) TIDL 8 bit emulasyonu (karttakiyle ayni sayisal sonuc).
Ikisinin COCO mAP / mAP50'si yakin olmali (8 bit kaybi genelde birkac puan).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import onnxruntime as rt
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tidl_derle import on_isle  # ayni on isleme

SINIFLAR = ["araba", "arama_kurtarma", "insan"]


def kosu(sess, coco, img_ids, klasor, cat_map, esik):
    ad = sess.get_inputs()[0].name
    sonuc, sure = [], []
    for iid in img_ids:
        bilgi = coco.loadImgs(iid)[0]
        x, r = on_isle(os.path.join(klasor, bilgi["file_name"]))
        t = time.time()
        dets, labels = sess.run(None, {ad: x})[:2]
        sure.append(time.time() - t)
        dets = np.asarray(dets).reshape(-1, 5)
        labels = np.asarray(labels).reshape(-1)
        for d, l in zip(dets, labels):
            if d[4] < esik:
                continue
            x1, y1, x2, y2 = (d[:4] / r).tolist()
            sonuc.append({"image_id": iid, "category_id": cat_map[int(l)],
                          "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(d[4])})
    return sonuc, float(np.mean(sure))


def degerlendir(coco, sonuc, img_ids, cat_map):
    if not sonuc:
        return 0.0, 0.0, {}
    dt = coco.loadRes(sonuc)
    e = COCOeval(coco, dt, "bbox")
    e.params.imgIds = img_ids
    e.params.catIds = list(cat_map.values())
    e.evaluate(); e.accumulate(); e.summarize()
    sinif = {}
    for k, cid in enumerate(e.params.catIds):
        p = e.eval["precision"][0, :, k, 0, -1]  # IoU 0.5
        sinif[coco.loadCats(int(cid))[0]["name"]] = float(p[p > -1].mean()) if (p > -1).any() else float("nan")
    return e.stats[0], e.stats[1], sinif


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", required=True, help="tidl_derle.py cikti klasoru")
    ap.add_argument("--resimler", required=True)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--adet", type=int, default=72)
    ap.add_argument("--esik", type=float, default=0.05)
    a = ap.parse_args()

    cikti = os.path.expanduser(a.cikti)
    model = os.path.join(cikti, "model.onnx")
    coco = COCO(os.path.expanduser(a.ann))
    ad2id = {c["name"]: c["id"] for c in coco.loadCats(coco.getCatIds())}
    cat_map = {i: ad2id[n] for i, n in enumerate(SINIFLAR)}  # model cikisi 0,1,2 -> json id
    img_ids = sorted(coco.getImgIds())[: a.adet]

    s_cpu = rt.InferenceSession(model, providers=["CPUExecutionProvider"])
    secenek = {"artifacts_folder": os.path.join(cikti, "artifacts"),
               "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"], "debug_level": 0}
    s_tidl = rt.InferenceSession(model, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                 provider_options=[secenek, {}], sess_options=rt.SessionOptions())

    klasor = os.path.expanduser(a.resimler)
    tablo = {}
    for ad, s in [("float ONNX (CPU)", s_cpu), ("TIDL 8 bit (emulasyon)", s_tidl)]:
        print(f"\n=== {ad} ===")
        sonuc, sure = kosu(s, coco, img_ids, klasor, cat_map, a.esik)
        tablo[ad] = degerlendir(coco, sonuc, img_ids, cat_map) + (len(sonuc),)
    print(f"\n{len(img_ids)} resim, skor esigi {a.esik}")
    print(f"{'':26s} {'mAP50-95':>9s} {'mAP50':>7s}  " + "  ".join(f"{n[:6]:>6s}" for n in SINIFLAR) + "  kutu")
    for ad, (m, m50, sinif, n) in tablo.items():
        print(f"{ad:26s} {m:9.3f} {m50:7.3f}  " + "  ".join(f"{sinif.get(c, float('nan')):6.3f}" for c in SINIFLAR) + f"  {n}")
    print("(sinif sutunlari: AP50; x86 emulasyon suresi karttaki hizi GOSTERMEZ)")
    json.dump({k: {"mAP": v[0], "mAP50": v[1], "sinif_AP50": v[2]} for k, v in tablo.items()},
              open(os.path.join(cikti, "x86_dogrulama.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
