"""src/degerlendir.py'deki mAP@0.5 hesabını pycocotools ile karşılaştırır (host).
Kullanım: python map_dogrula.py --model m.onnx --test-seti ../test-seti [--n 100]
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../src'))
from tespit import Tespitci  # noqa: E402
from degerlendir import yolo_oku, ap_hesapla  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--test-seti', required=True)
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--artifacts', default=None, help='verilirse TIDL (host emülasyonu ya da kart)')
    a = ap.parse_args()
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    det = Tespitci(a.model, a.artifacts, tidl=bool(a.artifacts), guven=0.01)
    print('çalıştırıcı', det.arka)
    adlar = sorted(os.listdir(f'{a.test_seti}/goruntuler'))[:a.n]
    gt, kay = {}, []
    images, anns, dets = [], [], []
    for i, f in enumerate(adlar, 1):
        bgr = cv2.imread(f'{a.test_seti}/goruntuler/{f}')
        H, W = bgr.shape[:2]
        gk, gc = yolo_oku(f'{a.test_seti}/etiketler/{f[:-4]}.txt', W, H)
        gt[f] = (gk, gc)
        k, s, c = det.tespit(bgr)
        kay.append((f, k, s, c))
        images.append({'id': i, 'width': W, 'height': H})
        for b, cc in zip(gk, gc):
            anns.append({'id': len(anns) + 1, 'image_id': i, 'category_id': int(cc), 'iscrowd': 0,
                         'bbox': [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                         'area': float((b[2] - b[0]) * (b[3] - b[1]))})
        for b, ss, cc in zip(k, s, c):
            dets.append({'image_id': i, 'category_id': int(cc), 'score': float(ss),
                         'bbox': [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]})
    bizim = np.nanmean([ap_hesapla(kay, gt, c)[0] for c in range(2)])
    g = COCO(); g.dataset = {'images': images, 'annotations': anns,
                             'categories': [{'id': 0, 'name': 'tasit'}, {'id': 1, 'name': 'insan'}]}
    g.createIndex()
    e = COCOeval(g, g.loadRes(dets), 'bbox')
    e.params.maxDets = [1, 10, 1000]
    e.evaluate(); e.accumulate(); e.summarize()
    print(f'\nbizim mAP@0.5 = {bizim:.4f}   pycocotools AP50 = {e.stats[1]:.4f}')


if __name__ == '__main__':
    main()
