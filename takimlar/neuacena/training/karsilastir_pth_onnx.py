#!/usr/bin/env python3
"""Ayni resimde PyTorch (.pth) ile ONNX ciktisini karsilastirir.
yolox_env'de, edgeai-mmdetection klasorunden calistirin:

  cd ~/edgeai-tensorlab/edgeai-mmdetection
  export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
  python ~/yolox/karsilastir_pth_onnx.py configs_edgeailite/yolox/yolox_s_lite_t3_rf.py \
      ~/yolox_runs/s_lite_v1/epoch_150.pth ~/yolox_runs/s_lite_v1/onnx/yolox_s_lite_t3_rf.onnx \
      ~/veri_rf/test --adet 10

1) Ham ag ciktisi: ayni giris tensoru PyTorch modeline ve ONNX'e verilir, 3 olcekli bas
   ciktilari (NMS oncesi) karsilastirilir -> agirliklar ONNX'e dogru girmis mi.
2) Uctan uca: mmdet'in kendi on islemesi + NMS ile .pth tespitleri, kontrol_onnx'teki on isleme ile
   ONNX tespitleri (skor >= 0.3) eslestirilir -> on isleme/letterbox dogru mu.
"""
import argparse
import glob
import os

import cv2
import numpy as np
import onnxruntime as ort
import torch
from mmengine.config import Config
from mmengine.runner import load_checkpoint

from edgeai_torchmodelopt import xmodelopt
from mmdet.apis import inference_detector, init_detector
from mmdet.utils.model_optimization import get_replacement_dict


def on_isle(img, giris=640):
    h, w = img.shape[:2]
    r = min(giris / w, giris / h)
    yeni = cv2.resize(img, (int(w * r + 0.5), int(h * r + 0.5)), interpolation=cv2.INTER_LINEAR)
    kanvas = np.full((giris, giris, 3), 114, np.uint8)
    kanvas[: yeni.shape[0], : yeni.shape[1]] = yeni
    return kanvas.transpose(2, 0, 1)[None].astype(np.float32), r


def iou(a, b):
    x1, y1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    x2, y2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    kes = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    alan = lambda k: (k[..., 2] - k[..., 0]) * (k[..., 3] - k[..., 1])
    return kes / (alan(a) + alan(b) - kes + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("pth")
    ap.add_argument("onnx")
    ap.add_argument("resimler", help="klasor (orn. ~/veri_rf/test)")
    ap.add_argument("--adet", type=int, default=10)
    ap.add_argument("--esik", type=float, default=0.3)
    a = ap.parse_args()

    cfg = Config.fromfile(a.config)
    model = init_detector(cfg, None, device="cpu")
    model = xmodelopt.surgery.v1.convert_to_lite_model(
        model, replacement_dict=get_replacement_dict(cfg.convert_to_lite_model.model_surgery, cfg))
    ck = load_checkpoint(model, a.pth, map_location="cpu", strict=True)  # uyusmazlik varsa HATA verir
    model.eval()
    print("PyTorch agirliklari strict=True ile eksiksiz yuklendi.")

    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    ad = sess.get_inputs()[0].name
    resimler = sorted(glob.glob(os.path.join(os.path.expanduser(a.resimler), "*.jpg")))[: a.adet]

    # 1) ham bas ciktilari (ONNX'in ara tensorleri prototxt'teki Concat'ler)
    import onnx
    m = onnx.load(a.onnx)
    uretici = {o: n for n in m.graph.node for o in n.output}
    concat = [o for n in m.graph.node if n.op_type == "Concat"
              and all(i in uretici and uretici[i].op_type == "Conv" for i in n.input) for o in n.output]
    for c in concat:
        m.graph.output.append(onnx.helper.make_tensor_value_info(c, onnx.TensorProto.FLOAT, None))
    sess_ara = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])

    img = cv2.imread(resimler[0])
    x, _ = on_isle(img)
    with torch.no_grad():
        feats = model.extract_feat(torch.from_numpy(x))
        cls, reg, obj = model.bbox_head(feats)
    pt = [torch.cat([r, o, c], 1).numpy() for c, r, o in zip(cls, reg, obj)]
    on = sess_ara.run(concat, {ad: x})
    print("\n[1] Ham bas ciktilari (NMS oncesi), ayni giris:")
    for i, (p, o) in enumerate(zip(pt, on)):
        if p.shape != o.shape:  # kanal sirasi farkliysa siralamaya bakmadan karsilastir
            print(f"  olcek {i}: sekil farkli {p.shape} vs {o.shape}")
            continue
        fark = np.abs(np.sort(p, axis=1) - np.sort(o, axis=1)).max()
        print(f"  olcek {i}: {o.shape}  en buyuk fark {fark:.5f}  -> {'ESLESIYOR' if fark < 1e-2 else 'FARKLI!'}")

    # 2) uctan uca
    print(f"\n[2] Uctan uca, skor >= {a.esik}:")
    toplam, eslesen = 0, 0
    for yol in resimler:
        img = cv2.imread(yol)
        r_pt = inference_detector(model, img).pred_instances
        keep = r_pt.scores >= a.esik
        pb, ps, pl = r_pt.bboxes[keep].numpy(), r_pt.scores[keep].numpy(), r_pt.labels[keep].numpy()
        x, r = on_isle(img)
        dets, labels = sess.run(None, {ad: x})
        k = dets[0][:, 4] >= a.esik
        ob, osk, ol = dets[0][k, :4] / r, dets[0][k, 4], labels[0][k]
        es = 0
        for b, s, l in zip(ob, osk, ol):
            ayni = pl == l
            if ayni.any() and iou(b, pb[ayni]).max() > 0.9:
                es += 1
        toplam += len(ob)
        eslesen += es
        print(f"  {os.path.basename(yol)[:40]:40s} pth {len(pb):2d} kutu | onnx {len(ob):2d} kutu | eslesen {es}")
    print(f"\nONNX kutularinin %{100 * eslesen / max(toplam, 1):.0f}'i PyTorch'ta da var (IoU>0.9, ayni sinif).")
    print("Not: NMS esikleri farkli (pth 0.65, onnx 0.5) oldugundan birkac kutu farki normaldir.")


if __name__ == "__main__":
    main()
