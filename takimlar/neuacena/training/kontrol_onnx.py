#!/usr/bin/env python3
"""Cikarilan ONNX'in TIDL 11_00_06_00'a uygunlugunu hizlica denetler.
Kullanim: python3 kontrol_onnx.py model.onnx [resim.jpg]
"""
import collections
import sys

import numpy as np
import onnx
import onnxruntime as ort

yol = sys.argv[1]
m = onnx.load(yol)
opset = {o.domain or "ai.onnx": o.version for o in m.opset_import}
print("IR surumu :", m.ir_version, "(<= 9 olmali)")
print("opset     :", opset, "(ai.onnx 17 beklenir)")
for i in m.graph.input:
    print("giris     :", i.name, [d.dim_value for d in i.type.tensor_type.shape.dim])
for o in m.graph.output:
    print("cikis     :", o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim])
print("katmanlar :", dict(collections.Counter(n.op_type for n in m.graph.node)))
hata = False
if m.ir_version > 9:
    print("HATA: IR > 9. 'pip install onnx==1.14.0' ile kurup yeniden cikarin.")
    hata = True
if opset.get("ai.onnx", 0) > 17:
    print("UYARI: opset 17'den buyuk.")

s = ort.InferenceSession(yol, providers=["CPUExecutionProvider"])
inp = s.get_inputs()[0]
if len(sys.argv) > 2:
    import cv2
    img = cv2.imread(sys.argv[2])
    h, w = img.shape[:2]
    r = 640 / max(h, w)
    img = cv2.resize(img, (int(w * r), int(h * r)))
    kanvas = np.full((640, 640, 3), 114, np.uint8)
    kanvas[: img.shape[0], : img.shape[1]] = img
    x = kanvas.transpose(2, 0, 1)[None].astype(np.float32)  # BGR, 0-255 (mmdet YOLOX)
else:
    x = (np.random.rand(1, 3, 640, 640) * 255).astype(np.float32)
dets, labels = s.run(None, {inp.name: x})
print("onnxruntime calisti. tespit sayisi:", dets.shape[1])
for d, l in list(zip(dets[0], labels[0]))[:10]:
    if d[4] >= 0.3:
        print(f"  sinif {int(l)}  skor {d[4]:.2f}  kutu {np.round(d[:4], 1).tolist()}")
print("SONUC:", "SORUN VAR" if hata else "TAMAM")
