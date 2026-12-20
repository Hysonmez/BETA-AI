"""AE darboğazı (8x8 girişte 8x8 Conv, pad 0 -> 1x1) TIDL'de "iç dolgu + CropLayer" oluyor ve kartta bozuk çalışıyor
(18.12 kart izi). Eşdeğeri: Reshape (1,C,8,8)->(1,C*64,1,1) + 1x1 Conv (ağırlık W.reshape(O, C*64, 1, 1)). FP32 birebir.
    python ae_reshape.py giris.onnx cikis.onnx [kontrol]
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

m = onnx.load(sys.argv[1]); g = m.graph
ilk = {i.name: i for i in g.initializer}
yeni = []
for n in g.node:
    k = next((list(a.ints) for a in n.attribute if a.name == "kernel_shape"), None)
    if n.op_type == "Conv" and k == [8, 8]:
        w = numpy_helper.to_array(ilk[n.input[1]]); o, c = w.shape[:2]
        sek = n.name + "_rs_sekil"; wad = n.name + "_rs_w"
        g.initializer.append(numpy_helper.from_array(np.array([1, c * 64, 1, 1], np.int64), sek))
        g.initializer.append(numpy_helper.from_array(w.reshape(o, c * 64, 1, 1).astype(np.float32), wad))
        ara = n.input[0] + "_rs"
        yeni.append(helper.make_node("Reshape", [n.input[0], sek], [ara], name=n.name + "_rs"))
        yeni.append(helper.make_node("Conv", [ara, wad] + list(n.input[2:]), list(n.output), name=n.name,
                                     kernel_shape=[1, 1], pads=[0, 0, 0, 0], strides=[1, 1]))
        print("8x8 Conv -> Reshape + 1x1 Conv", n.name, w.shape)
        continue
    yeni.append(n)
del g.node[:]; g.node.extend(yeni)
for v in list(g.value_info):
    g.value_info.remove(v)
onnx.checker.check_model(m); onnx.save(m, sys.argv[2])
if len(sys.argv) > 3:
    import onnxruntime as ort
    x = np.random.RandomState(0).rand(1, 3, 256, 256).astype(np.float32) * 255
    a = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"]).run(None, {"goruntu": x})
    b = ort.InferenceSession(sys.argv[2], providers=["CPUExecutionProvider"]).run(None, {"goruntu": x})
    for u, v in zip(a, b):
        print("en buyuk fark", u.shape, float(np.abs(u - v).max()))
