"""pad_fazla.py çıktısındaki çok eksenli (H,W) Slice'ları ardışık iki tek eksenli Slice'a böler (FP32 birebir).
Amaç: TIDL çok eksenli Slice'ı ARM'a verip ağı iki alt grafiğe bölüyor; iki alt grafiğin DDR etkinlik alanları
toplamı (42+28 MB) kartın C7x heap'ini (64 MB) aşıyor. Tek eksenli Slice TIDL'de kalırsa tek alt grafik olur.

    python slice_bol.py ozpf.onnx ozpf2.onnx [kontrol]
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

m = onnx.load(sys.argv[1]); g = m.graph
ilk = {i.name: i for i in g.initializer}
yeni = []
for n in g.node:
    if n.op_type != "Slice" or len(n.input) < 4:
        yeni.append(n); continue
    bas, son, eks = (numpy_helper.to_array(ilk[n.input[k]]) for k in (1, 2, 3))
    if len(eks) < 2:
        yeni.append(n); continue
    ara = n.output[0] + "_ara"
    girdi = n.input[0]
    for j, (b, s, e) in enumerate(zip(bas, son, eks)):
        onek = f"{n.name}_b{j}"
        for k, v in (("_bas", b), ("_son", s), ("_eksen", e)):
            g.initializer.append(numpy_helper.from_array(np.array([v], np.int64), onek + k))
        cikis = n.output[0] if j == len(eks) - 1 else f"{ara}{j}"
        yeni.append(helper.make_node("Slice", [girdi, onek + "_bas", onek + "_son", onek + "_eksen"], [cikis], name=onek))
        girdi = cikis
    print("bolundu", n.name, bas.tolist(), son.tolist(), eks.tolist())
del g.node[:]; g.node.extend(yeni)
for v in list(g.value_info):
    g.value_info.remove(v)
onnx.checker.check_model(m); onnx.save(m, sys.argv[2])
if len(sys.argv) > 3:
    import onnxruntime as ort
    x = np.random.RandomState(0).rand(1, 3, 256, 256).astype(np.float32) * 255
    r = [ort.InferenceSession(q, providers=["CPUExecutionProvider"]).run(None, {"goruntu": x}) for q in sys.argv[1:3]]
    print("en buyuk fark", max(float(np.abs(a - b).max()) for a, b in zip(*r)))
