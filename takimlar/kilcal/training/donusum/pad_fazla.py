"""pad_ac.py çıktısında havuz sonrası açık Pad'lere alt/sağa +E satır/sütun fazla dolgu ekler, Conv'dan sonra Slice ile
fazlayı keser. Amaç: TIDL sabit noktalı modda Pad'i Conv'a katladığında bozduğu son satır/sütun kesilen bölgeye düşsün.
FP32 çıktı birebir aynıdır.

    python pad_fazla.py ozpad.onnx ozpf.onnx [E=1] [kontrol]
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

m = onnx.load(sys.argv[1]); g = m.graph
E = int(sys.argv[3]) if len(sys.argv) > 3 else 1
uretici = {o: n for n in g.node for o in n.output}
tuketen = {}
for n in g.node:
    for i in n.input:
        tuketen.setdefault(i, []).append(n)
ilk = {i.name: i for i in g.initializer}
sekil = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
         for v in onnx.shape_inference.infer_shapes(m).graph.value_info}
yeni_dugum = []
for n in list(g.node):
    if n.op_type != "Pad" or uretici.get(n.input[0]) is None or uretici[n.input[0]].op_type != "AveragePool":
        continue
    p = numpy_helper.to_array(ilk[n.input[1]]).copy()
    p[6] += E; p[7] += E
    ad = n.name + "_fazla_c"
    g.initializer.append(numpy_helper.from_array(p.astype(np.int64), ad)); n.input[1] = ad
    conv = tuketen[n.output[0]][0]
    assert conv.op_type == "Conv"
    h, w = sekil[conv.output[0]][2:]
    eski = conv.output[0]; conv.output[0] = eski + "_fazla"
    for k, v in (("_bas", [0, 0]), ("_son", [h, w]), ("_eksen", [2, 3])):
        g.initializer.append(numpy_helper.from_array(np.array(v, np.int64), conv.name + "_kes" + k))
    yeni_dugum.append((conv, helper.make_node("Slice", [conv.output[0], conv.name + "_kes_bas", conv.name + "_kes_son",
                                                         conv.name + "_kes_eksen"], [eski], name=conv.name + "_kes")))
    print("fazla dolgu", n.name, p.tolist(), "kes", conv.name, h, w)
for conv, s in yeni_dugum:
    i = list(g.node).index(conv)
    g.node.insert(i + 1, s)
for v in list(g.value_info):
    g.value_info.remove(v)
onnx.checker.check_model(m); onnx.save(m, sys.argv[2])
if len(sys.argv) > 4:
    import onnxruntime as ort
    x = np.random.RandomState(0).rand(1, 3, 256, 256).astype(np.float32) * 255
    r = [ort.InferenceSession(q, providers=["CPUExecutionProvider"]).run(None, {"goruntu": x}) for q in sys.argv[1:3]]
    print("en buyuk fark", max(float(np.abs(a - b).max()) for a, b in zip(*r)))
