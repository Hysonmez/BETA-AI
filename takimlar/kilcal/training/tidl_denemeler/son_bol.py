"""Son öğretmen/öğrenci Conv'unu çıkış kanalı parçalarına böler + Concat (kartta 384/768 kanallı 5x5 son Conv bozuk,
18.12 iz10). python son_bol.py giris.onnx cikis.onnx [parca=128] [kontrol]"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper
m = onnx.load(sys.argv[1]); g = m.graph; P = int(sys.argv[3]) if len(sys.argv) > 3 else 128
ilk = {i.name: i for i in g.initializer}; ciklar = {o.name for o in g.output}
yeni = []
for n in g.node:
    if n.op_type == "Conv" and n.output[0] in ("ogretmen", "ogrenci"):
        w = numpy_helper.to_array(ilk[n.input[1]]); b = numpy_helper.to_array(ilk[n.input[2]]); parca = []
        for k, s in enumerate(range(0, w.shape[0], P)):
            wa, ba, o = f"{n.name}_p{k}_w", f"{n.name}_p{k}_b", f"{n.output[0]}_p{k}"
            g.initializer.append(numpy_helper.from_array(w[s:s + P].copy(), wa)); g.initializer.append(numpy_helper.from_array(b[s:s + P].copy(), ba))
            c = helper.make_node("Conv", [n.input[0], wa, ba], [o], name=f"{n.name}_p{k}")
            c.attribute.extend(n.attribute); yeni.append(c); parca.append(o)
        yeni.append(helper.make_node("Concat", parca, [n.output[0]], name=n.name + "_birles", axis=1))
        print("bolundu", n.name, w.shape, "->", len(parca), "parca"); continue
    yeni.append(n)
del g.node[:]; g.node.extend(yeni)
for v in list(g.value_info): g.value_info.remove(v)
onnx.checker.check_model(m); onnx.save(m, sys.argv[2])
if "kontrol" in sys.argv:
    import onnxruntime as ort
    x = np.random.RandomState(0).rand(1, 3, 256, 256).astype(np.float32) * 255
    a = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"]).run(None, {"goruntu": x})
    b = ort.InferenceSession(sys.argv[2], providers=["CPUExecutionProvider"]).run(None, {"goruntu": x})
    for u, v in zip(a, b): print("en buyuk fark", u.shape, float(np.abs(u - v).max()))
