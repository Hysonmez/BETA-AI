"""Son Conv'un birikim uzunluğunu kısaltır (18.12 kart: Ni*k*k=6400'lük son Conv'lar bozuk, 2304'lük Conv3 doğru).
Öğretmen/öğrenci son Conv'u G girdi kanalı grubuna bölünür; Split yerine önceki Conv3 G parçaya ayrılır:
  Conv3_g(W3[g]) -> Relu -> Conv_g(W5[:, g]) ; toplam Add zinciri (sapma yalnız ilk parçada). k5f2 çıktısından.
    python son_grup.py giris.onnx cikis.onnx G [kontrol]"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper
m = onnx.load(sys.argv[1]); g = m.graph; G = int(sys.argv[3])
uretici = {o: n for n in g.node for o in n.output}
ini = {i.name: i for i in g.initializer}
def ar(ad): return numpy_helper.to_array(ini[ad])
def koy(ad, a): g.initializer.append(numpy_helper.from_array(a.astype(np.float32), ad)); return ad
yerine = {}; sil = set()
for cikis in ("ogretmen", "ogrenci"):
    n = uretici[cikis]
    son = uretici[uretici[n.input[0]].input[0]] if n.op_type == "Add" else n
    assert son.op_type == "Conv"
    relu = uretici[son.input[0]]; assert relu.op_type == "Relu", relu.op_type
    c3 = uretici[relu.input[0]]; assert c3.op_type == "Conv", c3.op_type
    W3, b3 = ar(c3.input[1]), ar(c3.input[2]); W5 = ar(son.input[1]); b5 = ar(son.input[2])
    c = W3.shape[0] // G; dug = []; parca = []
    for k in range(G):
        s = slice(k * c, (k + 1) * c); p = f"{son.name}_g{k}"
        dug.append(helper.make_node("Conv", [c3.input[0], koy(p + "_w3", W3[s]), koy(p + "_b3", b3[s])], [p + "_c3"],
                                    name=p + "_c3", **{a.name: helper.get_attribute_value(a) for a in c3.attribute}))
        dug.append(helper.make_node("Relu", [p + "_c3"], [p + "_r"], name=p + "_r"))
        bb = b5 if k == 0 else np.zeros_like(b5)
        dug.append(helper.make_node("Conv", [p + "_r", koy(p + "_w5", W5[:, s]), koy(p + "_b5", bb)], [p + "_o"],
                                    name=p + "_o", **{a.name: helper.get_attribute_value(a) for a in son.attribute}))
        parca.append(p + "_o")
    top = parca[0]
    for k in range(1, G):
        o = son.output[0] if k == G - 1 else f"{son.name}_t{k}"
        dug.append(helper.make_node("Add", [top, parca[k]], [o], name=f"{son.name}_add{k}")); top = o
    yerine[son.name] = dug; sil |= {c3.name, relu.name}
    print("bolundu", cikis, son.name, "G", G, "Ni*k*k", c * W5.shape[2] * W5.shape[3])
yeni = []
for n in g.node:
    if n.name in sil: continue
    yeni.extend(yerine.get(n.name, [n]))
del g.node[:]; g.node.extend(yeni)
for v in list(g.value_info): g.value_info.remove(v)
kul = {i for n in g.node for i in n.input}
for i in list(g.initializer):
    if i.name not in kul: g.initializer.remove(i)
onnx.checker.check_model(m); onnx.save(m, sys.argv[2])
if "kontrol" in sys.argv:
    import onnxruntime as ort
    x = np.random.RandomState(0).rand(1, 3, 256, 256).astype(np.float32) * 255
    A = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"]).run(None, {"goruntu": x})
    s = ort.InferenceSession(sys.argv[2], providers=["CPUExecutionProvider"]); B = s.run(None, {"goruntu": x})
    for o, u, v in zip(s.get_outputs(), A, B): print("en buyuk fark", o.name, v.shape, float(np.abs(u - v).max()))
