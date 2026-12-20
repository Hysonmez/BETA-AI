"""Çıkış Conv'larını işaretsiz iki yarıya ayırır: y = relu(y) - relu(-y). Her çıkış için Conv(W,b)->Relu ve
Conv(-W,-b)->Relu, Concat(axis 1) -> 2C kanal; cikarim.cpu_harita "cikis_pozneg" ile ilk C eksi son C alır.
Öğretmen normalizasyonu (Mul+Add) Conv'a katlanır. (18.12: kartta işaretli son Conv çıkışları bozuk; sapma ofseti
TIDL 16 bitte kırpıldığı için ofset.py çalışmadı.)
    python pozneg.py giris.onnx cikis.onnx yan.json yan_cikis.json [kontrol]
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper
gir, cik, yan_g, yan_c = sys.argv[1:5]
m = onnx.load(gir); g = m.graph
ilk = {i.name: i for i in g.initializer}; uretici = {o: n for n in g.node for o in n.output}
def dizi(ad): return numpy_helper.to_array(ilk[ad]).astype(np.float32)
sil = set(); ekle = {}
for cikis in ("ogretmen", "ogrenci", "ae"):
    n = uretici[cikis]
    if n.op_type == "Add":
        mul = uretici[n.input[0]]; conv = uretici[mul.input[0]]
        a = dizi(mul.input[1]).reshape(-1); c = dizi(n.input[1]).reshape(-1)
        w = dizi(conv.input[1]) * a[:, None, None, None]; b = dizi(conv.input[2]) * a + c; sil |= {mul.name, n.name}
    else:
        conv = n; w = dizi(conv.input[1]); b = dizi(conv.input[2])
    dugum = []; yarilar = []
    for isaret, ek in ((1.0, "poz"), (-1.0, "neg")):
        wa, ba = f"{conv.name}_{ek}_w", f"{conv.name}_{ek}_b"
        g.initializer.append(numpy_helper.from_array((isaret * w).astype(np.float32), wa))
        g.initializer.append(numpy_helper.from_array((isaret * b).astype(np.float32), ba))
        cv = helper.make_node("Conv", [conv.input[0], wa, ba], [f"{cikis}_{ek}_c"], name=f"{conv.name}_{ek}"); cv.attribute.extend(conv.attribute)
        dugum += [cv, helper.make_node("Relu", [cv.output[0]], [f"{cikis}_{ek}"], name=f"{cikis}_{ek}_relu")]; yarilar.append(f"{cikis}_{ek}")
    dugum.append(helper.make_node("Concat", yarilar, [cikis], name=f"{cikis}_pozneg", axis=1))
    ekle[conv.name] = dugum; sil.add(conv.name); print("poz/neg", cikis, w.shape)
yeni = []
for n in g.node:
    if n.name in ekle: yeni.extend(ekle[n.name])
    if n.name in sil: continue
    yeni.append(n)
del g.node[:]; g.node.extend(yeni)
kul = {i for n in g.node for i in n.input}
for i in list(g.initializer):
    if i.name not in kul: g.initializer.remove(i)
for v in list(g.value_info): g.value_info.remove(v)
for o in g.output:
    o.type.tensor_type.shape.dim[1].dim_value = o.type.tensor_type.shape.dim[1].dim_value * 2 if o.type.tensor_type.shape.dim[1].dim_value else 0
onnx.checker.check_model(m); onnx.save(m, cik)
y = json.load(open(yan_g)); y.pop("cikis_ofset", None); y["cikis_pozneg"] = True; json.dump(y, open(yan_c, "w"), indent=1)
if "kontrol" in sys.argv:
    import onnxruntime as ort
    x = np.random.RandomState(0).rand(1, 3, 256, 256).astype(np.float32) * 255
    A = ort.InferenceSession(gir, providers=["CPUExecutionProvider"]).run(None, {"goruntu": x})
    s = ort.InferenceSession(cik, providers=["CPUExecutionProvider"]); B = s.run(None, {"goruntu": x})
    for o, u, v in zip(s.get_outputs(), A, B):
        k = v.shape[1] // 2; print("en buyuk fark", o.name, v.shape, float(np.abs(u - (v[:, :k] - v[:, k:])).max()))
