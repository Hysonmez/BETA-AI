"""Çıkış Conv'larını işaretsiz yapar (18.12 kart: ReLU'suz, işaretli 16 bit Conv çıkışları hedefte bozuk; ReLU
çıkışlı bütün katmanlar CPU ile kor 1,0000). Öğretmen normalizasyonu (Mul+Add) son Conv'a katlanır; üç çıkış Conv'unun
sapmasına sabit ofset eklenir ve ReLU konur (çıkış >= 0 olduğundan kesin eşdeğer). Ofsetler yan json'a
"cikis_ofset" olarak yazılır; cikarim.cpu_harita çıkarır.
    python ofset.py giris.onnx cikis.onnx yan.json yan_cikis.json [ogretmen=20 ogrenci=20 ae=10] [kontrol]
"""
import json
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper
gir, cik, yan_g, yan_c = sys.argv[1:5]
OF = {"ogretmen": 20.0, "ogrenci": 20.0, "ae": 10.0}
for a in sys.argv[5:]:
    if "=" in a: k, v = a.split("="); OF[k] = float(v)
m = onnx.load(gir); g = m.graph
ilk = {i.name: i for i in g.initializer}; uretici = {o: n for n in g.node for o in n.output}
def dizi(ad): return numpy_helper.to_array(ilk[ad]).astype(np.float32)
sil = set(); ekle = {}
for cikis, of in OF.items():
    n = uretici[cikis]
    if n.op_type == "Add":  # öğretmen: Conv -> Mul(o_carp) -> Add(o_ekle)
        mul = uretici[n.input[0]]; conv = uretici[mul.input[0]]
        a = dizi(mul.input[1]).reshape(-1); c = dizi(n.input[1]).reshape(-1)
        w = dizi(conv.input[1]) * a[:, None, None, None]; b = dizi(conv.input[2]) * a + c
        sil |= {mul.name, n.name}
    else:
        conv = n; w = dizi(conv.input[1]); b = dizi(conv.input[2])
    wa, ba = conv.name + "_of_w", conv.name + "_of_b"
    g.initializer.append(numpy_helper.from_array(w, wa)); g.initializer.append(numpy_helper.from_array((b + of).astype(np.float32), ba))
    conv.input[1] = wa; conv.input[2] = ba; conv.output[0] = cikis + "_ofsetli"
    ekle[conv.name] = helper.make_node("Relu", [cikis + "_ofsetli"], [cikis], name=cikis + "_ofset_relu")
    print("ofset", cikis, of, "(normalizasyon katlandi)" if n.op_type == "Add" else "")
yeni = []
for n in g.node:
    if n.name in sil: continue
    yeni.append(n)
    if n.name in ekle: yeni.append(ekle[n.name])
del g.node[:]; g.node.extend(yeni)
for v in list(g.value_info): g.value_info.remove(v)
onnx.checker.check_model(m); onnx.save(m, cik)
y = json.load(open(yan_g)); y["cikis_ofset"] = OF; json.dump(y, open(yan_c, "w"), indent=1)
if "kontrol" in sys.argv:
    import onnxruntime as ort
    x = np.random.RandomState(0).rand(1, 3, 256, 256).astype(np.float32) * 255
    a = ort.InferenceSession(gir, providers=["CPUExecutionProvider"]).run(None, {"goruntu": x})
    s = ort.InferenceSession(cik, providers=["CPUExecutionProvider"]); b = s.run(None, {"goruntu": x})
    for o, u, v in zip(s.get_outputs(), a, b): print("en buyuk fark", o.name, float(np.abs(u - (v - OF[o.name])).max()), "min", float(v.min()))
