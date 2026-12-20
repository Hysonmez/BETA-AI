"""TIDL kartta (C7x) pad 0, adım 1, çift çekirdekli Conv'u "iç dolgu + Crop" olarak koşturuyor; geçerli çıkış genişliği
TEK sayı olunca (ör. 4x4 Conv 262->259, AE 8x8 Conv 8->1) kartta Conv çıktısı satır aralığı bir fazla (262) yazılıyor,
Crop yanlış okuyor -> çıktı çöp (PC emülasyonu bunu göstermiyor; 18.12 kart izleriyle bulundu).
Bu betik böyle Conv'ların girişine alt/sağa +1 sıfır dolgu ekler (geçerli genişlik çift olur), Conv (+ardından gelen
Relu) sonrasına tek eksenli iki Slice koyup eski boyuta keser. FP32 çıktı birebir aynıdır.

    python cift_genislik.py giris.onnx cikis.onnx [kontrol]
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

m = onnx.load(sys.argv[1]); g = m.graph
sekil = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
         for v in list(onnx.shape_inference.infer_shapes(m).graph.value_info) + list(g.input) + list(g.output)}
uretici = {o: n for n in g.node for o in n.output}
tuketen = {}
for n in g.node:
    for i in n.input:
        tuketen.setdefault(i, []).append(n)
ilk = {i.name: i for i in g.initializer}


def ozn(n, ad, vars=None):
    for a in n.attribute:
        if a.name == ad:
            return list(a.ints)
    return vars


hedef = []
for n in g.node:
    if n.op_type != "Conv":
        continue
    k = ozn(n, "kernel_shape"); s = ozn(n, "strides", [1, 1]); p = ozn(n, "pads", [0, 0, 0, 0])
    if s != [1, 1] or any(p) or k[0] % 2 or k[0] < 4:
        continue
    h, w = sekil[n.input[0]][2:]
    gh, gw = h - k[0] + 1, w - k[1] + 1
    if gh % 2 == 0 and gw % 2 == 0:
        continue
    hedef.append((n, gh, gw))
    print("hedef", n.name, "giriş", h, w, "çekirdek", k, "geçerli", gh, gw)

islenen_pad = set()
eklenecek = []  # (önceki düğüm, yeni düğümler)
for n, gh, gw in hedef:
    giris = n.input[0]
    pd = uretici.get(giris)
    if pd is not None and pd.op_type == "Pad" and all(t.op_type == "Conv" for t in tuketen[giris]):
        if pd.name not in islenen_pad:
            pv = numpy_helper.to_array(ilk[pd.input[1]]).copy()
            pv[6] += gh % 2; pv[7] += gw % 2
            ad = pd.name + "_cift_c"
            g.initializer.append(numpy_helper.from_array(pv.astype(np.int64), ad)); pd.input[1] = ad
            islenen_pad.add(pd.name); print("  Pad büyütüldü", pd.name, pv.tolist())
    else:
        ad = n.name + "_cift_pad"
        g.initializer.append(numpy_helper.from_array(np.array([0, 0, 0, 0, 0, 0, gh % 2, gw % 2], np.int64), ad + "_c"))
        pn = helper.make_node("Pad", [giris, ad + "_c"], [ad + "_o"], name=ad, mode="constant")
        n.input[0] = ad + "_o"
        eklenecek.append((n, [pn], True)); print("  Pad eklendi", ad)
    # kesme noktası: Conv'un tek tüketicisi Relu ise onun çıkışı
    son = n
    tk = tuketen.get(n.output[0], [])
    if len(tk) == 1 and tk[0].op_type == "Relu":
        son = tk[0]
    eski = son.output[0]; ara = eski + "_cift"
    son.output[0] = ara
    dugumler = []
    girdi = ara
    for j, (eksen, boy) in enumerate(((2, gh), (3, gw))):
        o = f"{n.name}_cift_kes{j}"
        for kk, v in (("_bas", 0), ("_son", boy), ("_eksen", eksen)):
            g.initializer.append(numpy_helper.from_array(np.array([v], np.int64), o + kk))
        cikis = eski if j == 1 else o + "_o"
        dugumler.append(helper.make_node("Slice", [girdi, o + "_bas", o + "_son", o + "_eksen"], [cikis], name=o))
        girdi = cikis
    eklenecek.append((son, dugumler, False))

for onceki, dug, once in eklenecek:
    i = list(g.node).index(onceki)
    for j, d in enumerate(dug):
        g.node.insert(i + (0 if once else 1) + j, d)
for v in list(g.value_info):
    g.value_info.remove(v)
onnx.checker.check_model(m); onnx.save(m, sys.argv[2])
if len(sys.argv) > 3:
    import onnxruntime as ort
    x = np.random.RandomState(0).rand(1, 3, 256, 256).astype(np.float32) * 255
    r = [ort.InferenceSession(q, providers=["CPUExecutionProvider"]).run(None, {"goruntu": x}) for q in sys.argv[1:3]]
    print("en buyuk fark", max(float(np.abs(a - b).max()) for a, b in zip(*r)))
