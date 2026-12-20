"""TIDL'in kartta bozuk koşturduğu iç "Conv + CropLayer" çiftini hiç üretmeyen model (18.12 kart izi: pad 0, adım 1
Conv'u TIDL iç dolgu + Crop yapıyor; kartta Conv çıktıyı W+1 satır aralığıyla yazıyor, Crop W ile okuyor -> çöp).
pad_ac.py çıktısından (açık Pad 3 + Conv pad 0) başlar:
  - açık Pad 3 + Conv pad 0  ->  açık Pad 2 + Conv pad 1 (çıkış boyu aynı, TIDL'de doğal)
  - öğretmen/öğrenci son 4x4 Conv pad 0 -> pad 1: çıkış 66x66; ortadaki 64x64'ü CPU son işlemi alır (cikarim.cpu_harita)
  - AE 8x8 darboğaz Conv pad 0 -> pad 3 (7x7) + tek eksenli iki Slice [3:4] (1x1)
FP32: AE ve haritalar birebir; öğretmen/öğrenci çıkışlarının ortadaki 64x64'ü birebir.

    python kirpsiz.py ozpad.onnx ozk.onnx [kontrol]
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

m = onnx.load(sys.argv[1]); g = m.graph
ilk = {i.name: i for i in g.initializer}
uretici = {o: n for n in g.node for o in n.output}


def pads_ayarla(n, p):
    for a in n.attribute:
        if a.name == "pads":
            del a.ints[:]; a.ints.extend([p] * 4)


yeni = []
for n in g.node:
    if n.op_type == "Conv":
        k = next(list(a.ints) for a in n.attribute if a.name == "kernel_shape")
        pads = next(list(a.ints) for a in n.attribute if a.name == "pads")
        st = next((list(a.ints) for a in n.attribute if a.name == "strides"), [1, 1])
        pd = uretici.get(n.input[0])
        if pd is not None and pd.op_type == "Pad" and k == [4, 4] and not any(pads):
            pv = numpy_helper.to_array(ilk[pd.input[1]]).copy()
            assert (pv[[2, 3, 6, 7]] == 3).all(), pv
            pv[[2, 3, 6, 7]] = 2
            ad = pd.name + "_k2"; g.initializer.append(numpy_helper.from_array(pv.astype(np.int64), ad)); pd.input[1] = ad
            pads_ayarla(n, 1); print("Pad3+Conv0 -> Pad2+Conv1", n.name)
        elif k == [4, 4] and not any(pads) and st == [1, 1]:
            pads_ayarla(n, 1); print("son Conv pad 1 (66x66)", n.name)
        elif k == [8, 8] and not any(pads):
            pads_ayarla(n, 3)
            eski = n.output[0]; n.output[0] = eski + "_7"
            yeni.append(n)
            girdi = n.output[0]
            for j, eksen in enumerate((2, 3)):
                o = f"{n.name}_kes{j}"
                for kk, v in (("_bas", 3), ("_son", 4), ("_eksen", eksen)):
                    g.initializer.append(numpy_helper.from_array(np.array([v], np.int64), o + kk))
                cikis = eski if j == 1 else o + "_o"
                yeni.append(helper.make_node("Slice", [girdi, o + "_bas", o + "_son", o + "_eksen"], [cikis], name=o))
                girdi = cikis
            print("8x8 pad 3 + Slice", n.name)
            continue
    yeni.append(n)
del g.node[:]; g.node.extend(yeni)
for v in list(g.value_info):
    g.value_info.remove(v)
for o in g.output:  # çıkış şekilleri değişti (66x66): uzamsal boyutları serbest bırak
    for d in o.type.tensor_type.shape.dim[2:]:
        d.ClearField("dim_value"); d.dim_param = "u"
onnx.checker.check_model(m); onnx.save(m, sys.argv[2])
if len(sys.argv) > 3:
    import onnxruntime as ort
    x = np.random.RandomState(0).rand(1, 3, 256, 256).astype(np.float32) * 255
    a = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"]).run(None, {"goruntu": x})
    b = ort.InferenceSession(sys.argv[2], providers=["CPUExecutionProvider"]).run(None, {"goruntu": x})
    for u, v in zip(a, b):
        if v.shape != u.shape:
            o = (v.shape[-1] - u.shape[-1]) // 2; v = v[..., o:o + u.shape[-1], o:o + u.shape[-1]]
        print("en buyuk fark", u.shape, float(np.abs(u - v).max()))
