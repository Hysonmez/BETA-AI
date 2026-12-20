"""kirpsiz.py'nin ikinci sürümü (18.12 kart bulguları). pad_ac.py çıktısından (açık Pad 3 + Conv pad 0) başlar.
  - ilk Conv'lar (giriş normalizasyonundan sonra): açık Pad 2 + Conv pad 1 (TIDL Pad'i katlamıyor, crop yok)
  - ikinci 4x4 Conv'lar: kip 3 -> değişmez (Pad 3 + Conv 0; TIDL Pad'i Conv'a pad 3 olarak katlar)
                         kip 4 -> Pad 2 + Relu (havuz çıktısı >= 0, özdeş) + Conv pad 1 (katlamayı engeller)
  - öğretmen/öğrenci son 4x4 Conv pad 0 -> pad 1 (66x66, ortadaki 64x64'ü cikarim.cpu_harita alır)
  - AE 8x8 darboğaz değişmez (derlemede deny_list ile ARM'a verilir)
    python kirpsiz2.py ozpad.onnx cikis.onnx <3|4> [kontrol]
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

m = onnx.load(sys.argv[1]); g = m.graph; kip = int(sys.argv[3])
ilk = {i.name: i for i in g.initializer}
uretici = {o: n for n in g.node for o in n.output}


def ozn(n, ad, v=None):
    return next((list(a.ints) for a in n.attribute if a.name == ad), v)


def pads_ayarla(n, p):
    for a in n.attribute:
        if a.name == "pads":
            del a.ints[:]; a.ints.extend([p] * 4)


yeni = []
for n in g.node:
    if n.op_type == "Conv" and ozn(n, "kernel_shape") == [4, 4] and not any(ozn(n, "pads")) and ozn(n, "strides", [1, 1]) == [1, 1]:
        pd = uretici.get(n.input[0])
        if pd is not None and pd.op_type == "Pad":
            ilk_conv = uretici[pd.input[0]].op_type == "Add"
            if ilk_conv or kip == 4:
                pv = numpy_helper.to_array(ilk[pd.input[1]]).copy(); assert (pv[[2, 3, 6, 7]] == 3).all()
                pv[[2, 3, 6, 7]] = 2
                ad = pd.name + "_k2"; g.initializer.append(numpy_helper.from_array(pv.astype(np.int64), ad)); pd.input[1] = ad
                pads_ayarla(n, 1)
                if not ilk_conv:
                    r = helper.make_node("Relu", [n.input[0]], [n.input[0] + "_ozdes"], name=n.name + "_ozdes_relu")
                    n.input[0] = n.input[0] + "_ozdes"; yeni.append(r)
                print("Pad2+Conv1" + ("" if ilk_conv else "+Relu"), n.name)
            else:
                print("değişmedi (Pad3+Conv0)", n.name)
        else:
            pads_ayarla(n, 1); print("son Conv pad 1 (66x66)", n.name)
    yeni.append(n)
del g.node[:]; g.node.extend(yeni)
for v in list(g.value_info):
    g.value_info.remove(v)
for o in g.output:
    for d in o.type.tensor_type.shape.dim[2:]:
        d.ClearField("dim_value"); d.dim_param = "u"
onnx.checker.check_model(m); onnx.save(m, sys.argv[2])
if len(sys.argv) > 4:
    import onnxruntime as ort
    x = np.random.RandomState(0).rand(1, 3, 256, 256).astype(np.float32) * 255
    a = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"]).run(None, {"goruntu": x})
    b = ort.InferenceSession(sys.argv[2], providers=["CPUExecutionProvider"]).run(None, {"goruntu": x})
    for u, v in zip(a, b):
        if v.shape != u.shape:
            o = (v.shape[-1] - u.shape[-1]) // 2; v = v[..., o:o + u.shape[-1], o:o + u.shape[-1]]
        print("en buyuk fark", u.shape, float(np.abs(u - v).max()))
