"""Kartta 4x4 adım 1 Conv çıktısı W+1 satır aralığıyla yazılıyor (18.12 o1-14 ölçümü: 260 adımla okununca kor 1,0000).
Tek çekirdekli "same" Conv'da çıkış genişliği = giriş genişliği, satır aralığı tutarlı. ozk5 çıktısından başlar:
  - Pad(2,2)+Conv4x4 pad1   ->  Pad(önce 1, sonra 2) + Conv5x5 pad2, W5[:4,:4]=W4 (son satır/sütun 0)
  - son Conv4x4 pad1 (66)   ->  Conv5x5 pad2, W5[1:,1:]=W4 (67x67; cikarim ortadaki 64x64'ü alır, ofset 1)
FP32: öğretmen/öğrenci ortadaki 64x64 ve AE birebir.
    python k5.py ozk5.onnx ozk6.onnx [kontrol]
"""
import sys

import numpy as np
import onnx
from onnx import numpy_helper

m = onnx.load(sys.argv[1]); g = m.graph
ilk = {i.name: i for i in g.initializer}
uretici = {o: n for n in g.node for o in n.output}


def ozn(n, ad, v=None):
    return next((list(a.ints) for a in n.attribute if a.name == ad), v)


def ayarla(n, ad, deger):
    for a in n.attribute:
        if a.name == ad:
            del a.ints[:]; a.ints.extend(deger)


def pad_bul(n):  # Conv girişinden geriye: (özdeş Relu) -> Pad
    u = uretici.get(n.input[0])
    if u is not None and u.op_type == "Relu" and u.name.endswith("_ozdes_relu"):
        u = uretici.get(u.input[0])
    return u if u is not None and u.op_type == "Pad" else None


degisen_pad = set()
for n in g.node:
    if n.op_type != "Conv" or ozn(n, "kernel_shape") != [4, 4] or ozn(n, "strides", [1, 1]) != [1, 1]:
        continue
    assert ozn(n, "pads") == [1, 1, 1, 1], (n.name, ozn(n, "pads"))
    w = numpy_helper.to_array(ilk[n.input[1]]); w5 = np.zeros(w.shape[:2] + (5, 5), np.float32)
    pd = pad_bul(n)
    if pd is not None:
        if pd.name not in degisen_pad:
            pv = numpy_helper.to_array(ilk[pd.input[1]]).copy(); assert (pv[[2, 3, 6, 7]] == 2).all(), pv
            pv[[2, 3]] = 1; pv[[6, 7]] = 2
            ad = pd.name + "_k5"; g.initializer.append(numpy_helper.from_array(pv.astype(np.int64), ad)); pd.input[1] = ad
            degisen_pad.add(pd.name)
        w5[:, :, :4, :4] = w; tur = "Pad(1,2)+Conv5"
    else:
        w5[:, :, 1:, 1:] = w; tur = "son Conv5 (67)"
    ad = n.input[1] + "_k5"; g.initializer.append(numpy_helper.from_array(w5, ad)); n.input[1] = ad
    ayarla(n, "kernel_shape", [5, 5]); ayarla(n, "pads", [2, 2, 2, 2])
    print(tur, n.name)
for v in list(g.value_info):
    g.value_info.remove(v)
onnx.checker.check_model(m); onnx.save(m, sys.argv[2])
if len(sys.argv) > 3:
    import onnxruntime as ort
    x = np.random.RandomState(0).rand(1, 3, 256, 256).astype(np.float32) * 255
    a = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"]).run(None, {"goruntu": x})
    b = ort.InferenceSession(sys.argv[2], providers=["CPUExecutionProvider"]).run(None, {"goruntu": x})
    for u, v in zip(a, b):
        print("sekil", u.shape, v.shape, end=" ")
        u = u[..., 1:65, 1:65] if u.shape[-1] == 66 else u; v = v[..., 1:65, 1:65] if v.shape[-1] == 67 else v
        print("en buyuk fark", float(np.abs(u - v).max()))
