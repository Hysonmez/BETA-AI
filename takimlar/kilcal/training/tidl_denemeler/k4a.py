"""k5.py alternatifi: çekirdek 4x4 kalır, çıkış genişliği = giriş genişliği olsun diye Conv asimetrik pad alır.
  - Pad(2,2)+Conv4x4 pad1 -> Pad(önce 2, sonra 1) + Conv4x4 pads [1,1,2,2]
  - son Conv4x4 pad1 (66) -> Conv4x4 pads [1,1,2,2] (67; cikarim ortadaki 64x64, ofset 1)
    python k4a.py ozk5.onnx cikis.onnx [kontrol]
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
def pad_bul(n):
    u = uretici.get(n.input[0])
    if u is not None and u.op_type == "Relu" and u.name.endswith("_ozdes_relu"):
        u = uretici.get(u.input[0])
    return u if u is not None and u.op_type == "Pad" else None
desen = sys.argv[4].split(",") if len(sys.argv) > 4 and sys.argv[4] != "-" else None
degisen = set()
for n in g.node:
    if n.op_type != "Conv" or ozn(n, "kernel_shape") != [4, 4] or ozn(n, "strides", [1, 1]) != [1, 1]: continue
    if desen and not any(d in n.name for d in desen): continue
    pd = pad_bul(n)
    if pd is not None and pd.name not in degisen:
        pv = numpy_helper.to_array(ilk[pd.input[1]]).copy(); assert (pv[[2, 3, 6, 7]] == 2).all(), pv
        pv[[2, 3]] = 2; pv[[6, 7]] = 1
        ad = pd.name + "_k4a"; g.initializer.append(numpy_helper.from_array(pv.astype(np.int64), ad)); pd.input[1] = ad
        degisen.add(pd.name)
    ayarla(n, "pads", [1, 1, 2, 2]); print("pads [1,1,2,2]", n.name, "(Pad 2,1)" if pd is not None else "")
for v in list(g.value_info): g.value_info.remove(v)
onnx.checker.check_model(m); onnx.save(m, sys.argv[2])
if len(sys.argv) > 3 and sys.argv[3] == "kontrol":
    import onnxruntime as ort
    x = np.random.RandomState(0).rand(1, 3, 256, 256).astype(np.float32) * 255
    a = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"]).run(None, {"goruntu": x})
    b = ort.InferenceSession(sys.argv[2], providers=["CPUExecutionProvider"]).run(None, {"goruntu": x})
    for u, v in zip(a, b):
        print("sekil", u.shape, v.shape, end=" ")
        u = u[..., 1:65, 1:65] if u.shape[-1] == 66 else u; v = v[..., 1:65, 1:65] if v.shape[-1] == 67 else v
        print("en buyuk fark", float(np.abs(u - v).max()))
