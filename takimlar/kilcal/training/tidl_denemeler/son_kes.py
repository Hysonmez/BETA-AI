"""Çıkış Conv'larını iç katman yapar: ardına çift boyutlu Slice konur, çıkışlar asıl 64x64 olur (18.12 kart: yalnız
çıkışa doğrudan yazan son Conv'lar bozuk). k5f2 çıktısından başlar:
  - öğretmen/öğrenci son Conv (68x68, ortadaki 64 ofset 2) -> Conv ardından H ve W için Slice [2:66]
    (öğretmen normalizasyonu Mul+Add Slice'tan sonra kalır)
  - AE son Conv 3x3 pad1 (64) -> pad 2 (66) + Slice [1:65]
    python son_kes.py giris.onnx cikis.onnx [kontrol]"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper
m = onnx.load(sys.argv[1]); g = m.graph
uretici = {o: n for n in g.node for o in n.output}
def kes_ekle(n, bas, son):
    eski = n.output[0]; n.output[0] = eski + "_tam"; girdi = n.output[0]; dug = []
    for j, eksen in enumerate((2, 3)):
        o = f"{n.name}_kes{j}"
        for kk, v in (("_bas", bas), ("_son", son), ("_eksen", eksen)):
            g.initializer.append(numpy_helper.from_array(np.array([v], np.int64), o + kk))
        c = eski if j == 1 else o + "_o"
        dug.append(helper.make_node("Slice", [girdi, o + "_bas", o + "_son", o + "_eksen"], [c], name=o)); girdi = c
    return dug
ekle = {}
for cikis in ("ogretmen", "ogrenci", "ae"):
    n = uretici[cikis]
    conv = uretici[uretici[n.input[0]].input[0]] if n.op_type == "Add" else n
    assert conv.op_type == "Conv", conv.op_type
    k = next(list(a.ints) for a in conv.attribute if a.name == "kernel_shape")
    if cikis == "ae":
        assert k == [3, 3]
        for a in conv.attribute:
            if a.name == "pads": del a.ints[:]; a.ints.extend([2, 2, 2, 2])
        ekle[conv.name] = kes_ekle(conv, 1, 65)
    else:
        assert k == [5, 5]; ekle[conv.name] = kes_ekle(conv, 2, 66)
    print("Slice eklendi", cikis, conv.name)
yeni = []
for n in g.node:
    yeni.append(n); yeni.extend(ekle.get(n.name, []))
del g.node[:]; g.node.extend(yeni)
for v in list(g.value_info): g.value_info.remove(v)
for o in g.output:
    for d in o.type.tensor_type.shape.dim[2:]:
        d.ClearField("dim_param"); d.dim_value = 64
onnx.checker.check_model(m); onnx.save(m, sys.argv[2])
if "kontrol" in sys.argv:
    import onnxruntime as ort
    x = np.random.RandomState(0).rand(1, 3, 256, 256).astype(np.float32) * 255
    A = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"]).run(None, {"goruntu": x})
    s = ort.InferenceSession(sys.argv[2], providers=["CPUExecutionProvider"]); B = s.run(None, {"goruntu": x})
    for o, u, v in zip(s.get_outputs(), A, B):
        ou = (u.shape[-1] - 64) // 2; u = u[..., ou:ou + 64, ou:ou + 64]
        print("en buyuk fark", o.name, v.shape, float(np.abs(u - v).max()))
