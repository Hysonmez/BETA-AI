"""4x4 adım 1 Conv'ları kartta doğru çalışan biçime çevirir (18.12 ölçümleri: 4x4 Conv çıktısı girişten dar olunca kart
W+1 satır aralığıyla yazıyor; asimetrik Pad katmanı derleyici emülatöründe segfault):
  - Pad(2,2)+Conv4x4 pad1 -> Pad(2,2) + Conv5x5 pad2 ("same", çıkış=giriş), W5[1:,1:]=W4, ReLU sonrası iki tek eksenli
    Slice [0:n-1] (fazladan son satır/sütun atılır)
  - son Conv4x4 pad1 (66) -> Conv5x5 pad2, W5[1:,1:]=W4 (67; cikarim ortadaki 64x64, ofset 1)
ozk5 (kirpsiz2 kip 4 + ae_reshape) çıktısından başlar. FP32 birebir.
    python k5s.py ozk5.onnx cikis.onnx [kontrol]
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper
m = onnx.load(sys.argv[1]); g = m.graph
ilk = {i.name: i for i in g.initializer}
uretici = {o: n for n in g.node for o in n.output}
tuketici = {}
for n in g.node:
    for i in n.input: tuketici.setdefault(i, []).append(n)
def ozn(n, ad, v=None):
    return next((list(a.ints) for a in n.attribute if a.name == ad), v)
def ayarla(n, ad, deger):
    for a in n.attribute:
        if a.name == ad:
            del a.ints[:]; a.ints.extend(deger)
def pad_var(n):
    u = uretici.get(n.input[0])
    if u is not None and u.op_type == "Relu" and u.name.endswith("_ozdes_relu"):
        u = uretici.get(u.input[0])
    return u is not None and u.op_type == "Pad"
ek = {}  # relu çıkışı -> eklenecek slice düğümleri
yeniden = {}
for n in g.node:
    if n.op_type != "Conv" or ozn(n, "kernel_shape") != [4, 4] or ozn(n, "strides", [1, 1]) != [1, 1]: continue
    w = numpy_helper.to_array(ilk[n.input[1]]); w5 = np.zeros(w.shape[:2] + (5, 5), np.float32); w5[:, :, 1:, 1:] = w
    ad = n.input[1] + "_k5"; g.initializer.append(numpy_helper.from_array(w5, ad)); n.input[1] = ad
    ayarla(n, "kernel_shape", [5, 5]); ayarla(n, "pads", [2, 2, 2, 2])
    if pad_var(n):
        r = tuketici[n.output[0]]; assert len(r) == 1 and r[0].op_type == "Relu", n.name
        r = r[0]; cik = r.output[0]; ara = cik + "_tam"; r.output[0] = ara
        dugum = []; girdi = ara
        for j, eksen in enumerate((2, 3)):
            o = f"{n.name}_kes{j}"
            for kk, v in (("_bas", 0), ("_son", -1), ("_eksen", eksen)):
                g.initializer.append(numpy_helper.from_array(np.array([v], np.int64), o + kk))
            c = cik if j == 1 else o + "_o"
            dugum.append(helper.make_node("Slice", [girdi, o + "_bas", o + "_son", o + "_eksen"], [c], name=o)); girdi = c
        ek[r.name] = dugum; print("Conv5 same + Slice", n.name)
    else:
        print("son Conv5 (67)", n.name)
yeni = []
for n in g.node:
    yeni.append(n); yeni.extend(ek.get(n.name, []))
del g.node[:]; g.node.extend(yeni)
for v in list(g.value_info): g.value_info.remove(v)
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
