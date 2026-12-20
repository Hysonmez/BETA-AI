"""Son Conv'ları da C7x'e alan parçalar (duz + havuz_conv çıktısından).
c7x_dc.onnx ile arm.onnx (FP32) birleştirilir; ARM'daki son Conv 'Pad(2,2,1,1) + 4x4 pad0' -> '5x5 pad2, W5[:4,:4]=W4'
(birebir aynı). Çıkış parçaları:
  <onek>_ogretmen_tam.onnx : goruntu -> ogretmen  (C7x_1; Relu'lar derlemede deny_list ile ARM'da)
  <onek>_ogrenci_tam.onnx  : goruntu -> ogrenci   (C7x_2)
  <onek>_ae_tam.onnx       : goruntu -> ae        (ARM)
  <onek>_birim_arm.onnx    : 3 girdi -> 3 çıkış (Identity; cikarim.py hibrit düzeni için)
    python tam_parca.py c7x_dc.onnx arm.onnx onek [kontrol]"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, utils, TensorProto

c7x_yol, arm_yol, onek = sys.argv[1:4]
a = onnx.load(c7x_yol); b = onnx.load(arm_yol)
g = a.graph
g.node.extend(b.graph.node); g.initializer.extend(b.graph.initializer)
del g.output[:]; g.output.extend(b.graph.output)
ini = {i.name: i for i in g.initializer}
uretici = {o: n for n in g.node for o in n.output}
sil = set()
for n in g.node:
    k = next((list(x.ints) for x in n.attribute if x.name == "kernel_shape"), None)
    if n.op_type == "Conv" and k == [4, 4] and n.input[0] in uretici and uretici[n.input[0]].op_type == "Pad":
        pad = uretici[n.input[0]]
        p = numpy_helper.to_array(ini[pad.input[1]]).tolist()
        assert p == [0, 0, 2, 2, 0, 0, 1, 1], p
        W4 = numpy_helper.to_array(ini[n.input[1]])
        W5 = np.zeros(W4.shape[:2] + (5, 5), W4.dtype); W5[:, :, :4, :4] = W4
        g.initializer.remove(ini[n.input[1]]); g.initializer.append(numpy_helper.from_array(W5, n.input[1]))
        n.input[0] = pad.input[0]; sil.add(pad.name)
        for x in n.attribute:
            if x.name == "kernel_shape": del x.ints[:]; x.ints.extend([5, 5])
            if x.name == "pads": del x.ints[:]; x.ints.extend([2, 2, 2, 2])
        print("son Conv 5x5 pad2", n.name)
yeni = [n for n in g.node if n.name not in sil]
del g.node[:]; g.node.extend(yeni)
for v in list(g.value_info): g.value_info.remove(v)
kul = {i for n in g.node for i in n.input}
for i in list(g.initializer):
    if i.name not in kul: g.initializer.remove(i)
onnx.checker.check_model(a)
birlesik = f"{onek}_birlesik.onnx"; onnx.save(a, birlesik)
for c in ("ogretmen", "ogrenci", "ae"):
    utils.extract_model(birlesik, f"{onek}_{c}_tam.onnx", ["goruntu"], [c])
# birim ARM modeli
gir = [helper.make_tensor_value_info(c + "_c7x", TensorProto.FLOAT, [1, k, 64, 64]) for c, k in (("ogretmen", 384), ("ogrenci", 768), ("ae", 384))]
cik = [helper.make_tensor_value_info(c, TensorProto.FLOAT, [1, k, 64, 64]) for c, k in (("ogretmen", 384), ("ogrenci", 768), ("ae", 384))]
dug = [helper.make_node("Identity", [c + "_c7x"], [c], name=c + "_birim") for c in ("ogretmen", "ogrenci", "ae")]
m = helper.make_model(helper.make_graph(dug, "birim", gir, cik), opset_imports=[helper.make_opsetid("", 11)])
m.ir_version = a.ir_version; onnx.checker.check_model(m); onnx.save(m, f"{onek}_birim_arm.onnx")
if "kontrol" in sys.argv:
    import onnxruntime as ort
    x = np.random.RandomState(0).rand(1, 3, 256, 256).astype(np.float32) * 255
    S = lambda p: ort.InferenceSession(p, providers=["CPUExecutionProvider"])
    r1 = S(c7x_yol); ara = dict(zip([o.name for o in r1.get_outputs()], r1.run(None, {"goruntu": x})))
    A = S(arm_yol).run(None, ara)
    for i, c in enumerate(("ogretmen", "ogrenci", "ae")):
        B = S(f"{onek}_{c}_tam.onnx").run(None, {"goruntu": x})[0]
        print("en buyuk fark", c, float(np.abs(A[i] - B).max()))
