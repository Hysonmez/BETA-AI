"""TIDL + ARM hibrit: k5f2 modelini (ozk9) iki parçaya böler (18.12 kart: Conv3'e kadar her şey C7x'te kor 1,0000,
yalnız son Conv'lar bozuk).
  - c7x.onnx : goruntu -> öğretmen/öğrenci Conv3 Relu (68x68), AE son Conv girdisi (64x64)  [TIDL'de derlenir]
  - arm.onnx : bu üç tensör -> ogretmen, ogrenci, ae (64x64)                                 [CPU'da çalışır]
ARM parçasında 5x5 pad2 son Conv'lar (W5[:4,:4]=W4) asıl biçime döner: Slice [0:67] + Conv 4x4 pad0 -> ortadaki 64x64,
yani k5f2'nin 68'lik çıkışındaki ofset 2'li bölge; gereksiz sıfır çarpımı yok.
    python hibrit.py temel_pcbN_ozk9.onnx cikis_klasoru [kontrol]   -> cikis_klasoru/{c7x,arm}.onnx"""
import sys
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper, utils

giris, cik = sys.argv[1], Path(sys.argv[2]); cik.mkdir(parents=True, exist_ok=True)
m = onnx.load(giris); g = m.graph
uretici = {o: n for n in g.node for o in n.output}
ara = {}
for c in ("ogretmen", "ogrenci", "ae"):
    n = uretici[c]
    son = uretici[uretici[n.input[0]].input[0]] if n.op_type == "Add" else n
    assert son.op_type == "Conv"
    ara[c] = son.input[0]
print("ara tensörler", ara)
c7x = str(cik / "c7x.onnx")
utils.extract_model(giris, c7x, ["goruntu"], list(ara.values()))
# ARM parçası: ara tensörler -> çıkışlar
arm_tmp = str(cik / "arm_ham.onnx")
utils.extract_model(giris, arm_tmp, list(ara.values()), ["ogretmen", "ogrenci", "ae"])
a = onnx.load(arm_tmp); ag = a.graph
ini = {i.name: i for i in ag.initializer}
yeni = []
for n in ag.node:
    k = next((list(x.ints) for x in n.attribute if x.name == "kernel_shape"), None)
    if n.op_type == "Conv" and k == [5, 5]:
        W5 = numpy_helper.to_array(ini[n.input[1]])
        assert np.abs(W5[:, :, 4, :]).max() == 0 and np.abs(W5[:, :, :, 4]).max() == 0
        W4 = W5[:, :, :4, :4].copy(); ag.initializer.remove(ini[n.input[1]])
        ag.initializer.append(numpy_helper.from_array(W4, n.input[1]))
        o = n.name + "_kes"
        for kk, v in (("_bas", [0, 0]), ("_son", [67, 67]), ("_eksen", [2, 3])):
            ag.initializer.append(numpy_helper.from_array(np.array(v, np.int64), o + kk))
        yeni.append(helper.make_node("Slice", [n.input[0], o + "_bas", o + "_son", o + "_eksen"], [o], name=o))
        n.input[0] = o
        for x in n.attribute:
            if x.name == "kernel_shape": del x.ints[:]; x.ints.extend([4, 4])
            if x.name == "pads": del x.ints[:]; x.ints.extend([0, 0, 0, 0])
        print("son Conv 4x4'e döndü", n.name)
    yeni.append(n)
del ag.node[:]; ag.node.extend(yeni)
for v in list(ag.value_info): ag.value_info.remove(v)
for o in ag.output:
    for d in o.type.tensor_type.shape.dim[2:]:
        d.ClearField("dim_param"); d.dim_value = 64
onnx.checker.check_model(a); onnx.save(a, str(cik / "arm.onnx")); Path(arm_tmp).unlink()
if "kontrol" in sys.argv:
    import onnxruntime as ort
    x = np.random.RandomState(0).rand(1, 3, 256, 256).astype(np.float32) * 255
    S = lambda p: ort.InferenceSession(p, providers=["CPUExecutionProvider"])
    A = S(giris).run(None, {"goruntu": x})
    s1 = S(c7x); r1 = s1.run(None, {"goruntu": x})
    s2 = S(str(cik / "arm.onnx")); B = s2.run(None, dict(zip([o.name for o in s1.get_outputs()], r1)))
    for o, u, v in zip(s2.get_outputs(), A, B):
        ou = (u.shape[-1] - 64) // 2; u = u[..., ou:ou + 64, ou:ou + 64]
        print("en buyuk fark", o.name, v.shape, float(np.abs(u - v).max()))
