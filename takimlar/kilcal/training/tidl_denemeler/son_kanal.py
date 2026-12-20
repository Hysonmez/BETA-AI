"""Son öğretmen/öğrenci 5x5 Conv'unu girdi kanalı yarılarına böler: Split(axis 1) -> 2 Conv -> Add (filtre başı ağırlık
256*25 -> 128*25; 18.12 kartta son Conv bozuk). python son_kanal.py giris.onnx cikis.onnx [kontrol]"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper
m = onnx.load(sys.argv[1]); g = m.graph
ilk = {i.name: i for i in g.initializer}
yeni = []
for n in g.node:
    k = next((list(a.ints) for a in n.attribute if a.name == "kernel_shape"), None)
    if n.op_type == "Conv" and k == [5, 5] and ".8/" in n.name:
        w = numpy_helper.to_array(ilk[n.input[1]]); b = numpy_helper.to_array(ilk[n.input[2]]); c = w.shape[1] // 2
        sp = [n.name + "_ka", n.name + "_kb"]
        yeni.append(helper.make_node("Split", [n.input[0]], sp, name=n.name + "_split", axis=1, split=[c, c]))  # opset 11
        cik = []
        for j, (s, wj) in enumerate(zip(sp, (w[:, :c], w[:, c:]))):
            wa, ba = f"{n.name}_y{j}_w", f"{n.name}_y{j}_b"
            g.initializer.append(numpy_helper.from_array(wj.copy(), wa))
            g.initializer.append(numpy_helper.from_array((b if j == 0 else np.zeros_like(b)).astype(np.float32), ba))
            cv = helper.make_node("Conv", [s, wa, ba], [f"{n.name}_y{j}_o"], name=f"{n.name}_y{j}"); cv.attribute.extend(n.attribute)
            yeni.append(cv); cik.append(cv.output[0])
        yeni.append(helper.make_node("Add", cik, [n.output[0]], name=n.name + "_topla"))
        print("girdi kanali ikiye bolundu", n.name, w.shape); continue
    yeni.append(n)
del g.node[:]; g.node.extend(yeni)
for v in list(g.value_info): g.value_info.remove(v)
onnx.checker.check_model(m); onnx.save(m, sys.argv[2])
if "kontrol" in sys.argv:
    import onnxruntime as ort
    x = np.random.RandomState(0).rand(1, 3, 256, 256).astype(np.float32) * 255
    a = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"]).run(None, {"goruntu": x})
    b = ort.InferenceSession(sys.argv[2], providers=["CPUExecutionProvider"]).run(None, {"goruntu": x})
    for u, v in zip(a, b): print("en buyuk fark", u.shape, float(np.abs(u - v).max()))
