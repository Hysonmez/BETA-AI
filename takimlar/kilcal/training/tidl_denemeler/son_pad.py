"""Son öğretmen/öğrenci 5x5 Conv'unun (pad 2) önüne açık Pad 2 + özdeş ReLU (girdi ReLU çıkışı, >=0) koyar, Conv pad 0.
(18.12: 3x3 Conv çıktısını doğrudan pad 2 isteyen 5x5 Conv'a vermek kartta bozuk ve C7x'i bozuyor.)
    python son_pad.py giris.onnx cikis.onnx [kontrol]"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper
m = onnx.load(sys.argv[1]); g = m.graph
yeni = []
for n in g.node:
    k = next((list(a.ints) for a in n.attribute if a.name == "kernel_shape"), None)
    p = next((list(a.ints) for a in n.attribute if a.name == "pads"), None)
    if n.op_type == "Conv" and k == [5, 5] and p == [2, 2, 2, 2] and (".8/" in n.name):
        pa = n.name + "_spad"; g.initializer.append(numpy_helper.from_array(np.array([0, 0, 2, 2, 0, 0, 2, 2], np.int64), pa))
        yeni.append(helper.make_node("Pad", [n.input[0], pa], [n.name + "_spad_o"], name=n.name + "_spad", mode="constant"))
        yeni.append(helper.make_node("Relu", [n.name + "_spad_o"], [n.name + "_spad_r"], name=n.name + "_ozdes_relu"))
        n.input[0] = n.name + "_spad_r"
        for a in n.attribute:
            if a.name == "pads": del a.ints[:]; a.ints.extend([0, 0, 0, 0])
        print("Pad2+Relu+Conv5 pad0", n.name)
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
