"""AveragePool(k2, s2, pad0) -> derinlemesine Conv 2x2 stride 2 (ağırlık 0,25, group=C). FP32 eşdeğer.
18.12 kart: TIDL 16 bitte Conv + AvgPool k2s2 içeren ağ oluşturulamıyor ya da 2. çalıştırmada takılıyor.
    python havuz_conv.py giris.onnx cikis.onnx [kontrol]"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference
m = onnx.load(sys.argv[1]); g = m.graph
si = shape_inference.infer_shapes(m)
kanal = {v.name: v.type.tensor_type.shape.dim[1].dim_value for v in list(si.graph.value_info) + list(si.graph.output) if len(v.type.tensor_type.shape.dim) > 1}
yeni = []
for n in g.node:
    if n.op_type == "AveragePool":
        at = {a.name: list(a.ints) for a in n.attribute if a.ints}
        assert at["kernel_shape"] == [2, 2] and at["strides"] == [2, 2] and not any(at.get("pads", [0])), at
        c = kanal[n.input[0]]; w = n.name + "_w"
        g.initializer.append(numpy_helper.from_array(np.full((c, 1, 2, 2), 0.25, np.float32), w))
        yeni.append(helper.make_node("Conv", [n.input[0], w], list(n.output), name=n.name + "_dconv",
                                     group=c, kernel_shape=[2, 2], strides=[2, 2], pads=[0, 0, 0, 0]))
        print("havuz -> dconv", n.name, c)
    else:
        yeni.append(n)
del g.node[:]; g.node.extend(yeni)
onnx.checker.check_model(m); onnx.save(m, sys.argv[2])
if "kontrol" in sys.argv:
    import onnxruntime as ort
    x = np.random.RandomState(0).rand(1, 3, 256, 256).astype(np.float32) * 255
    A = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"]).run(None, {"goruntu": x})
    B = ort.InferenceSession(sys.argv[2], providers=["CPUExecutionProvider"]).run(None, {"goruntu": x})
    print("en buyuk fark", [float(np.abs(a - b).max()) for a, b in zip(A, B)])
