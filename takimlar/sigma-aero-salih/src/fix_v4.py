import os
import shutil
import onnx
from onnx import helper as h, shape_inference as si

src = "model/curve_denoise_v4_240x320.onnx.orig"
dst = "model/curve_denoise_v4_240x320.onnx"
if not os.path.exists(src):
    shutil.copy2(dst, src)

m = onnx.load(src)
g = m.graph
nodes = []
for n in g.node:
    if n.op_type == "GlobalAveragePool":
        x, y = n.input[0], n.output[0]
        nodes += [
            h.make_node("AveragePool", [x], [y + "1"], kernel_shape=[2, 2], strides=[2, 2]),
            h.make_node("GlobalAveragePool", [y + "1"], [y]),
        ]
    else:
        nodes.append(n)

del g.node[:]
g.node.extend(nodes)
del g.value_info[:]
onnx.save(si.infer_shapes(m), dst)
print("fix_v4 OK ->", dst)

