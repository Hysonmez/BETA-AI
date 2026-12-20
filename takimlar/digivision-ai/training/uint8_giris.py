"""ONNX girişini uint8 yapar (ilk düğüm Cast->float). Kartta A53'te float dönüşümü ve 4 kat
büyük tensör kopyası kalkar; TIDL dönüşümü C7x'te yapar.
Kullanım: python uint8_giris.py girdi.onnx cikti.onnx"""
import sys
import onnx
from onnx import helper, TensorProto
m = onnx.load(sys.argv[1]); g = m.graph
gir = g.input[0]; eski = gir.name
gir.type.tensor_type.elem_type = TensorProto.UINT8
yeni = eski + '_f32'
for n in g.node:
    for i, x in enumerate(n.input):
        if x == eski:
            n.input[i] = yeni
g.node.insert(0, helper.make_node('Cast', [eski], [yeni], to=TensorProto.FLOAT, name='giris_cast'))
onnx.checker.check_model(m); onnx.save(m, sys.argv[2]); print('tamam', sys.argv[2])
