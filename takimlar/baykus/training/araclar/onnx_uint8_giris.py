"""ONNX modelin girişini uint8 yapar (29.11.2026): 'images' artık uint8 NCHW 0-255, hemen ardından Cast→float32.
Amaç: kartta giriş arabelleği 4 kat küçülür, float32→sabit nokta çevirisi ana işlemciden kalkar
(kart-icin/HIZ_DENEMESI.md: giriş kopyası ~6 ms). Kullanım: onnx_uint8_giris.py girdi.onnx cikti.onnx"""
import sys

import onnx
from onnx import TensorProto, helper

m = onnx.load(sys.argv[1])
g = m.graph
giris = g.input[0]
ad = giris.name
assert giris.type.tensor_type.elem_type == TensorProto.FLOAT, "giriş zaten float değil"
ic = ad + "_float"
for n in g.node:  # girişi kullanan düğümler artık Cast çıkışını okur
    for i, x in enumerate(n.input):
        if x == ad:
            n.input[i] = ic
g.node.insert(0, helper.make_node("Cast", [ad], [ic], to=TensorProto.FLOAT, name="giris_uint8_cast"))
giris.type.tensor_type.elem_type = TensorProto.UINT8
# Cast çıkışının boyutu yazılmazsa TIDL Cast'i ve ilk evrişimi "Unknown input dimension" diye CPU'ya bırakır
m = onnx.shape_inference.infer_shapes(m)
onnx.checker.check_model(m)
onnx.save(m, sys.argv[2])
print("tamam:", sys.argv[2])
