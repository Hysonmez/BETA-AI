"""Pad'siz hibrit C7x modelini (c7x_dc.onnx) üç ayrı TIDL parçasına böler; her parça Relu ÖNCESİ Conv çıkışını verir.
(18.12: ağın son katmanı Conv+Relu olunca TIDL 16 bit çıkışı yanlış (işaretsiz/işaretli karışması, emülatörde de);
Conv çıkışı doğru, kor 0,9996). Relu ARM parçasının başına eklenir.
    python parcala.py c7x_dc.onnx arm.onnx arm_q8.onnx cikis_onegi    -> <onek>_{ogretmen,ogrenci,ae}.onnx, <onek>_arm{,_q8}.onnx"""
import sys
import onnx
from onnx import helper, utils
c7x, arm, armq, onek = sys.argv[1:5]
ciks = {"ogretmen": "/ogretmen/ogretmen.6/Conv_output_0", "ogrenci": "/ogrenci/ogrenci.6/Conv_output_0",
        "ae": "/ae/cozucu/cozucu.24/Conv_output_0"}
relu = {"/ogretmen/ogretmen.6/Conv_output_0": "/ogretmen/ogretmen.7/Relu_output_0",
        "/ogrenci/ogrenci.6/Conv_output_0": "/ogrenci/ogrenci.7/Relu_output_0",
        "/ae/cozucu/cozucu.24/Conv_output_0": "/ae/cozucu/cozucu.25/Relu_output_0"}
for ad, c in ciks.items():
    utils.extract_model(c7x, f"{onek}_{ad}.onnx", ["goruntu"], [c])
for kaynak, hedef in ((arm, f"{onek}_arm.onnx"), (armq, f"{onek}_arm_q8.onnx")):
    m = onnx.load(kaynak); g = m.graph
    eski = {i.name: i for i in g.input}
    for c, r in relu.items():
        gi = eski[r]; yeni = onnx.ValueInfoProto(); yeni.CopyFrom(gi); yeni.name = c
        g.input.remove(gi); g.input.append(yeni)
        g.node.insert(0, helper.make_node("Relu", [c], [r], name=r + "_arm"))
    onnx.checker.check_model(m); onnx.save(m, hedef)
print("parcalar", onek)
