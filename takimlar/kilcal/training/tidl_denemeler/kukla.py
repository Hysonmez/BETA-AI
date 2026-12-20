"""Her çıkışa (ogretmen, ogrenci, ae) ek bir tüketici (AvgPool k2 s2 -> 'kukla_<ad>' çıkışı) ekler; çıkış Conv'unun
arabelleği iç arabellek olur, DataLayer kopyalar. (18.12 tanı: kartta yalnız çıkışa giden son katmanlar bozuk.)
    python kukla.py giris.onnx cikis.onnx"""
import sys
import onnx
from onnx import helper, TensorProto
m = onnx.load(sys.argv[1]); g = m.graph
for ad in ("ogretmen", "ogrenci", "ae"):
    g.node.append(helper.make_node("AveragePool", [ad], ["kukla_" + ad], name="kukla_" + ad, kernel_shape=[2, 2], strides=[2, 2]))
    g.output.append(helper.make_tensor_value_info("kukla_" + ad, TensorProto.FLOAT, ["n", "c", "h", "w"]))
onnx.checker.check_model(m); onnx.save(m, sys.argv[2]); print("kukla eklendi")
