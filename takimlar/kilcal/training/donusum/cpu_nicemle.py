"""Kart CPU yolu için onnxruntime statik INT8 nicemleme (QLinearConv, kanal başı ağırlık, U8 aktivasyon).

Yalnız ağ Conv'ları nicemlenir; kanal ortalaması (kanal_ort) ve son işlem fp32 kalır. Kartın onnxruntime 1.15'i
için kullanılmayan opset alanları silinir. Girdi: cpu_varyant.py çıktısı (harita çıkışlı, 1x3x256x256, 0..255).

    python cpu_nicemle.py fp32.onnx int8.onnx --kalib kalib_klasoru [--sayi 32] [--yontem minmax]
"""
import argparse
import glob
import tempfile

import numpy as np
import onnx
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image


class Okur(CalibrationDataReader):
    def __init__(self, liste):
        self.l = list(liste)

    def get_next(self):
        if not self.l:
            return None
        img = Image.open(self.l.pop(0)).convert("RGB").resize((256, 256), Image.BILINEAR)
        return {"goruntu": np.asarray(img, np.float32).transpose(2, 0, 1)[None]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("girdi"); p.add_argument("cikti")
    p.add_argument("--kalib", required=True)
    p.add_argument("--sayi", type=int, default=32)
    p.add_argument("--yontem", default="minmax", choices=["minmax", "entropy", "percentile"])
    p.add_argument("--haric", default="", help="virgülle ayrılmış alt dizgeler; adında geçen Conv'lar fp32 kalır")
    o = p.parse_args()
    liste = sorted(glob.glob(o.kalib + "/*.jpg") + glob.glob(o.kalib + "/*.png") + glob.glob(o.kalib + "/*.JPG"))[:o.sayi]
    on = tempfile.mktemp(suffix=".onnx")
    quant_pre_process(o.girdi, on, skip_symbolic_shape=True)
    convs = [n.name for n in onnx.load(on).graph.node if n.op_type == "Conv" and "kanal_ort" not in n.name
             and not any(h and h in n.name for h in o.haric.split(","))]
    yontem = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy,
              "percentile": CalibrationMethod.Percentile}[o.yontem]
    quantize_static(on, o.cikti, Okur(liste), quant_format=QuantFormat.QOperator, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, nodes_to_quantize=convs,
                    op_types_to_quantize=["Conv"], calibrate_method=yontem)
    m = onnx.load(o.cikti)
    kul = {n.domain for n in m.graph.node} | {""}
    k = [x for x in m.opset_import if x.domain in kul]
    del m.opset_import[:]; m.opset_import.extend(k)
    onnx.checker.check_model(m); onnx.save(m, o.cikti)
    print(o.cikti, len(convs), "Conv INT8,", len(liste), "kalibrasyon görüntüsü")


if __name__ == "__main__":
    main()
