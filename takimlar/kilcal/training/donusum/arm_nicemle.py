"""Hibrit modelin ARM parçasını (arm.onnx) statik INT8'e çevirir (QLinearConv, kanal başı). Kalibrasyon girdileri,
C7x parçasının (c7x.onnx) CPU FP32 çıktısıdır.
    python arm_nicemle.py hib_klasoru kalib_klasoru [sayi] -> hib_klasoru/arm_q8.onnx"""
import glob, sys, tempfile
import numpy as np, onnx, onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
d, kal = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
c7x = ort.InferenceSession(d + "/c7x.onnx", providers=["CPUExecutionProvider"]); adlar = [o.name for o in c7x.get_outputs()]
liste = sorted(glob.glob(kal + "/*.jpg") + glob.glob(kal + "/*.png") + glob.glob(kal + "/*.JPG"))[:n]
class Okur(CalibrationDataReader):
    def __init__(s): s.l = list(liste)
    def get_next(s):
        if not s.l: return None
        img = Image.open(s.l.pop(0)).convert("RGB").resize((256, 256), Image.BILINEAR)
        return dict(zip(adlar, c7x.run(None, {"goruntu": np.asarray(img, np.float32).transpose(2, 0, 1)[None]})))
on = tempfile.mktemp(suffix=".onnx"); quant_pre_process(d + "/arm.onnx", on, skip_symbolic_shape=True)
convs = [x.name for x in onnx.load(on).graph.node if x.op_type == "Conv"]
quantize_static(on, d + "/arm_q8.onnx", Okur(), quant_format=QuantFormat.QOperator, per_channel=True,
                activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, nodes_to_quantize=convs,
                op_types_to_quantize=["Conv"], calibrate_method=CalibrationMethod.MinMax)
m = onnx.load(d + "/arm_q8.onnx"); kul = {x.domain for x in m.graph.node} | {""}
k = [x for x in m.opset_import if x.domain in kul]; del m.opset_import[:]; m.opset_import.extend(k)
onnx.checker.check_model(m); onnx.save(m, d + "/arm_q8.onnx"); print("arm_q8", len(convs), "Conv,", len(liste), "görüntü")
# kontrol: 4 test görüntüsünde FP32 / INT8 çıkış korelasyonu
f32 = ort.InferenceSession(d + "/arm.onnx", providers=["CPUExecutionProvider"])
q8 = ort.InferenceSession(d + "/arm_q8.onnx", providers=["CPUExecutionProvider"])
for p in liste[-4:]:
    img = Image.open(p).convert("RGB").resize((256, 256), Image.BILINEAR)
    f = dict(zip(adlar, c7x.run(None, {"goruntu": np.asarray(img, np.float32).transpose(2, 0, 1)[None]})))
    print([round(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), 4) for a, b in zip(f32.run(None, f), q8.run(None, f))])
