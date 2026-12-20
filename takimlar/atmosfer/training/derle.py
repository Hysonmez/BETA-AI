"""ONNX (YOLOX-lite) -> AM67A TIDL derlemesi (edgeai-tidl-tools 11_00_06_00, x86 Ubuntu 22.04).

Ayarlar TI edgeai-modelzoo'daki yolox_s_lite model_config'iyle aynıdır (meta_arch_type 6,
quantization_scale_type 4, add_data_convert_ops 3). Kartın C7x firmware'i 11_00_00_00 olduğu
için c7x_firmware_version buna göre verilir. Tespit başlığının girişleri 16 bit tutulur (8 bit'te
YOLOX başlığı skorları bozabiliyor). Kalibrasyon, çıkarımdakiyle aynı biçimde hazırlanan eğitim
karolarıyla yapılır (320x320 karo -> ağ girişine büyütme).

Kullanım (TIDL_TOOLS_PATH tanımlı olmalı):
  python3 derle.py --onnx model.onnx --prototxt model.prototxt --kalibrasyon <karo klasoru> --cikis ../model/dedektor
"""
import argparse
import os
import random
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as rt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tespit import ag_girisi  # noqa: E402


def bas16_isimleri(onnx_yolu, prototxt):
    """Prototxt'teki yolo girişlerini (her ölçeğin Concat'i) besleyen evrişim çıkışları + ilk evrişim."""
    model = onnx.load(str(onnx_yolu))
    ureten = {o: n for n in model.graph.node for o in n.output}
    isimler = []
    for g in re.findall(r'input:\s*"([^"]+)"', Path(prototxt).read_text()):
        dugum = ureten.get(g)
        if dugum is None:
            continue
        isimler += list(dugum.input) if dugum.op_type == "Concat" else [g]
    ilk_conv = next(n for n in model.graph.node if n.op_type == "Conv")
    isimler.insert(0, ilk_conv.output[0])
    return ", ".join(dict.fromkeys(isimler))


def labels_float_yap(onnx_yolu):
    """'labels' çıkışını int64'ten float32'ye çevirir (sona Cast ekler).

    TIDL'in tespit katmanı çıkışları ONNX'teki sırayla eşleşmeyebiliyor; kutular int64 tanımlı
    'labels' arabelleğine yazılırsa skorlar 0'a yuvarlanır. İki çıkış da float olunca hangi sırada
    yazılırsa yazılsın veri kaybolmaz; çıkarım kodu 5 sütunlu olanı kutu olarak seçer.
    """
    model = onnx.load(str(onnx_yolu))
    cikis = next(o for o in model.graph.output if o.name == "labels")
    if cikis.type.tensor_type.elem_type == onnx.TensorProto.FLOAT:
        return
    for dugum in model.graph.node:
        dugum.output[:] = ["labels_i64" if o == "labels" else o for o in dugum.output]
    model.graph.node.append(onnx.helper.make_node("Cast", ["labels_i64"], ["labels"],
                                                  to=onnx.TensorProto.FLOAT, name="labels_float"))
    cikis.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
    onnx.checker.check_model(model)
    onnx.save(model, str(onnx_yolu))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--prototxt", required=True)
    ap.add_argument("--kalibrasyon", required=True, help="eğitim karoları (jpg)")
    ap.add_argument("--cikis", required=True)
    ap.add_argument("--adet", type=int, default=32)
    ap.add_argument("--esik", type=float, default=0.03, help="TIDL tespit katmanının skor eşiği")
    a = ap.parse_args()

    cikis = Path(a.cikis)
    artifacts = cikis / "artifacts"
    if artifacts.exists():
        shutil.rmtree(artifacts)
    artifacts.mkdir(parents=True)
    shutil.copy(a.onnx, cikis / "model.onnx")
    proto = Path(a.prototxt).read_text()
    (cikis / "model.prototxt").write_text(
        re.sub(r"confidence_threshold:\s*[0-9.]+", f"confidence_threshold: {a.esik}", proto))
    labels_float_yap(cikis / "model.onnx")

    boyut = onnx.load(str(cikis / "model.onnx")).graph.input[0].type.tensor_type.shape.dim
    giris_h, giris_w = boyut[2].dim_value, boyut[3].dim_value
    print(f"ağ girişi: {giris_w}x{giris_h}")
    # İçinde hedef olan karolar öne: kalibrasyon küçük hedefin etkinlik aralığını görsün
    dosyalar = sorted(Path(a.kalibrasyon).glob("*.jpg"))
    random.Random(0).shuffle(dosyalar)
    tensorler = [ag_girisi(cv2.imread(str(y)), giris_w, giris_h)[0] for y in dosyalar[:a.adet]]

    secenekler = {
        "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"],
        "artifacts_folder": str(artifacts),
        "tensor_bits": 8,
        "debug_level": 1,
        "accuracy_level": 1,
        "advanced_options:calibration_frames": len(tensorler),
        "advanced_options:calibration_iterations": 12,
        "advanced_options:quantization_scale_type": 4,
        "advanced_options:high_resolution_optimization": 0,
        "advanced_options:pre_batchnorm_fold": 1,
        "advanced_options:activation_clipping": 1,
        "advanced_options:weight_clipping": 1,
        "advanced_options:bias_calibration": 1,
        "advanced_options:add_data_convert_ops": 3,
        "advanced_options:output_feature_16bit_names_list": bas16_isimleri(cikis / "model.onnx", cikis / "model.prototxt"),
        "advanced_options:c7x_firmware_version": "11_00_00_00",
        "object_detection:meta_arch_type": 6,
        "object_detection:meta_layers_names_list": str(cikis / "model.prototxt"),
    }
    print("16 bit katmanlar:", secenekler["advanced_options:output_feature_16bit_names_list"])
    so = rt.SessionOptions()
    so.graph_optimization_level = rt.GraphOptimizationLevel.ORT_DISABLE_ALL
    oturum = rt.InferenceSession(str(cikis / "model.onnx"), sess_options=so,
                                 providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                 provider_options=[secenekler, {}])
    giris = oturum.get_inputs()[0].name
    for t in tensorler:
        oturum.run(None, {giris: t})
    oturum = None
    # Derleme ara dosyaları çalışma anında gerekmez, repoya girmez
    shutil.rmtree(artifacts / "tempDir", ignore_errors=True)
    print("derleme bitti:", sorted(p.name for p in artifacts.iterdir()))
    allowed, meta = artifacts / "allowedNode.txt", artifacts / "onnxrtMetaData.txt"
    if allowed.exists() and meta.exists():
        # allowedNode.txt: alt çizge sayısı, sonra her alt çizge için düğüm sayısı + düğüm sıraları
        sayilar = [int(x) for x in allowed.read_text().split()]
        alt, i, tidl = sayilar[0], 1, 0
        for _ in range(alt):
            tidl += sayilar[i]
            i += sayilar[i] + 1
        toplam = int(meta.read_text().split("numGraphNodes=")[1].split()[0])
        print(f"hızlandırıcıda: {tidl}/{toplam} düğüm, {alt} alt çizge")
    net = next(artifacts.glob("*_tidl_net.bin"), None)
    if net is not None:
        print("tidl_net.bin başlığı: 0x%08x (beklenen 0x20250429)" % int.from_bytes(net.read_bytes()[:4], "little"))


if __name__ == "__main__":
    main()
