"""ONNX (YOLOX-lite) -> AM67A TIDL derlemesi (edgeai-tidl-tools 11_00_06_00, x86 Ubuntu 22.04).

Ayarlar TI edgeai-modelzoo'daki yolox_tiny_lite model_config'inden alındı; kartın C7x firmware'i
11_00_00_00 olduğu için c7x_firmware_version buna göre verilir. Tespit başlığının çıkışları 16 bit
tutulur (8 bit'te YOLOX başlığı skorları bozabiliyor).

Kullanım:
  source /root/edgeai-tidl-tools/... (TIDL_TOOLS_PATH tanımlı olmalı)
  python3 derle.py --onnx model.onnx --prototxt model.prototxt --kalibrasyon <goruntu klasoru> \
                   --cikis model/direk [--karo]   # --karo: görüntüler 1920x1080, izolatör 2x2 karosu kullan
"""
import argparse
import os
import random
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as rt

BURASI = Path(__file__).resolve().parent
# repoda training/ takım klasörünün içindedir (../src); geliştirme düzeninde ../hattat/src
for aday in (BURASI.parent / "src", BURASI.parent / "hattat" / "src"):
    if (aday / "cikarim.py").exists():
        sys.path.insert(0, str(aday))
        break
from cikarim import KARO_H, KARO_W, KARO_X, KARO_Y, ag_girisi, goruntu_oku  # noqa: E402


def bas16_isimleri(onnx_yolu: Path, prototxt: Path):
    """Prototxt'teki yolo girişlerini (her ölçeğin Concat'i) besleyen evrişim çıkışları + ilk evrişim."""
    model = onnx.load(str(onnx_yolu))
    ureten = {o: n for n in model.graph.node for o in n.output}
    girisler = re.findall(r'input:\s*"([^"]+)"', prototxt.read_text())
    isimler = []
    for g in girisler:
        dugum = ureten.get(g)
        if dugum is None:
            continue
        isimler += list(dugum.input) if dugum.op_type == "Concat" else [g]
    ilk_conv = next(n for n in model.graph.node if n.op_type == "Conv")
    isimler.insert(0, ilk_conv.output[0])
    return ", ".join(dict.fromkeys(isimler))


def labels_float_yap(onnx_yolu: Path):
    """'labels' çıkışını int64'ten float32'ye çevirir (sona Cast ekler).

    TIDL'in tespit katmanı çıkışları ONNX'teki sırayla eşleşmeyebiliyor: öykünmede kutular
    (x1,y1,x2,y2,skor) int64 tanımlı 'labels' arabelleğine yazıldı ve skorlar 0'a yuvarlandı.
    İki çıkış da float olunca hangi sırada yazılırsa yazılsın veri kaybolmaz; çıkarım kodu
    5 sütunlu olanı kutu olarak seçer.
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


def kalibrasyon_tensorleri(klasor: Path, adet: int, karo: bool, giris_w: int, giris_h: int):
    dosyalar = sorted(klasor.glob("*.jpg"))
    random.Random(0).shuffle(dosyalar)
    tensorler = []
    for yol in dosyalar:
        img = goruntu_oku(yol)
        if karo:
            for y0 in KARO_Y:
                for x0 in KARO_X:
                    tensorler.append(ag_girisi(img[y0:y0 + KARO_H, x0:x0 + KARO_W], giris_w, giris_h)[0])
        else:
            tensorler.append(ag_girisi(img, giris_w, giris_h)[0])
        if len(tensorler) >= adet:
            break
    return tensorler[:adet]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--prototxt", required=True)
    ap.add_argument("--kalibrasyon", required=True)
    ap.add_argument("--cikis", required=True)
    ap.add_argument("--karo", action="store_true")
    ap.add_argument("--adet", type=int, default=24)
    ap.add_argument("--bit", type=int, default=8, choices=[8, 16], help="nicemleme (16: daha doğru, daha yavaş)")
    ap.add_argument("--esik", type=float, default=0.05,
                    help="TIDL tespit katmanının skor eşiği (dışa aktarımdaki 0.3 düşük skorlu kutuları atıp mAP'i düşürüyordu)")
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
    tensorler = kalibrasyon_tensorleri(Path(a.kalibrasyon), a.adet, a.karo, giris_w, giris_h)
    secenekler = {
        "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"],
        "artifacts_folder": str(artifacts),
        "tensor_bits": a.bit,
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
    for i, t in enumerate(tensorler):
        oturum.run(None, {giris: t})
    oturum = None
    # Derleme ara dosyaları (kalibrasyon verisi ~70 MB); çalışma anında gerekmez, repoya girmez
    shutil.rmtree(artifacts / "tempDir", ignore_errors=True)
    print("derleme bitti:", sorted(p.name for p in artifacts.iterdir()))
    allowed = artifacts / "allowedNode.txt"
    if allowed.exists():
        print("allowedNode.txt ilk satır (hızlandırıcıya düşen düğüm sayısı):", allowed.read_text().split()[0])


if __name__ == "__main__":
    main()
