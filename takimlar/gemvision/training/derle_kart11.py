#!/usr/bin/env python3
"""
Eğitilen modeli kartın SDK'sına (t3-gem-o1-edgeai 11.0) uygun TIDL araçlarıyla 8-bit derler.

Gerekçe: ModelMaker'ın indirdiği TIDL araçları (11_00_08_00), kartın C7x yazılımının kabul
etmediği bir ağ biçimi sürümü üretir (kart "Node kernel init failed" hatası verir). Bu betik aynı
modeli 11_00_06_00 araçlarıyla yeniden derler. İstenirse ModelMaker'ın ürettiği nicemleme
parametreleri (qparams.prototxt) kullanılarak kalibrasyon korunur. model/ klasöründeki paket bu
betikle üretilmiştir.

Gerekenler (bilgisayarda, WSL2 Ubuntu 22.04):
  - onnxruntime-tidl (ModelMaker kurulumuyla gelen sürüm), numpy ve Pillow
  - AM67A için TIDL araçları 11_00_06_00 (tidl_tools klasörü)
  - ModelMaker derleme çalışma klasörü: <run>/compilation/work/ss-8710
    (içinde config.yaml, param.yaml, dataset.yaml, model/model_best.onnx,
     model/model_best_qparams.prototxt bulunur)
  - Kalibrasyon görüntüleri: donustur_tugraz.py çıktısı (images/ ve annotations/instances_train.json)

Kullanım:
  export TIDL_TOOLS_PATH=<tidl_tools yolu>  LD_LIBRARY_PATH=<tidl_tools yolu>
  python3 derle_kart11.py <çalışma klasörü> <çıkış klasörü> <tidl_tools yolu> [--veri ~/data/tugraz_coco]

Çıkış klasörü = model/ yapısı (model/, artifacts/, param.yaml). Doğrulama:
artifacts/subgraph_0_tidl_net.bin dosyasının ilk 4 baytı "29 04 25 20" olmalı
(kartın beklediği ağ sürümü 0x20250429):  xxd -l4 <çıkış>/artifacts/subgraph_0_tidl_net.bin

Ortam değişkenleri (isteğe bağlı):
  NOPROTO=1   qparams.prototxt kullanılmaz, kalibrasyon baştan yapılır. ONNX grafiği
              değiştirildiğinde (ör. son_resize_cikar.py) prototxt grafiğe uymadığı için gereklidir.
              Grafik değiştirilmeden yalnızca NOPROTO ile derlendiğinde kartta mIoU 78,8'de kalmıştır.
  DENY=<tip>  deny_list:layer_type, ör. DENY=Resize (o tipteki katmanlar ARM CPU'da çalışır)
  DENYNAME=<ad>  deny_list:layer_name, ör. DENYNAME=/decoders.0/upsample2/Resize
  BITS=16, QST=<n>  tensor_bits / quantization_scale_type (denenmiş, doğrulukta kazanım gözlenmemiştir)

model/ klasöründeki güncel paket aşağıdaki adımlarla üretilmiştir:
  python3 son_resize_cikar.py <paket>/model/model_best.onnx <yeni>/model/model_best.onnx
  NOPROTO=1 python3 derle_kart11.py <yeni> <çıkış> $TIDL_TOOLS_PATH
(<yeni>: eski paketin kopyası; config.yaml, param.yaml, dataset.yaml burada da bulunur.)
"""
import argparse
import json
import os
import shutil

import numpy as np
import onnxruntime as ort
from PIL import Image

GIRIS = 512   # modelin giriş boyutu (param.yaml)


def derleme_secenekleri(araclar, artifacts, kalibrasyon, proto):
    """ModelMaker'ın derleme ayarlarıyla (param.yaml -> runtime_options) aynı TIDL seçenekleri."""
    opt = {
        "platform": "J7", "tidl_tools_path": araclar, "artifacts_folder": artifacts,
        "tensor_bits": int(os.environ.get("BITS", 8)), "import": "yes",
        "advanced_options:quantization_scale_type": int(os.environ.get("QST", 4)),
        "accuracy_level": 1, "debug_level": 0, "inference_mode": 0,
        "advanced_options:high_resolution_optimization": 0, "advanced_options:pre_batchnorm_fold": 1,
        "advanced_options:calibration_frames": kalibrasyon, "advanced_options:calibration_iterations": 8,
        "advanced_options:activation_clipping": 1, "advanced_options:weight_clipping": 1,
        "advanced_options:bias_calibration": 1, "advanced_options:add_data_convert_ops": 3,
        "ti_internal_nc_flag": 83886080,
    }
    if proto:
        opt["advanced_options:quant_params_proto_path"] = proto
    if os.environ.get("DENY"):
        opt["deny_list:layer_type"] = os.environ["DENY"]
    if os.environ.get("DENYNAME"):
        opt["deny_list:layer_name"] = os.environ["DENYNAME"]
    return opt


def main():
    ap = argparse.ArgumentParser(description="Modeli kartın SDK'sına uygun TIDL araçlarıyla 8-bit derler.")
    ap.add_argument("calisma", help="ModelMaker compilation/work/ss-8710 klasörü")
    ap.add_argument("cikis", help="oluşturulacak paket klasörü (varsa silinir)")
    ap.add_argument("araclar", help="TIDL araçları (11_00_06_00 tidl_tools)")
    ap.add_argument("--veri", default=os.path.expanduser("~/data/tugraz_coco"),
                    help="donustur_tugraz.py çıktısı (kalibrasyon görüntüleri için)")
    ap.add_argument("--kalibrasyon", type=int, default=8, help="kalibrasyon görüntü sayısı")
    args = ap.parse_args()

    # Paket yapısı: config.yaml, param.yaml, dataset.yaml, model/, artifacts/
    shutil.rmtree(args.cikis, ignore_errors=True)
    os.makedirs(os.path.join(args.cikis, "model"))
    artifacts = os.path.join(args.cikis, "artifacts")
    os.makedirs(artifacts)
    for ad in ["config.yaml", "param.yaml", "dataset.yaml"]:
        shutil.copy(os.path.join(args.calisma, ad), args.cikis)
    onnx_yolu = os.path.join(args.cikis, "model", "model_best.onnx")
    shutil.copy(os.path.join(args.calisma, "model", "model_best.onnx"), onnx_yolu)

    proto = None
    if os.environ.get("NOPROTO") is None:
        proto_kaynak = os.path.join(args.calisma, "model", "model_best_qparams.prototxt")
        shutil.copy(proto_kaynak, os.path.join(args.cikis, "model", "model_best_qparams.prototxt"))
        # Derleyiciye prototxt dosyasının geçici bir kopyası verilir
        proto = "/tmp/qparams_kopya.prototxt"
        shutil.copy(proto_kaynak, proto)

    opt = derleme_secenekleri(args.araclar, artifacts, args.kalibrasyon, proto)
    print("prototxt:", proto is not None, "araçlar:", args.araclar,
          "deny:", opt.get("deny_list:layer_type"), opt.get("deny_list:layer_name"))

    # Derleme: TIDLCompilationProvider, kalibrasyon görüntüleri modelden geçirilirken ağı içe aktarır
    with open(os.path.join(args.veri, "annotations", "instances_train.json")) as f:
        adlar = [g["file_name"] for g in json.load(f)["images"]][:args.kalibrasyon]
    oturum = ort.InferenceSession(onnx_yolu, providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                  provider_options=[opt, {}])
    giris_adi = oturum.get_inputs()[0].name
    for i, ad in enumerate(adlar):
        yol = ad if os.path.isabs(ad) else os.path.join(args.veri, "images", os.path.basename(ad))
        goruntu = Image.open(yol).convert("RGB").resize((GIRIS, GIRIS), Image.BILINEAR)
        x = np.asarray(goruntu, dtype=np.uint8).transpose(2, 0, 1)[None]   # NCHW, uint8
        oturum.run(None, {giris_adi: x})
        print("kalibrasyon", i + 1, "/", len(adlar))
    del oturum   # oturum kapatılarak derleme tamamlanır
    print(sorted(os.listdir(artifacts)))


if __name__ == "__main__":
    main()
