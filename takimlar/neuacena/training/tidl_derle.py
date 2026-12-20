#!/usr/bin/env python3
"""YOLOX-s-lite ONNX + prototxt -> TIDL artifact'lari (edgeai-tidl-tools 11_00_06_00, SOC=am67a).

~/tidl_env acikken ve 'source ./setup_env.sh am67a' yapilmisken calistirin.

Kullanim:
  python3 tidl_derle.py --onnx ~/yolox_runs/s_lite_v1/onnx/yolox_s_lite_t3_rf.onnx \
      --prototxt ~/yolox_runs/s_lite_v1/onnx/yolox_s_lite_t3_rf.prototxt \
      --kalib ~/veri_rf/train --cikti ~/tidl_out/yolox_s_lite
Cikti:
  <cikti>/model.onnx, <cikti>/model.prototxt, <cikti>/artifacts/  (karta bu klasor gider)
"""
import argparse
import glob
import os
import random
import re
import shutil
import sys

import cv2
import numpy as np
import onnx

GIRIS = 640


def on_isle(yol):
    """mmdet YOLOX ile AYNI on isleme: BGR, 0-255, oranli kucultme, sag/alt 114 dolgu."""
    img = cv2.imread(yol)  # BGR
    h, w = img.shape[:2]
    r = min(GIRIS / w, GIRIS / h)
    yeni = cv2.resize(img, (int(w * r + 0.5), int(h * r + 0.5)), interpolation=cv2.INTER_LINEAR)
    kanvas = np.full((GIRIS, GIRIS, 3), 114, np.uint8)
    kanvas[: yeni.shape[0], : yeni.shape[1]] = yeni
    return kanvas.transpose(2, 0, 1)[None].astype(np.float32), r


def prototxt_ayarla(src, dst, conf, nms, top_k, keep_top_k):
    s = open(src).read()
    s = re.sub(r"confidence_threshold:\s*[\d.]+", f"confidence_threshold: {conf}", s)
    s = re.sub(r"nms_threshold:\s*[\d.]+", f"nms_threshold: {nms}", s)
    s = re.sub(r"(nms_param\s*\{[^}]*?)top_k:\s*\d+", rf"\g<1>top_k: {top_k}", s)
    s = re.sub(r"keep_top_k:\s*\d+", f"keep_top_k: {keep_top_k}", s)
    open(dst, "w").write(s)
    return s


def bas_conv_adlari(model, prototxt_metni):
    """Prototxt'teki yolo_param girislerini (Concat) besleyen Conv cikislari -> 16 bit."""
    uretici = {o: n for n in model.graph.node for o in n.output}
    adlar = []
    for t in re.findall(r'input:\s*"([^"]+)"', prototxt_metni):
        n = uretici.get(t)
        if n is None or n.op_type != "Concat":
            sys.exit(f"HATA: prototxt girisi '{t}' ONNX'te Concat degil. Yanlis prototxt?")
        adlar += [i for i in n.input if i in uretici and uretici[i].op_type == "Conv"]
    return adlar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--prototxt", required=True)
    ap.add_argument("--kalib", required=True, help="kalibrasyon resim klasoru (orn. ~/veri_rf/train)")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--kalib-sayisi", type=int, default=25)
    ap.add_argument("--kalib-tekrar", type=int, default=25)
    ap.add_argument("--esik", type=float, default=0.05, help="kartta tespit skoru esigi")
    ap.add_argument("--nms", type=float, default=0.65, help="egitimdeki test_cfg ile ayni")
    ap.add_argument("--top-k", type=int, default=500)
    ap.add_argument("--keep-top-k", type=int, default=200)
    ap.add_argument("--bas-16bit", type=int, default=1, help="1: algilama basi 16 bit (TI'in yolox_s_lite ayari)")
    a = ap.parse_args()

    tools = os.environ.get("TIDL_TOOLS_PATH")
    if not tools or not os.path.isdir(tools):
        sys.exit("HATA: TIDL_TOOLS_PATH yok. Once: cd ~/edgeai-tidl-tools && source ./setup_env.sh am67a")
    if os.environ.get("SOC") != "am67a":
        sys.exit("HATA: SOC=am67a olmali (export SOC=am67a)")
    import onnxruntime as rt  # onnxruntime_tidl
    if "TIDLCompilationProvider" not in rt.get_available_providers():
        sys.exit(f"HATA: TIDLCompilationProvider yok: {rt.get_available_providers()} (yanlis venv?)")

    cikti = os.path.abspath(os.path.expanduser(a.cikti))
    art = os.path.join(cikti, "artifacts")
    shutil.rmtree(art, ignore_errors=True)
    os.makedirs(art)
    model_yol = os.path.join(cikti, "model.onnx")
    proto_yol = os.path.join(cikti, "model.prototxt")

    m = onnx.load(os.path.expanduser(a.onnx))
    print(f"ONNX: IR {m.ir_version}, opset {[o.version for o in m.opset_import]}")
    if m.ir_version > 9:
        sys.exit("HATA: IR > 9. yolox_env'de onnx==1.14.0 ile yeniden cikarin.")
    onnx.save(onnx.shape_inference.infer_shapes(m), model_yol)
    metin = prototxt_ayarla(os.path.expanduser(a.prototxt), proto_yol, a.esik, a.nms, a.top_k, a.keep_top_k)
    if "CODE_TYPE_YOLO_X" not in metin:
        sys.exit("HATA: prototxt YOLOX tipi degil.")

    resimler = sorted(glob.glob(os.path.join(os.path.expanduser(a.kalib), "*.jpg")) +
                      glob.glob(os.path.join(os.path.expanduser(a.kalib), "*.png")))
    if len(resimler) < a.kalib_sayisi:
        sys.exit(f"HATA: {a.kalib} icinde yeterli resim yok ({len(resimler)}).")
    random.seed(0)
    kalib = random.sample(resimler, a.kalib_sayisi)

    secenekler = {
        "tidl_tools_path": tools,
        "artifacts_folder": art,
        "platform": "J7",
        "version": "7.2",
        "tensor_bits": 8,
        "debug_level": 1,
        "max_num_subgraphs": 16,
        "accuracy_level": 1,
        "advanced_options:calibration_frames": a.kalib_sayisi,
        "advanced_options:calibration_iterations": a.kalib_tekrar,
        "advanced_options:add_data_convert_ops": 3,
        "object_detection:meta_arch_type": 6,  # YOLOX
        "object_detection:meta_layers_names_list": proto_yol,
    }
    if a.bas_16bit:
        adlar = bas_conv_adlari(onnx.load(model_yol), metin)
        secenekler["advanced_options:output_feature_16bit_names_list"] = ", ".join(adlar)
        print("16 bit katmanlar:", secenekler["advanced_options:output_feature_16bit_names_list"])

    so = rt.SessionOptions()
    sess = rt.InferenceSession(model_yol, providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                               provider_options=[secenekler, {}], sess_options=so)
    ad = sess.get_inputs()[0].name
    for i, yol in enumerate(kalib):
        x, _ = on_isle(yol)
        sess.run(None, {ad: x})
        print(f"kalibrasyon {i + 1}/{len(kalib)}: {os.path.basename(yol)}")
    del sess

    dosyalar = sorted(os.listdir(art))
    print("artifacts:", dosyalar)
    if not any(f.endswith("_tidl_net.bin") for f in dosyalar):
        sys.exit("HATA: *_tidl_net.bin olusmadi. Yukaridaki TIDL loglarina bakin.")
    with open(os.path.join(cikti, "derleme_bilgi.txt"), "w") as f:
        f.write(f"edgeai-tidl-tools 11_00_06_00, SOC=am67a, 8 bit, meta_arch_type=6\n")
        f.write(f"kalibrasyon: {a.kalib_sayisi} resim x {a.kalib_tekrar} tekrar, kaynak {a.kalib}\n")
        f.write(f"esik {a.esik}, nms {a.nms}, top_k {a.top_k}, keep_top_k {a.keep_top_k}, bas_16bit {a.bas_16bit}\n")
        f.write("on isleme: BGR, 0-255, oranli 640, sag/alt 114 dolgu, NCHW float32\n")
    print(f"TAMAM -> {cikti}")


if __name__ == "__main__":
    main()
