"""ONNX modelini AM67A (O1) C7x/MMA için TIDL ile derler (host PC, x86).

Ortam: edgeai-tidl-tools 11_00_xx kurulu python 3.10 ortamı,
  export SOC=am67a TIDL_TOOLS_PATH=.../tools/AM67A/tidl_tools
  export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:$LD_LIBRARY_PATH
Kullanım: python derle.py --model model.onnx --kalibrasyon <goruntu_klasoru> --cikti artifacts/ [--bit 8]
Kalibrasyon kareleri yalnız EĞİTİM bölmesinden seçilmelidir (test sızıntısı olmasın).
"""
import argparse
import glob
import os
import random
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../src'))


def on_isle(bgr, h=544, w=960, tip=np.float32):
    H, W = bgr.shape[:2]
    r = min(h / H, w / W)
    t = np.full((h, w, 3), 114, np.uint8)
    t[:int(H * r), :int(W * r)] = cv2.resize(bgr, (int(W * r), int(H * r)))
    return np.ascontiguousarray(t.transpose(2, 0, 1)[None], dtype=tip)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--kalibrasyon', required=True)
    ap.add_argument('--cikti', required=True)
    ap.add_argument('--bit', type=int, default=8)
    ap.add_argument('--kare', type=int, default=32)
    ap.add_argument('--yineleme', type=int, default=25)
    ap.add_argument('--bit16-katmanlar', default='tahmin',
                    help="16-bit tutulacak çıkış adları (virgüllü); 'tahmin' (varsayılan) = tüm tahmin evrişimleri; 'oto' = ilk evrişim + tahmin "
                         "(reg/obj/cls) evrişimleri; '' = tamamen 8 bit")
    ap.add_argument('--simetrik', action='store_true', help='asimetrik yerine simetrik (2^n) nicemleme')
    ap.add_argument('--mod', type=int, default=0, choices=[0, 2],
                    help='0: tek C7x (core_number ile seçilir), 2: düşük gecikme, tek kare iki C7x üzerinde')
    ap.add_argument('--yuksek-coz', type=int, default=0, choices=[0, 1],
                    help='high_resolution_optimization (TI: etkisi modele göre değişir, kartta ölçülmeli)')
    ap.add_argument('--firmware', default='11_00_00_00', help='kartın C7x firmware sürümü (PSDK 11.00.00.06)')
    a = ap.parse_args()
    import onnx
    import onnxruntime as rt

    onnx.shape_inference.infer_shapes_path(a.model, a.model)
    if a.bit16_katmanlar == 'tahmin':
        # Yalnız tahmin (reg/obj/cls) evrişimleri 16 bit. 18 Ara kart ölçümü: ilk evrişim 16 bit
        # yapıldığında kartın TIDL çıktısı emülasyondan saptı (kutu korelasyonu 0,66, mAP -5 puan);
        # yalnız tahmin katmanları 16 bitken kart ile emülasyon birebir aynı (korelasyon 1,0).
        g = onnx.load(a.model)
        a.bit16_katmanlar = ','.join(n.output[0] for n in g.graph.node if n.op_type == 'Conv' and '_preds' in n.name)
        print('16 bit katmanlar (yalnız tahmin):', a.bit16_katmanlar.count(',') + 1)
    if a.bit16_katmanlar == 'oto':
        g = onnx.load(a.model)
        konv = [n for n in g.graph.node if n.op_type == 'Conv']
        secim = [konv[0]] + [n for n in konv if '_preds' in n.name]
        # TIDL evrişimi ardındaki ReLU ile birleştirir; o durumda katmanın adı ReLU çıkışıdır.
        tuketen = {i: n for n in g.graph.node for i in n.input}
        adlar = []
        for n in secim:
            t = tuketen.get(n.output[0])
            adlar.append(t.output[0] if t is not None and t.op_type == 'Relu' else n.output[0])
        a.bit16_katmanlar = ','.join(adlar)
        print('16 bit katmanlar:', len(secim))
    if os.path.isdir(a.cikti):
        shutil.rmtree(a.cikti)
    os.makedirs(a.cikti)
    secenek = {
        'tidl_tools_path': os.environ['TIDL_TOOLS_PATH'],
        'artifacts_folder': a.cikti,
        'platform': 'J7', 'version': '7.2',
        'tensor_bits': a.bit,
        'debug_level': 0,
        'max_num_subgraphs': 16,
        'accuracy_level': 1,
        'advanced_options:calibration_frames': a.kare,
        'advanced_options:calibration_iterations': a.yineleme,
        'advanced_options:output_feature_16bit_names_list': a.bit16_katmanlar,
        'advanced_options:params_16bit_names_list': a.bit16_katmanlar,
        'advanced_options:mixed_precision_factor': -1,
        'advanced_options:quantization_scale_type': 0 if a.simetrik else 4,
        'advanced_options:c7x_firmware_version': a.firmware,
        'advanced_options:high_resolution_optimization': a.yuksek_coz,
        'advanced_options:pre_batchnorm_fold': 1,
        'advanced_options:activation_clipping': 1,
        'advanced_options:weight_clipping': 1,
        'advanced_options:bias_calibration': 1,
        'advanced_options:add_data_convert_ops': 3,
        'advanced_options:channel_wise_quantization': 0,
        'advanced_options:inference_mode': a.mod,
        'advanced_options:num_cores': 2 if a.mod == 2 else 1,
        'ti_internal_nc_flag': 1601,
    }
    so = rt.SessionOptions()
    s = rt.InferenceSession(a.model, providers=['TIDLCompilationProvider', 'CPUExecutionProvider'],
                            provider_options=[secenek, {}], sess_options=so)
    resimler = sorted(glob.glob(os.path.join(a.kalibrasyon, '*.jpg')))
    random.Random(7).shuffle(resimler)
    ad = s.get_inputs()[0].name
    tip = np.uint8 if 'uint8' in s.get_inputs()[0].type else np.float32  # uint8 girişli model
    for p in resimler[:a.kare]:
        s.run(None, {ad: on_isle(cv2.imread(p), tip=tip)})
    print('derlendi ->', a.cikti, sorted(os.listdir(a.cikti)))


if __name__ == '__main__':
    main()
