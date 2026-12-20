"""Engelsiz Rota modelini TIDL (AM67A / J722S, SDK 11.0) için derler ve laptopta emülasyonla doğrular.

Kullanım (training/tidl_derleme klasöründen; tidl_tools/ bu klasörde ya da TIDL_TOOLS_PATH ile):
  python derle.py derle   --bits 16 [--cikti artifacts] [--16bit-katman ad1,ad2]
  python derle.py dogrula [--cikti artifacts]
v04 şöyle derlendi: --bits 16, kalibrasyon_listesi.txt'deki 12 görüntü (VERI_KOKU/images/val/), 5 tekrar.
ONNX: model/model_v04.onnx (eğitimden çıkan dosyanın onnx.shape_inference.infer_shapes_path ile şekil
çıkarımı yapılmış kopyası; çıktıları birebir aynı). Başka bir ONNX için DERLE_ONNX=/yol/model.onnx.

Derleme TI'ın edgeai-tidl-tools 11_00_06_00 örneklerindeki varsayılan ayarları kullanır.
Doğrulama: aynı görüntüleri hem orijinal (float, CPU) hem derlenmiş (TIDL emülasyonu) modelden geçirip
sınıf haritası uyuşmasını, sınıf başına IoU'yu ve derinlik korelasyonunu ölçer.
"""
import argparse, json, os, shutil, sys, time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

KOK = Path(__file__).resolve().parent
TOOLS = Path(os.environ.get('TIDL_TOOLS_PATH', KOK / 'tidl_tools'))
MODEL_DIR = KOK.parents[1] / 'model'
ONNX = Path(os.environ.get('DERLE_ONNX', MODEL_DIR / 'model_v04.onnx'))   # şekil çıkarımı yapılmış ONNX
VERI_KOKU = Path(os.environ.get('VERI_KOKU', KOK.parent / 'egitim' / 'ZeminGozu_Veriseti_4'))
KALIBRASYON = [s.strip() for s in (KOK / 'kalibrasyon_listesi.txt').read_text(encoding='utf-8').splitlines()
               if s.strip() and not s.startswith('#')]
META = json.loads((MODEL_DIR / 'model_bilgisi.json').read_text())
H, W = META['girdi']['sekil'][2:]
MEAN = np.array(META['girdi']['ortalama'], np.float32).reshape(1, 3, 1, 1)
STD = np.array(META['girdi']['std'], np.float32).reshape(1, 3, 1, 1)
SINIF = META['siniflar']


def girdi(p):
    rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    x = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    return np.ascontiguousarray((x - MEAN) / STD)


def goruntuler():
    return sorted(VERI_KOKU / 'images' / 'val' / f'{ad}.jpg' for ad in KALIBRASYON)


def secenekler(art, bits, k16):
    return {
        'tidl_tools_path': str(TOOLS), 'artifacts_folder': str(art),
        'platform': 'J7', 'version': '7.2', 'tensor_bits': bits, 'debug_level': 0, 'max_num_subgraphs': 16,
        'deny_list': '', 'deny_list:layer_type': '', 'deny_list:layer_name': '', 'model_type': '', 'accuracy_level': 1,
        'advanced_options:calibration_frames': len(goruntuler()), 'advanced_options:calibration_iterations': 5,
        'advanced_options:output_feature_16bit_names_list': k16, 'advanced_options:params_16bit_names_list': '',
        'advanced_options:mixed_precision_factor': -1, 'advanced_options:quantization_scale_type': 0,
        'advanced_options:high_resolution_optimization': 0, 'advanced_options:pre_batchnorm_fold': 1,
        'ti_internal_nc_flag': 1601, 'advanced_options:activation_clipping': 1, 'advanced_options:weight_clipping': 1,
        'advanced_options:bias_calibration': 1, 'advanced_options:add_data_convert_ops': 3,
        'advanced_options:channel_wise_quantization': 0, 'advanced_options:inference_mode': 0, 'advanced_options:num_cores': 1,
    }


def derle(a):
    art = KOK / a.cikti
    shutil.rmtree(art, ignore_errors=True); art.mkdir(parents=True)
    t = time.time()
    so = ort.SessionOptions()
    s = ort.InferenceSession(str(ONNX), providers=['TIDLCompilationProvider', 'CPUExecutionProvider'],
                             provider_options=[secenekler(art, a.bits, a.k16), {}], sess_options=so)
    for p in goruntuler():
        s.run(None, {'girdi': girdi(p)})
    del s
    print(f'Derleme bitti: {time.time() - t:.0f} sn → {art}')
    for f in sorted(art.iterdir()):
        print(f'  {f.name:45s} {f.stat().st_size / 1024:9.1f} KB' if f.is_file() else f'  {f.name}/')


def dogrula(a):
    art = KOK / a.cikti
    cpu = ort.InferenceSession(str(ONNX), providers=['CPUExecutionProvider'])
    tidl = ort.InferenceSession(str(ONNX), providers=['TIDLExecutionProvider', 'CPUExecutionProvider'],
                                provider_options=[{'artifacts_folder': str(art), 'debug_level': 0}, {}], sess_options=ort.SessionOptions())
    n = len(SINIF); kes = np.zeros(n); bir = np.zeros(n); esit = top = 0; kor = []
    for p in goruntuler():
        x = girdi(p)
        c1, d1 = cpu.run(None, {'girdi': x}); c2, d2 = tidl.run(None, {'girdi': x})
        c1 = c1[0, 0]; c2 = c2[0, 0].astype(c1.dtype); d1 = d1[0, 0]; d2 = d2[0, 0]
        esit += (c1 == c2).sum(); top += c1.size
        for k in range(n):
            kes[k] += ((c1 == k) & (c2 == k)).sum(); bir[k] += ((c1 == k) | (c2 == k)).sum()
        kor.append(np.corrcoef(d1.ravel(), d2.ravel())[0, 1])
        print(f'  {p.name[:44]:44s} piksel uyuşması %{(c1 == c2).mean() * 100:5.1f} · derinlik korelasyonu {kor[-1]:.4f}')
    iou = {SINIF[k]: round(kes[k] / bir[k], 4) for k in range(n) if bir[k]}
    print(f'\nToplam piksel uyuşması: %{esit / top * 100:.2f}')
    print(f'Derinlik korelasyonu (ortalama): {np.mean(kor):.4f}')
    print('Float modele göre sınıf başına IoU:')
    for k, v in iou.items():
        print(f'  {k:26s} {v:.3f}')
    (art.parent / f'{a.cikti}_dogrulama.json').write_text(json.dumps(
        {'piksel_uyusmasi': esit / top, 'derinlik_kor': float(np.mean(kor)), 'iou': iou}, indent=2))


if __name__ == '__main__':
    os.environ.setdefault('TIDL_TOOLS_PATH', str(TOOLS))
    ap = argparse.ArgumentParser()
    ap.add_argument('islem', choices=['derle', 'dogrula'])
    ap.add_argument('--bits', type=int, default=8)
    ap.add_argument('--cikti', default='artifacts')
    ap.add_argument('--16bit-katman', dest='k16', default='')
    a = ap.parse_args()
    derle(a) if a.islem == 'derle' else dogrula(a)
