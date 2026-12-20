"""Eğitilmiş YOLOX-lite ağırlığını TIDL için ONNX'e aktarır.

Çıkış: [1, N, 7] = (x, y, w, h ham; nesnellik ve 2 sınıf sigmoid'li). Izgara kod
çözme ve NMS ONNX'e konmaz; ARM'da numpy ile yapılır (src/tespit.py).
Kullanım: python disa_aktar.py --ckpt best_ckpt.pth --cikti model.onnx [--boy s]
"""
import argparse
import os
import sys

import torch

BURASI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BURASI)
sys.path.insert(0, os.path.join(BURASI, '../../ucuncu_taraf/YOLOX'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--cikti', required=True)
    ap.add_argument('--boy', default='s')
    a = ap.parse_args()
    os.environ.setdefault('VERI_KOK', '/yok')
    os.environ['MODEL_BOY'] = a.boy
    from exp_tasit_insan import Exp
    import onnx
    from onnxsim import simplify

    e = Exp()
    m = e.get_model()
    sd = torch.load(a.ckpt, map_location='cpu', weights_only=False)  # kendi eğitim çıktımız
    m.load_state_dict(sd['model'] if 'model' in sd else sd)
    m.eval()
    m.head.decode_in_inference = False
    h, w = e.test_size
    x = torch.zeros(1, 3, h, w)
    torch.onnx.export(m, x, a.cikti, opset_version=11, input_names=['images'], output_names=['output'],
                      do_constant_folding=True)
    g, ok = simplify(onnx.load(a.cikti))
    assert ok
    onnx.save(g, a.cikti)
    print('kaydedildi', a.cikti, 'düğüm türleri:', sorted({n.op_type for n in g.graph.node}))


if __name__ == '__main__':
    main()
