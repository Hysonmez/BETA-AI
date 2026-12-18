"""AQUA-Net (7.857 parametre) ile aynı veride eğitilmiş 55 parametrelik doğrusal 3x3 evrişimin kıyası.

Kullanım: python -I -B dogrusal_taban.py <takim_klasoru> <cikti.json>

Taban model, takımın eğitim üreticisinden (training/cnn.py, tohum 371) üretilen karelerle,
aynı yumuşak hedef ve pos_weight=18 ile lojistik regresyonla (Newton) eğitilir.
Ardından TransitionCNN'in tüm optik filtre, gölge ve çizgi seçme adımları DEĞİŞTİRİLMEDEN
yalnızca ağ çıktısı değiştirilerek:
  1) takımın 7 yapay dizisinde (500 kare) ve
  2) ek yapay 'yeni ortam' dizilerinde
karşılaştırılır. 'yeni_tohum_sinir_seti' satırı sinir_seti üreticisinin yeni tohumlarla tekrarıdır.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(1, str(ROOT/'training'))
import cnn as trainer  # noqa: E402
from gecis import TransitionCNN  # noqa: E402
from dogrulama import BoundaryTracker  # noqa: E402
import prova  # noqa: E402
import aqua  # noqa: E402
import sinir_seti  # noqa: E402


def patches(x):
    """x: (N,6,192,10) -> (N*192*10, 55) 3x3 komşuluk + sabit terim (sıfır dolgu)."""
    n = x.shape[0]
    p = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    cols = [p[:, :, dy:dy+192, dx:dx+10] for dy in range(3) for dx in range(3)]
    a = np.stack(cols, axis=2).reshape(n, 54, 192, 10).transpose(0, 2, 3, 1).reshape(-1, 54)
    return np.concatenate([a, np.ones((len(a), 1), np.float32)], axis=1)


def train_linear(n=1500):
    # Same generator and sample count as training/cnn.py. Accumulate in
    # small batches to avoid a full 2.88M x 55 float64 design matrix.
    xs, ys = zip(*trainer.samples(n, 371))
    x = np.stack(xs)
    y = np.stack(ys)[:, 0].astype(np.float64)
    w = np.zeros(55)
    for _ in range(12):
        g = np.zeros_like(w)
        h = np.zeros((55, 55))
        for start in range(0, n, 32):
            a = patches(x[start:start+32]).astype(np.float64)
            target = y[start:start+32].ravel()
            p = 1 / (1 + np.exp(-np.clip(a @ w, -30, 30)))
            weight = 1 + 17*target
            g += a.T @ (weight*p - 18*target)
            h += a.T @ (a * (weight*p*(1-p))[:, None])
        w -= np.linalg.solve(h/y.size + 1e-4*np.eye(55), g/y.size + 1e-4*w)
    return w


class LinearTransition(TransitionCNN):
    def __init__(self, w):
        super().__init__('cpu')
        self.w = w.astype(np.float32)
        self.mode = 'dogrusal'

    def infer(self, x):
        self.calls += 1
        return (patches(x)@self.w).reshape(1, 1, 192, 10)


def score(det, files):
    with tempfile.TemporaryDirectory() as d:
        r = prova.score(files, Path(d), 'cpu', 'yapay', detector=det)
    e = r['ek_metrikler']
    keys = ('gorunur', 'okunan', 'isabet', 'kapaliyken_olcum', 'susuz_sahte_olcum', 'susuz_takip_olcum',
            'erken_uyari', 'kacan', 'yanlis', 'mae_cm')
    return {k: (round(e[k], 4) if isinstance(e.get(k), float) else e.get(k)) for k in keys}


# ---- Eğitimde görülmemiş fiziksel varyasyonlar (yalnız görüntü; etiket geometriden) ----
def novel(kind, t, rng):
    yy, xx = np.mgrid[:192, :160]
    cm = 4 + .5*t
    line = 192*(1-cm/16) + 1.5*np.sin(.07*xx+t)
    d = (yy-line)[:, :, None]
    if kind == 'koyu_fon_parlak_su':      # karanlık sintine, suyun üstü yansıma ile daha açık
        img = 55 + 0*d + rng.normal(0, 3, (192, 160, 3))
        img = img + (d >= 0)*np.array([38, 42, 46])
    elif kind == 'benekli_fon':            # gerçek düzenekteki gibi dokulu arka plan
        tex = (rng.random((192//4, 160//4)) < .3).repeat(4, 0).repeat(4, 1)[:, :, None]*-60.
        img = 205 + tex + 0*d
        img = img - (d >= 0)*np.array([45, 28, 12]) + (d >= 0)*(-.6*tex)
    elif kind == 'yag_filmi':              # üstte 6 piksellik renkli film, sonra su
        img = 200 + 0*d + rng.normal(0, 2, (192, 160, 3))
        img = img - ((d >= -6) & (d < 0))*np.array([5, 30, 70]) - (d >= 0)*np.array([60, 35, 20])
    elif kind == 'dusuk_isik':             # karanlık, yüksek gürültü
        img = 70 + 0*d + rng.normal(0, 9, (192, 160, 3))
        img = img - (d >= 0)*np.array([22, 14, 8])
    elif kind == 'perspektif':             # eğik kamera: çizgi yatayda 12 piksel eğik
        line2 = line + .075*(xx-80)
        d = (yy-line2)[:, :, None]
        img = 210 + .1*xx[:, :, None] + 0*d - (d >= 0)*np.array([80, 40, 18])
        img = img - (np.abs(d) < 1)*20
    else:
        raise ValueError(kind)
    return np.rint(img).clip(0, 255).astype(np.uint8), cm


def build_novel(folder):
    files = []
    for kind in ('koyu_fon_parlak_su', 'benekli_fon', 'yag_filmi', 'dusuk_isik', 'perspektif'):
        rng = np.random.default_rng(7)
        frames, labels = zip(*(novel(kind, i/5, rng) for i in range(60)))
        p = folder/f'{kind}.npz'
        np.savez_compressed(p, rgb=np.stack(frames), t=np.arange(60)/5., span=16., limit=12.,
                            ref_cm=np.array(labels))
        files.append(p)
    return files


def build_reseeded(folder, seeds):
    files = []
    for s in seeds:
        sinir_seti.SEED = s
        sub = folder/f'tohum{s}'
        sinir_seti.build(sub)
        for p in sorted(sub.glob('*.npz')):
            files.append(p.rename(sub/f'{s}_{p.name}'))
    return files


def main():
    os.environ['AQUA_DONGU'] = '0'
    w = train_linear()
    lin = LinearTransition(w)
    net = aqua.Detector('cpu')
    official = sorted((ROOT/'test-seti/yapay').glob('*.npz')) + sorted((ROOT/'test-seti/ek').glob('*.npz'))
    report = {'egitim_ornegi': 1500, 'tohum': 371, 'parametre': {'aquanet': 7857, 'dogrusal': int(w.size)}}
    report['takim_500'] = dict(aquanet=score(net, official), dogrusal=score(lin, official))
    print('takim', report['takim_500'], flush=True)
    with tempfile.TemporaryDirectory() as d:
        novel_files = build_novel(Path(d))
        report['yeni_ortam'] = {}
        for f in novel_files:
            report['yeni_ortam'][f.stem] = dict(aquanet=score(net, [f]), dogrusal=score(lin, [f]))
            print(f.stem, report['yeni_ortam'][f.stem], flush=True)
        seeded = build_reseeded(Path(d), (1, 2, 3, 4, 5))
        report['yeni_tohum_sinir_seti'] = dict(aquanet=score(net, seeded), dogrusal=score(lin, seeded))
        print('tohum', report['yeni_tohum_sinir_seti'], flush=True)
    Path(sys.argv[2]).write_text(json.dumps(report, indent=1, ensure_ascii=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
