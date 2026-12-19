"""Çift görüntü yolunda ağ katkısının karşı testleri (A3K, CPU).

Kullanım: python -I -B cift_karsi.py <takim_klasoru> <cikti.json>

Kollar aynı kareler, aynı 'hizli' başlangıç ve aynı PairTracker ile çalışır:
  cift            : takımın yolu
  cift_ag_sifir   : ağ çıktısı -24 (oy ~0). Aynı izleyici. Ağın tek başına etkisini izleyiciden ayırır.
  cift_ag_notr    : ağ çıktısı 0 (oy 0,5)
  cift_gecikme_k  : ağ çıktısı k kare önceki girdiden (nedensel, bayat). k = 1, 5, 10, 25, 50
Ayrıca 42 etiketin eşli blok-olmayan bootstrap'ı ile MAE farkı aralığı.
"""
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'training'))
from cift_kiyas import PairNet, predict, metrics, load, summary  # noqa: E402
from saha import NoVote  # noqa: E402
from algila import CNN  # noqa: E402


class Const(PairNet):
    def __init__(self, source, value):
        self.source, self.value, self.calls = source, value, 0

    def infer(self, x):
        self.calls += 1
        return np.full((1, 1, 192, 10), self.value, np.float32)


class Lag(PairNet):
    def __init__(self, source, k):
        self.source, self.k, self.calls = source, k, 0
        self.q = deque(maxlen=k+1)

    def infer(self, x):
        self.calls += 1
        self.q.append(self.source.infer(x))
        return self.q[0]


def errs(rows, labels):
    v = {r['t']: r['cm'] for r in rows}
    return np.array([np.nan if v.get(t) is None else v[t]-y for t, y in labels['cm']])


def main():
    folder = ROOT/'test-seti/gercek'
    clip = load(folder/'a3k.npz')
    labels = json.loads((folder/'cetvel.json').read_text())
    net = PairNet('cpu')
    arms = {'optik(SurfaceTracker)': NoVote(), 'v59': CNN('cpu'), 'cift': net,
            'cift_ag_sifir': Const(net, -24.), 'cift_ag_notr': Const(net, 0.)}
    for k in (1, 5, 10, 25, 50):
        arms[f'cift_gecikme_{k}'] = Lag(net, k)
    res, E = {}, {}
    for name, m in arms.items():
        rows = predict(clip, m, 'hizli')
        item = summary(rows)
        item.update(metrics(rows, labels, clip[2]))
        keep = ('okuma', 'isabet_05cm', 'isabet_03cm', 'mae_cm', 'p95_cm', 'ilk_on_uyari_sn', 'ilk_esik_sn',
                'on_uyari_kare', 'duraklamada_uyari')
        res[name] = {k: item.get(k) for k in keep}
        E[name] = errs(rows, labels)
        print(name, res[name], flush=True)
    rng = np.random.default_rng(0)
    boot = {}
    for a, b in (('cift', 'optik(SurfaceTracker)'), ('cift', 'v59'), ('cift', 'cift_ag_sifir')):
        ea, eb = np.abs(E[a]), np.abs(E[b])
        ok = np.isfinite(ea) & np.isfinite(eb)
        d = ea[ok]-eb[ok]
        r = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        boot[f'{a}-{b}'] = dict(n=int(ok.sum()), ortalama_fark_cm=round(float(d.mean()), 4),
                                ci95_cm=np.percentile(r, [2.5, 97.5]).round(4).tolist(),
                                daha_iyi_etiket=int((d < 0).sum()), daha_kotu_etiket=int((d > 0).sum()))
    out = dict(kollar=res, eslesik_bootstrap=boot,
               not_='Etiketler tek dolumdan 42 görsel tahmin. Ardışık etiketler bağımsız değil; aralıklar iyimserdir.')
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1, ensure_ascii=False)+'\n', encoding='utf-8')
    print(json.dumps(boot, indent=1))


if __name__ == '__main__':
    main()
