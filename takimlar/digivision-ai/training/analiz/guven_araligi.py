"""tahminler.pkl -> görüntü düzeyinde bootstrap %95 güven aralığı + insan boyut kırılımı."""
import sys, os, pickle, numpy as np
K = os.environ.get('CALISMA_KOKU', os.path.expanduser('~/gemstone_o1_yarisma')); sys.path.insert(0, K + '/takim/src')  # K: çalışma klasörü
from degerlendir import ap_hesapla
d = pickle.load(open(sys.argv[1], 'rb')); B = int(sys.argv[2]) if len(sys.argv) > 2 else 300
gt = d['gt']; adlar = sorted(gt)
rng = np.random.default_rng(1453)
for kip in ('hassas', 'canli'):
    kay = {r[0]: r for r in d[kip]}
    def olc(secim):
        g = {}; k = []
        for i, f in enumerate(secim):
            yeni = f'{f}#{i}'; g[yeni] = gt[f]; r = kay[f]; k.append((yeni, *r[1:]))
        a0 = ap_hesapla(k, g, 0)[0]; a1 = ap_hesapla(k, g, 1)[0]
        return (a0 + a1) / 2, a0, a1
    nokta = olc(adlar)
    ornek = np.array([olc(list(rng.choice(adlar, len(adlar)))) for _ in range(B)])
    lo, hi = np.percentile(ornek, 2.5, 0), np.percentile(ornek, 97.5, 0)
    print(f'{kip}: mAP {nokta[0]:.3f} [{lo[0]:.3f}, {hi[0]:.3f}]  taşıt {nokta[1]:.3f} [{lo[1]:.3f}, {hi[1]:.3f}]  '
          f'insan {nokta[2]:.3f} [{lo[2]:.3f}, {hi[2]:.3f}]  (B={B})', flush=True)
