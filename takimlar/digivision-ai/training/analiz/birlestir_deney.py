import sys, os, pickle, numpy as np
K = os.environ.get('CALISMA_KOKU', os.path.expanduser('~/gemstone_o1_yarisma')); sys.path.insert(0, K + '/takim/src')  # K: çalışma klasörü
from tespit import sinif_nms
from degerlendir import ap_hesapla, iou
gt, ham = pickle.load(open(sys.argv[1], 'rb'))
def wbf(k, s, c, esik, n_kaynak):
    out_k, out_s, out_c = [], [], []
    for cl in np.unique(c):
        m = c == cl; kk, ss = k[m], s[m]; o = ss.argsort()[::-1]; kk, ss = kk[o], ss[o]
        kumeler = []; merk = np.zeros((0, 4))
        for b, sc in zip(kk, ss):
            if len(merk):
                v = iou(b[None], merk)[0]; j = v.argmax()
                if v[j] > esik:
                    kumeler[j].append((b, sc)); B = np.array([x[0] for x in kumeler[j]]); S = np.array([x[1] for x in kumeler[j]])
                    merk[j] = (B * S[:, None]).sum(0) / S.sum(); continue
            kumeler.append([(b, sc)]); merk = np.vstack([merk, b])
        for j, kl in enumerate(kumeler):
            S = np.array([x[1] for x in kl])
            out_k.append(merk[j]); out_s.append(S.max() * 0.5 + S.mean() * 0.5 * min(len(kl), n_kaynak) / n_kaynak); out_c.append(cl)
    return np.array(out_k).reshape(-1, 4), np.array(out_s), np.array(out_c)
def calis(parcalar, yontem, e, e_insan=None):
    kay = []
    for f, h in ham.items():
        L = sum((h[p] for p in parcalar), [])
        k = np.concatenate([a[0] for a in L]); s = np.concatenate([a[1] for a in L]); c = np.concatenate([a[2] for a in L])
        if yontem == 'nms':
            if e_insan is None:
                t = sinif_nms(k, s, c, e); kay.append((f, k[t], s[t], c[t]))
            else:
                R = []
                for cl, ee in ((0, e), (1, e_insan)):
                    m = c == cl; t = sinif_nms(k[m], s[m], c[m], ee); R.append((k[m][t], s[m][t], c[m][t]))
                kay.append((f, *[np.concatenate(x) for x in zip(*R)]))
        else:
            s2 = s; m = s2 > 0.02; kay.append((f, *wbf(k[m], s[m], c[m], e, 2)))
    a0 = ap_hesapla(kay, gt, 0)[0]; a1 = ap_hesapla(kay, gt, 1)[0]
    print(f'{"+".join(parcalar):12s} {yontem} {e} {e_insan}: taşıt {a0:.3f} insan {a1:.3f} mAP {(a0+a1)/2:.4f}', flush=True)
for p in [('tam', 'k2'), ('tam', 'k3'), ('tam', 'k2', 'k3')]:
    for e in (0.4, 0.45):
        calis(p, 'nms', e)
    calis(p, 'nms', 0.5, 0.4)
    calis(p, 'wbf', 0.55)
