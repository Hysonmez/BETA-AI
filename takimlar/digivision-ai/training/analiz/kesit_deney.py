"""Çıkarım stratejisi deneyi: tam kare / 2x2 / 3x3 kesit ve NMS eşiği birleşimleri (yeniden eğitim yok)."""
import sys, os, pickle, numpy as np
K = os.environ.get('CALISMA_KOKU', os.path.expanduser('~/gemstone_o1_yarisma'))  # çalışma klasörü (takim/, veri_hazir/, model_cikti/)
sys.path.insert(0, K + '/takim/src')
from tespit import Tespitci, sinif_nms
import goruntu
from degerlendir import yolo_oku, ap_hesapla
model = sys.argv[1]; onbellek = sys.argv[2]
ts = K + '/takim/test-seti'
det = Tespitci(model, None, tidl=False, guven=0.01, nms_esik=0.5)

def kesitler(bgr, n, ort=0.15):
    H, W = bgr.shape[:2]; out = []
    cw, ch = int(W / n * (1 + ort)), int(H / n * (1 + ort))
    for j in range(n):
        for i in range(n):
            x0 = min(int(i * (W - cw) / max(n - 1, 1)), W - cw); y0 = min(int(j * (H - ch) / max(n - 1, 1)), H - ch)
            xp, rp = det._on_isle(bgr[y0:y0 + ch, x0:x0 + cw])
            k, s, c = det._coz(det._calistir(xp), rp, x0, y0)
            ic = ((k[:, 0] > x0 + 2) | (x0 == 0)) & ((k[:, 2] < x0 + cw - 2) | (x0 + cw >= W)) & \
                 ((k[:, 1] > y0 + 2) | (y0 == 0)) & ((k[:, 3] < y0 + ch - 2) | (y0 + ch >= H))
            out.append((k[ic], s[ic], c[ic]))
    return out

if not os.path.exists(onbellek):
    gt, ham = {}, {}
    for f in sorted(os.listdir(ts + '/goruntuler')):
        b = goruntu.oku(ts + '/goruntuler/' + f); H, W = b.shape[:2]
        gt[f] = yolo_oku(ts + '/etiketler/' + os.path.splitext(f)[0] + '.txt', W, H)
        x, r = det._on_isle(b)
        ham[f] = {'tam': [det._coz(det._calistir(x), r)], 'k2': kesitler(b, 2), 'k3': kesitler(b, 3)}
    pickle.dump((gt, ham), open(onbellek, 'wb'))
gt, ham = pickle.load(open(onbellek, 'rb'))
def birlestir(parcalar, nms_e):
    kay = []
    for f, h in ham.items():
        L = sum((h[p] for p in parcalar), [])
        k = np.concatenate([a[0] for a in L]); s = np.concatenate([a[1] for a in L]); c = np.concatenate([a[2] for a in L])
        t = sinif_nms(k, s, c, nms_e); kay.append((f, k[t], s[t], c[t]))
    return kay
for parcalar in [('tam',), ('tam', 'k2'), ('tam', 'k3'), ('tam', 'k2', 'k3'), ('k2', 'k3')]:
    for nms_e in (0.5, 0.6, 0.65):
        kay = birlestir(parcalar, nms_e)
        a0 = ap_hesapla(kay, gt, 0)[0]; a1 = ap_hesapla(kay, gt, 1)[0]
        print(f'{"+".join(parcalar):12s} nms={nms_e}: taşıt {a0:.3f} insan {a1:.3f} mAP {(a0+a1)/2:.4f}', flush=True)
