"""Çok ölçekli kip doğrulama: 1536 px'ten küçük karelerde (640p/720p) 2x2 kesit işe yarıyor mu? Doğrulama seti."""
import glob, os, sys, numpy as np, cv2
from PIL import Image
K = os.environ['CALISMA_KOKU']; sys.path.insert(0, K + '/takim/src')
from tespit import Tespitci, sinif_nms
from degerlendir import ap_hesapla, yolo_oku
det = Tespitci(sys.argv[1], None, tidl=False, guven=0.01)
fs = [f for f in sorted(glob.glob(K + '/veri_hazir/images/val/*')) if max(Image.open(f).size) > 1536]
import random; random.seed(1); fs = sorted(random.sample(fs, 400))
print(len(fs), 'kare', flush=True)
def kes(H, W, n=2, o=0.15):
    cw, ch = int(W / n * (1 + o)), int(H / n * (1 + o))
    return [(min(int(i * (W - cw) / (n - 1)), W - cw), min(int(j * (H - ch) / (n - 1)), H - ch), cw, ch) for j in range(n) for i in range(n)]
kay = {m: [] for m in ('k2', 'k2+k3', 'tam+k2')}; gt = {}
for f in fs:
    im = cv2.imread(f); H, W = im.shape[:2]; ad = os.path.basename(f)
    gt[ad] = yolo_oku(K + '/veri_hazir/labels/val/' + os.path.splitext(ad)[0] + '.txt', W, H)
    tam = det._parca_isle(im, (0, 0, W, H), 0); k2 = [det._parca_isle(im, p, 0) for p in kes(H, W)]
    k3 = [det._parca_isle(im, p, 0) for p in kes(H, W, 3)]
    for m, L in (('k2', k2), ('k2+k3', k2 + k3), ('tam+k2', k2 + [tam])):
        k = np.concatenate([a[0] for a in L]); s = np.concatenate([a[1] for a in L]); c = np.concatenate([a[2] for a in L])
        t = sinif_nms(k, s, c, 0.5); kay[m].append((ad, k[t], s[t], c[t]))
for m, kk in kay.items():
    ap = [ap_hesapla(kk, gt, c)[0] for c in (0, 1)]
    print(m, 'taşıt %.3f insan %.3f mAP %.4f' % (ap[0], ap[1], np.mean(ap)), flush=True)
