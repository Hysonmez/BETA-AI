"""Dış veri testi: UAV123 (Mueller vd., ECCV 2016) drone videoları; eğitimde hiç kullanılmadı.
UAV123 tek hedef takip veri setidir: her karede yalnız bir nesne etiketli. Ölçüt: etiketli hedefin
doğru sınıfla bulunma oranı (IoU >= 0,5 ve >= 0,3), dizi başına her N. kare. Kesinlik ölçülemez
(diğer nesneler etiketsiz). Kipler: tam kare ve 2x2 kesit (720p'de de zorla)."""
import json, os, re, sys, time, numpy as np, cv2
K = os.environ.get('CALISMA_KOKU', os.path.expanduser('~/gemstone_o1_yarisma'))
sys.path.insert(0, K + '/takim/src')
from tespit import Tespitci, sinif_nms
from degerlendir import iou
U = os.path.expanduser('~/veri_setleri/uav123/UAV123')
meta = json.load(open(os.path.expanduser('~/veri_setleri/uav123_meta/uav123.json')))['UAV123']
SINIF = {'car': 0, 'truck': 0, 'person': 1, 'group': 1, 'bike': 1}  # bike: bisikletli insan
ADIM = int(os.environ.get('ADIM', 20))
model = sys.argv[1]
det = Tespitci(model, None, tidl=False, guven=0.25)
class Zorla(Tespitci): pass
def kesitler(H, W, n=2, ort=0.15):
    cw, ch = int(W / n * (1 + ort)), int(H / n * (1 + ort)); p = []
    for j in range(n):
        for i in range(n):
            p.append((min(int(i * (W - cw) / max(n - 1, 1)), W - cw), min(int(j * (H - ch) / max(n - 1, 1)), H - ch), cw, ch))
    return p
def calistir(im, kip):
    H, W = im.shape[:2]
    if kip == 'tam':
        return det.tespit(im)
    P = kesitler(H, W) + ([(0, 0, W, H)] if kip == 'k2+tam' else [])
    L = [det._parca_isle(im, p, 0) for p in P]
    k = np.concatenate([a[0] for a in L]); s = np.concatenate([a[1] for a in L]); c = np.concatenate([a[2] for a in L])
    t = sinif_nms(k, s, c, det.nms_esik); return k[t], s[t], c[t]
KIPLER = ['tam', 'k2', 'k2+tam']
sonuc = {kp: {} for kp in KIPLER}; sure = {kp: 0.0 for kp in KIPLER}; nkare = 0
for ad, m in meta.items():
    tur = re.match('[a-z]+', ad).group()
    if tur not in SINIF: continue
    gt = np.genfromtxt(f'{U}/anno/UAV123/{ad}.txt', delimiter=',')
    bas = int(m['start_frame'])
    for kp in KIPLER: sonuc[kp].setdefault(tur, [0, 0, 0])
    for i in range(0, len(gt), ADIM):
        g = gt[i]
        if np.isnan(g).any() or g[2] < 2 or g[3] < 2: continue
        im = cv2.imread(f"{U}/data_seq/UAV123/{m['folder_name']}/{bas + i:06d}.jpg")
        if im is None: continue
        gk = np.array([[g[0], g[1], g[0] + g[2], g[1] + g[3]]]); nkare += 1
        for kp in KIPLER:
            t = time.perf_counter(); k, s, c = calistir(im, kp); sure[kp] += time.perf_counter() - t
            k = k[c == SINIF[tur]]
            v = iou(gk, k)[0].max() if len(k) else 0.0
            r = sonuc[kp][tur]; r[0] += 1; r[1] += int(v >= 0.5); r[2] += int(v >= 0.3)
    print(ad, nkare, {kp: {t: f'{r[1]/max(r[0],1):.3f}' for t, r in sonuc[kp].items()} for kp in KIPLER}, flush=True)
print('\n== Sonuç (hedefin doğru sınıfla bulunma oranı; IoU>=0,5 / IoU>=0,3) ==')
for kp in KIPLER:
    top = np.array(list(sonuc[kp].values())).sum(0)
    print(f'{kp:8s}', ' '.join(f'{t}: {r[1]/r[0]:.3f}/{r[2]/r[0]:.3f} (n={r[0]})' for t, r in sonuc[kp].items()),
          f'| toplam {top[1]/top[0]:.3f}/{top[2]/top[0]:.3f}', f'| {sure[kp]/nkare*1000:.0f} ms/kare (PC CPU)')
json.dump({kp: sonuc[kp] for kp in KIPLER}, open(K + '/analiz/uav123_sonuc.json', 'w'))
