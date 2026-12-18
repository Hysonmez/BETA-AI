"""Takipçi deneyi: gerçek test karelerinde drone kaydırması taklidi; gerçek nesne sayısı bilinir.
Ölçüt: benzersiz sayım / gerçek sayı ve nesne başına kimlik sayısı (ideal 1)."""
import os, sys, pickle, numpy as np, cv2
K = os.environ.get('CALISMA_KOKU', os.path.expanduser('~/gemstone_o1_yarisma'))  # çalışma klasörü
sys.path.insert(0, K + '/takim/src')
from tespit import Tespitci
from takip import Takipci, _iou
from kamera_hareketi import KameraHareketi
from degerlendir import yolo_oku
TS = K + '/takim/test-seti'
onbellek = K + '/analiz/takip_deney.pkl'
HIZLAR = [3, 6, 10]  # tam çözünürlükte piksel/kare kaydırma
def dizi(img, v, n=30, aci=0.08):
    H, W = img.shape[:2]; cw, ch = 1600, 900
    for t in range(n):
        cx = W / 2 + (t - n / 2) * v * 0.8; cy = H / 2 + (t - n / 2) * v * 0.45
        M = cv2.getRotationMatrix2D((cx, cy), aci * (t - n / 2), 1.0)
        M[:, 2] += [cw / 2 - cx, ch / 2 - cy]
        yield M, cv2.warpAffine(img, M, (cw, ch), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
if not os.path.exists(onbellek):
    det = Tespitci(K + '/model_cikti/yolox_s_lite_960_ft.onnx', None, tidl=False, guven=0.2)
    adlar = sorted(os.listdir(TS + '/etiketler'))
    yogun = sorted(adlar, key=lambda f: -sum(1 for l in open(TS + '/etiketler/' + f) if l.startswith('1 ')))[:6:2]
    kayit = []
    for f in yogun:
        img = cv2.imread(TS + '/goruntuler/' + f[:-4] + '.jpg'); H, W = img.shape[:2]
        gk, gc = yolo_oku(TS + '/etiketler/' + f, W, H)
        for v in HIZLAR:
            seq = []
            for M, kare in dizi(img, v):
                k, s, c = det.tespit_hassas(kare)
                koseler = np.stack([gk[:, [0, 1]], gk[:, [2, 3]]], 1) @ M[:, :2].T + M[:, 2]
                g = np.concatenate([koseler.min(1), koseler.max(1)], 1)
                ic = (g[:, 0] > 0) & (g[:, 1] > 0) & (g[:, 2] < 1600) & (g[:, 3] < 900)
                seq.append((kare, k, s, c, g, gc, ic))
            kayit.append((f, v, seq))
            print(f, v, 'tamam', flush=True)
    pickle.dump(kayit, open(onbellek, 'wb'))
kayit = pickle.load(open(onbellek, 'rb'))
def calistir(seq, ayar):
    trk = Takipci(merkez_kapisi=ayar['kapi']); km = KameraHareketi()
    eslesen = {}  # gt indeks -> {iz id}
    gorulen = set()
    for kare, k, s, c, g, gc, ic in seq:
        A = km.tahmin(kare, k) if ayar['kamera'] else None
        izler = trk.guncelle(k, s, c, A)
        for j in np.where(ic)[0]:
            gorulen.add(j)
        if izler:
            ik = np.array([z['kutu'] for z in izler]); ic_s = np.array([z['sinif'] for z in izler])
            o = _iou(g, ik)
            for j in np.where(ic)[0]:
                m = np.where((o[j] > 0.3) & (ic_s == gc[j]))[0]
                if len(m):
                    eslesen.setdefault(j, set()).add(izler[m[o[j, m].argmax()]]['id'])
    gercek = {sn: sum(1 for j in gorulen if gc[j] == sn) for sn in (0, 1)}
    kim = {sn: [len(v) for j, v in eslesen.items() if gc[j] == sn] for sn in (0, 1)}
    return trk.sayim, gercek, kim
AYARLAR = [('eski (yalnız IoU)', dict(kapi=False, kamera=False)), ('+ merkez kapısı', dict(kapi=True, kamera=False)),
           ('+ kapı + kamera telafisi', dict(kapi=True, kamera=True))]
for v in HIZLAR:
    print(f'\n== kaydırma {v} px/kare (+0,08°/kare dönme) ==')
    for ad, ayar in AYARLAR:
        say = {0: 0, 1: 0}; ger = {0: 0, 1: 0}; kim = {0: [], 1: []}
        for f, vv, seq in kayit:
            if vv != v: continue
            a, b, c = calistir(seq, ayar)
            for sn in (0, 1):
                say[sn] += a[sn]; ger[sn] += b[sn]; kim[sn] += c[sn]
        print(f'{ad:26s} insan: sayım {say[1]:4d} / gerçek {ger[1]:4d}, nesne başına kimlik {np.mean(kim[1]):.2f} | '
              f'taşıt: sayım {say[0]:3d} / gerçek {ger[0]:3d}, kimlik {np.mean(kim[0]) if kim[0] else float("nan"):.2f}')
