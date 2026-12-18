"""Test setinde insan sınıfı teşhisi: tahminleri kaydeder, boyut/kaynak kırılımı çıkarır."""
import sys, os, pickle, csv, numpy as np
K = os.environ.get('CALISMA_KOKU', os.path.expanduser('~/gemstone_o1_yarisma'))  # çalışma klasörü (takim/, veri_hazir/, model_cikti/)
sys.path.insert(0, K + '/takim/src')
from tespit import Tespitci
import goruntu
from degerlendir import yolo_oku, iou, ap_hesapla
model = sys.argv[1] if len(sys.argv) > 1 else K + '/model_cikti/yolox_s_lite_960.onnx'
cikti = sys.argv[2] if len(sys.argv) > 2 else K + '/analiz/tahmin_S.pkl'
ts = K + '/takim/test-seti'
if not os.path.exists(cikti):
    det = Tespitci(model, None, tidl=False, guven=0.01, nms_esik=0.5)
    gt, canli, hassas = {}, [], []
    for f in sorted(os.listdir(ts + '/goruntuler')):
        b = goruntu.oku(ts + '/goruntuler/' + f); H, W = b.shape[:2]
        gt[f] = yolo_oku(ts + '/etiketler/' + os.path.splitext(f)[0] + '.txt', W, H)
        canli.append((f, *det.tespit(b))); hassas.append((f, *det.tespit_hassas(b)))
    pickle.dump((gt, canli, hassas), open(cikti, 'wb'))
gt, canli, hassas = pickle.load(open(cikti, 'rb'))
kay = {r[0] + '.jpg': r[2] for r in csv.reader(open(ts + '/kaynak.csv')) if r[0] != 'ornek'}  # 3. sütun: kaynak_dosya
def kaynak(f):
    s = kay.get(f, '?').split('/')[-1]
    if s[:7].isdigit(): return 'visdrone'
    if 'teknofes' in s.lower(): return 'teknofest'
    if 'sbt' in s[:6]: return 'roboflow-sbt'
    return 'diger'
kenar = lambda k: np.sqrt((k[2] - k[0]) * (k[3] - k[1]))
print('insan GT kenar dağılımı (piksel, özgün çözünürlük):')
tum = np.concatenate([[kenar(k) for k in g[0][g[1] == 1]] for g in gt.values()])
print('  adet', len(tum), 'yüzdelik 10/25/50/75/90:', np.percentile(tum, [10, 25, 50, 75, 90]).round(1))
tum0 = np.concatenate([[kenar(k) for k in g[0][g[1] == 0]] for g in gt.values()])
print('taşıt GT kenar medyan', np.median(tum0).round(1), 'adet', len(tum0))
for ad, kayit in [('canlı', canli), ('hassas', hassas)]:
    print(f'\n== {ad} kip ==')
    for c, cad in [(0, 'taşıt'), (1, 'insan')]:
        print(f' {cad} AP50 {ap_hesapla(kayit, gt, c)[0]:.3f}')
    for lo, hi in [(0, 8), (8, 12), (12, 16), (16, 24), (24, 32), (32, 64), (64, 1e9)]:
        f = lambda k, lo=lo, hi=hi: lo <= kenar(k) < hi
        a, tp, n = ap_hesapla(kayit, gt, 1, 0.5, f)
        print(f'  insan kenar {lo:>3}-{hi if hi<1e9 else "∞":>3}: n={n:5d} AP50={a:.3f} max-duyarlılık={tp/max(n,1):.3f}')
    # kaynağa göre
    for kn in ['visdrone', 'teknofest', 'roboflow-sbt', 'diger']:
        gg = {f: v for f, v in gt.items() if kaynak(f) == kn}
        if not gg: continue
        kk = [r for r in kayit if r[0] in gg]
        a1 = ap_hesapla(kk, gg, 1)[0]; a0 = ap_hesapla(kk, gg, 0)[0]
        ni = sum(int((v[1] == 1).sum()) for v in gg.values())
        print(f'  kaynak {kn:13s} görüntü={len(gg):3d} insan={ni:5d} AP_insan={a1:.3f} AP_taşıt={a0:.3f}')
# IoU 0.3'te insan AP (yerelleştirme mi tespit mi?)
print('\nhassas insan AP @IoU0.3 =', round(ap_hesapla(hassas, gt, 1, 0.3)[0], 3))
# sınıf karışıklığı: insan GT'ye 0.3 üstü taşıt tahmini
kar = 0; n = 0
for f, k, s, c in hassas:
    g, gc = gt[f]; gi = g[gc == 1]; n += len(gi)
    kt = k[(c == 0) & (s > 0.3)]
    if len(gi) and len(kt): kar += int((iou(gi, kt).max(1) > 0.5).sum())
print('insan GT olup taşıt diye (>0.3) tespit edilen:', kar, '/', n)
