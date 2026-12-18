"""Masaüstü için tanıtım videosu: eğitimde hiç görülmemiş test videoları; solda canlı kip (tam kare),
sağda hassas kip (2x2 kesit); kutular takip numaralı, sayımlar ekranda. Bilgisayarda (CPU, FP32)."""
import csv, os, re, sys, time
import cv2, numpy as np
K = os.environ.get('CALISMA_KOKU', os.path.expanduser('~/gemstone_o1_yarisma'))  # çalışma klasörü
sys.path.insert(0, K + '/takim/src')
from tespit import Tespitci, ciz
from takip import Takipci
from kamera_hareketi import KameraHareketi
GRUPLAR = [('7sbt-9_YW50aXBoYXNlX2dyb3VwX3Nsb3c', 'Kalabalık: çok sayıda küçük insan'),
           ('13sbt-asphalt-paver-machine-working-on-the-road-construc-XWNADZH', 'Yol çalışması: işçiler ve iş makineleri'),
           ('13sbt-top-down-aerial-city-view-of-freeway-busy-city-roa-DHP4ANY', 'Şehir otoyolu: yoğun taşıt'),
           ('7sbt-opencast-mining-clay-or-calx-quarry-with-lots-of-m-5UHA9DT', 'Maden ocağı: uzak taşıtlar')]
det = Tespitci(K + '/model_cikti/yolox_s_lite_960_ft.onnx', None, tidl=False, guven=0.3)
satir = list(csv.DictReader(open(K + '/veri_hazir/bolme.csv')))
cikti = sys.argv[1]
W, H = 1920, 1080 // 2 + 90
yaz = cv2.VideoWriter(cikti, cv2.VideoWriter_fourcc(*'mp4v'), 6, (W, H))
FONT = cv2.FONT_HERSHEY_SIMPLEX
def metin(im, t, xy, s=0.7, r=(255, 255, 255), k=2):
    cv2.putText(im, t, xy, FONT, s, (0, 0, 0), k + 3, cv2.LINE_AA); cv2.putText(im, t, xy, FONT, s, r, k, cv2.LINE_AA)
def ascii_tr(t):
    return t.translate(str.maketrans('çğıöşüÇĞİÖŞÜ', 'cgiosuCGIOSU'))
def kapak(baslik, alt, n=12):
    for _ in range(n):
        im = np.full((H, W, 3), 24, np.uint8)
        metin(im, ascii_tr(baslik), (80, 250), 1.6, (255, 255, 255), 3)
        metin(im, ascii_tr(alt), (80, 330), 0.9, (200, 200, 200), 2)
        yaz.write(im)
kapak('DigiVision AI - drone goruntusunde insan ve tasit tespiti',
      'Egitimde hic gorulmemis test videolari. Sol: canli kip (tam kare)  |  Sag: hassas kip (2x2 kesit). Turuncu: tasit, yesil: insan', 18)
for g, ad in GRUPLAR:
    kareler = sorted([r for r in satir if r['video_grubu'] == g and r['bolme'] == 'test'],
                     key=lambda r: [int(x) for x in re.findall(r'\d+', os.path.basename(r['kaynak_dosya']))[-1:]] or [0])
    kapak(ad, f'{len(kareler)} kare, video grubu egitim ve dogrulamada yok', 8)
    tk, th = Takipci(), Takipci(); km1, km2 = KameraHareketi(), KameraHareketi()
    for r in kareler:
        im = cv2.imread(f"{K}/veri_hazir/images/test/{r['ad']}.jpg")
        im = cv2.resize(im, (1920, 1080))
        t = time.perf_counter(); kc, sc, cc = det.tespit(im); t1 = time.perf_counter()
        kh, sh, ch = det.tespit_hassas(im); t2 = time.perf_counter()
        paneller = []
        for kip, (k, s, c), trk, km in (('CANLI KIP (tam kare, 1 gecis)', (kc, sc, cc), tk, km1),
                                         ('HASSAS KIP (2x2 kesit, 4 gecis)', (kh, sh, ch), th, km2)):
            izler = trk.guncelle(k, s, c, km.tahmin(im, k))
            p = im.copy()
            ciz(p, k, None, c)
            p = cv2.resize(p, (960, 540), interpolation=cv2.INTER_AREA)
            ni, nt = int((c == 1).sum()), int((c == 0).sum())
            ust = np.full((90, 960, 3), 24, np.uint8)
            metin(ust, kip, (14, 32), 0.8, (255, 255, 255), 2)
            metin(ust, f'insan {ni}   tasit {nt}', (14, 72), 0.8, (90, 230, 90), 2)
            metin(ust, f'benzersiz (takip): insan {trk.sayim[1]} tasit {trk.sayim[0]}', (420, 72), 0.6, (200, 200, 200), 1)
            paneller.append(np.vstack([ust, p]))
        yaz.write(np.hstack(paneller))
yaz.release()
print('yazıldı', cikti)
