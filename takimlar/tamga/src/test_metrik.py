"""degerlendir.py metrik birim sınamaları: python3 src/test_metrik.py"""
import numpy as np, sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from degerlendir import metrikler, ortalama_kesinlik, nms, asil_olcege, on_isle, VARSAYILAN
from PIL import Image
g = [np.array([[10, 10, 30, 30.]]), np.array([[100, 50, 120, 70.]]), np.zeros((0, 4))]
tam = [np.c_[k, np.full(len(k), .9), np.zeros(len(k))] for k in g]
m = metrikler(tam, g, .3); assert abs(m['AP@0.5'] - 1) < 1e-9 and m['precision'] == 1 and m['recall'] == 1, m
kay = [np.c_[k + 40, np.full(len(k), .9), np.zeros(len(k))] for k in g]
assert metrikler(kay, g, .3)['AP@0.5'] == 0
alarm = tam[:2] + [np.array([[5, 5, 9, 9, .8, 0]])]
m = metrikler(alarm, g, .3); assert m['dronsuz_karede_yanlis_alarm_orani'] == 1 and abs(m['precision'] - 2/3) < 1e-9
# yarı doğru: yüksek skorlu doğru + düşük skorlu yanlış → AP 0.5 (tek gerçek kutudan biri bulundu)
assert abs(ortalama_kesinlik([.9, .1], [True, False], 2) - .5) < 1e-9
k = np.array([[0, 0, 10, 10.], [1, 1, 10, 10], [50, 50, 60, 60]]); assert list(nms(k, np.array([.9, .8, .7]), .45)) == [0, 2]
# letterbox gidiş-dönüş: 640x512 → 416x416, kutu geri aynı yere gelmeli
b = dict(VARSAYILAN); _, d = on_isle(Image.new('RGB', (640, 512)), b)
r = d[0]; kutu = np.array([[100 * r, 200 * r, 150 * r, 260 * r, .9, 0]])
assert np.allclose(asil_olcege(kutu, d)[0, :4], [100, 200, 150, 260]), asil_olcege(kutu, d)
print('tüm sınamalar geçti')
