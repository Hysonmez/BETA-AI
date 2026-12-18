"""Hafif IoU takipçisi (CPU): kareler arası kimlik ve benzersiz nesne sayımı.

Yüksek güvenli tespitler önce eşlenir, düşük güvenliler kalan izleri sürdürür
(ByteTrack fikri, Kalman'sız sade sürüm). Bir iz `onay` kare görülünce sayılır.
"""
import numpy as np


def _iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    k = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return k / (aa[:, None] + bb[None, :] - k + 1e-9)


class Takipci:
    def __init__(self, yuksek=0.45, dusuk=0.2, iou_esik=0.3, kayip_sinir=15, onay=3):
        self.yuksek, self.dusuk, self.iou_esik = yuksek, dusuk, iou_esik
        self.kayip_sinir, self.onay = kayip_sinir, onay
        self.izler = []  # dict: kutu, sinif, id, gorulme, kayip, hiz
        self.sonraki = 1
        self.sayim = {0: 0, 1: 0}

    def _esle(self, izler, kutular, siniflar):
        o = _iou(np.array([i['kutu'] + i['hiz'] for i in izler]).reshape(-1, 4), kutular)
        for j, i in enumerate(izler):
            o[j, siniflar != i['sinif']] = 0
        eslesme = []
        while o.size and o.max() >= self.iou_esik:
            j, k = np.unravel_index(o.argmax(), o.shape)
            eslesme.append((j, k))
            o[j, :] = 0; o[:, k] = 0
        return eslesme

    def guncelle(self, kutular, skorlar, siniflar):
        for grup, m in (('yuksek', skorlar >= self.yuksek), ('dusuk', (skorlar >= self.dusuk) & (skorlar < self.yuksek))):
            adaylar = [i for i in self.izler if not i.get('_bu_kare')]
            k, c = kutular[m], siniflar[m]
            kullanilan = set()
            for j, n in self._esle(adaylar, k, c):
                iz = adaylar[j]
                iz['hiz'] = 0.6 * iz['hiz'] + 0.4 * (k[n] - iz['kutu'])
                iz['kutu'] = k[n].astype(np.float32)
                iz['gorulme'] += 1; iz['kayip'] = 0; iz['_bu_kare'] = True
                if iz['gorulme'] == self.onay:
                    self.sayim[iz['sinif']] += 1
                kullanilan.add(n)
            if grup == 'yuksek':
                for n in range(len(k)):
                    if n not in kullanilan:
                        self.izler.append({'kutu': k[n].astype(np.float32), 'sinif': int(c[n]), 'id': self.sonraki,
                                           'gorulme': 1, 'kayip': 0, 'hiz': np.zeros(4, np.float32), '_bu_kare': True})
                        self.sonraki += 1
        for i in self.izler:
            if not i.pop('_bu_kare', False):
                i['kayip'] += 1
                i['kutu'] = i['kutu'] + i['hiz']
        self.izler = [i for i in self.izler if i['kayip'] <= self.kayip_sinir]
        gorunen = [i for i in self.izler if i['kayip'] == 0 and i['gorulme'] >= self.onay]
        return gorunen
