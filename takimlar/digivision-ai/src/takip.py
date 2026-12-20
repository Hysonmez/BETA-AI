"""Hafif IoU takipçisi (CPU): kareler arası kimlik ve benzersiz nesne sayımı.

Yüksek güvenli tespitler önce eşlenir, düşük güvenliler kalan izleri sürdürür
(ByteTrack fikri, Kalman'sız sade sürüm). Bir iz `onay` kare görülünce sayılır.

Küçük hedefler için iki ek (drone görüntüsünde insanlar 8-20 piksel):
- Kamera hareketi telafisi: guncelle(..., A=2x3 dönüşüm) verilirse izler önce kameranın kaymasıyla
  taşınır, sonra eşlenir (kamera_hareketi.py). Hız yalnız nesnenin kendi hareketini tutar.
- Merkez kapısı: IoU ile eşlenemeyen izler, aynı sınıftan en yakın tespitle merkez uzaklığına göre
  eşlenir. Kapı yarıçapı hedef boyuyla ölçeklenir ama piksel cinsinden bir alt sınırı vardır:
  10 piksellik bir insanda 3 piksellik kayma IoU'yu 0,3'ün altına düşürür, kimlik değişmemelidir.
  (Aynı ders: OpenCV TrackerNano'da küçük hedefleri 10 piksele kırpan sınırın kaldırılması, #30772.)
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
    def __init__(self, yuksek=0.45, dusuk=0.2, iou_esik=0.3, kayip_sinir=15, onay=3,
                 merkez_kapisi=True, kapi_carpan=1.0, kapi_en_az_px=6.0):
        self.yuksek, self.dusuk, self.iou_esik = yuksek, dusuk, iou_esik
        self.merkez_kapisi, self.kapi_carpan, self.kapi_en_az_px = merkez_kapisi, kapi_carpan, kapi_en_az_px
        self.kayip_sinir, self.onay = kayip_sinir, onay
        self.izler = []  # dict: kutu, sinif, id, gorulme, kayip, hiz
        self.sonraki = 1
        self.sayim = {0: 0, 1: 0}

    def _esle(self, izler, kutular, siniflar):
        tahmin = np.array([i['kutu'] + i['hiz'] for i in izler]).reshape(-1, 4)
        o = _iou(tahmin, kutular)
        for j, i in enumerate(izler):
            o[j, siniflar != i['sinif']] = 0
        eslesme = []
        while o.size and o.max() >= self.iou_esik:
            j, k = np.unravel_index(o.argmax(), o.shape)
            eslesme.append((j, k))
            o[j, :] = 0; o[:, k] = 0
        if self.merkez_kapisi and len(tahmin) and len(kutular):
            bos_iz = set(range(len(tahmin))) - {j for j, _ in eslesme}
            bos_kt = set(range(len(kutular))) - {k for _, k in eslesme}
            if bos_iz and bos_kt:
                mi = (tahmin[:, :2] + tahmin[:, 2:]) / 2; mk = (kutular[:, :2] + kutular[:, 2:]) / 2
                d = np.linalg.norm(mi[:, None] - mk[None], axis=2)
                boy = np.sqrt(np.clip((tahmin[:, 2] - tahmin[:, 0]) * (tahmin[:, 3] - tahmin[:, 1]), 1, None))
                yaricap = np.maximum(self.kapi_carpan * boy, self.kapi_en_az_px)
                aday = [(d[j, k] / yaricap[j], j, k) for j in bos_iz for k in bos_kt
                        if siniflar[k] == izler[j]['sinif'] and d[j, k] <= yaricap[j]]
                for _, j, k in sorted(aday):
                    if j in bos_iz and k in bos_kt:
                        eslesme.append((j, k)); bos_iz.discard(j); bos_kt.discard(k)
        return eslesme

    def guncelle(self, kutular, skorlar, siniflar, A=None):
        """A: önceki kareden bu kareye kamera dönüşümü (2x3) ya da None."""
        if A is not None and self.izler:
            from kamera_hareketi import kutulari_tasi
            tasinmis = kutulari_tasi(np.array([i['kutu'] for i in self.izler]), A)
            for i, k in zip(self.izler, tasinmis):
                i['kutu'] = k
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
