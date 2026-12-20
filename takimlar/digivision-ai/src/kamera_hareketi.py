"""Kamera (drone) hareketi kestirimi: ardışık iki kare arasındaki 2x3 kısmi afin dönüşüm.

Drone kaydığında bütün sahne kayar. 10 piksellik bir insan için birkaç piksellik kayma bile kutular
arasındaki örtüşmeyi (IoU) sıfırlar; takipçi aynı kişiye yeni kimlik verir ve sayım şişer. Arka plandaki
köşe noktaları seyrek optik akışla (Lucas-Kanade) izlenir, RANSAC ile dönme + ölçek + öteleme bulunur;
takipçi izleri bu dönüşümle taşıdıktan sonra eşler. Tespit kutuları maskelenir: hareket eden taşıtlar
kamera hareketi sanılmasın.

Takım kaptanının önceki bir takip projesindeki (aynı yazar) kamera hareketi sınıfından uyarlanmıştır. Küçük gri
görüntüde (320 px genişlik) çalışır.
"""
import cv2
import numpy as np


class KameraHareketi:
    def __init__(self, calisma_genisligi=320, en_cok_nokta=200, en_az_inlier=18, yenileme_araligi=10, en_az_oran=0.3):
        self.calisma_genisligi = calisma_genisligi
        self.en_cok_nokta, self.en_az_inlier = en_cok_nokta, en_az_inlier
        self.yenileme_araligi, self.en_az_oran = yenileme_araligi, en_az_oran  # kalabalıkta hareketli noktalar çok: %30 tutarlı yeter
        self._onceki, self._noktalar, self._sayac, self._olcek = None, None, 0, 1.0
        self.son_inlier = 0

    def _kucult(self, bgr):
        """Küçük gri görüntü ve ölçeği. 1080p'den doğrudan INTER_AREA A53'te 32 ms tutuyordu; önce 2 kat
        doğrusal küçültme (2 katta alan ortalamasına eşit), sonra gri, sonra alan küçültme: 9 ms,
        gri düzeyde en çok 1 fark."""
        h, w = bgr.shape[:2]
        olcek = min(1.0, self.calisma_genisligi / float(w))
        hedef = (int(round(w * olcek)), int(round(h * olcek)))
        if olcek <= 0.5:
            bgr = cv2.resize(bgr, (w // 2, h // 2), interpolation=cv2.INTER_LINEAR)
        if bgr.ndim == 3:
            bgr = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if olcek < 1.0:
            bgr = cv2.resize(bgr, hedef, interpolation=cv2.INTER_AREA)
        return bgr, olcek

    def hazirla(self, bgr):
        """Küçültmeyi tahmin()'den ayrı (ör. canlı uygulamada kilit dışında, paralel) yapmak için."""
        return self._kucult(bgr)

    def tahmin(self, bgr, kutular=None, hazir=None):
        """Önceki kareden bu kareye 2x3 dönüşüm (tam çözünürlük koordinatlarında); güvenilir değilse None.
        kutular: bu karedeki tespitler (N,4); bölgeleri nokta aramasından çıkarılır.
        hazir: hazirla(bgr) sonucu verilirse bgr kullanılmaz."""
        kucuk, self._olcek = hazir if hazir is not None else self._kucult(bgr)
        onceki, self._onceki = self._onceki, kucuk
        self._sayac += 1
        if onceki is None or onceki.shape != kucuk.shape:
            self._noktalar = None
            return None
        p0 = self._noktalar
        if p0 is None or len(p0) < 0.6 * self.en_cok_nokta or self._sayac % self.yenileme_araligi == 0:
            maske = np.full(onceki.shape, 255, np.uint8)
            if kutular is not None:
                for k in (np.asarray(kutular) * self._olcek).astype(int):
                    maske[max(k[1] - 2, 0):k[3] + 3, max(k[0] - 2, 0):k[2] + 3] = 0
            p0 = cv2.goodFeaturesToTrack(onceki, maxCorners=self.en_cok_nokta, qualityLevel=0.01,
                                         minDistance=8, mask=maske, blockSize=5)
        if p0 is None or len(p0) < self.en_az_inlier:
            self._noktalar, self.son_inlier = None, 0
            return None
        p0 = p0.astype(np.float32).reshape(-1, 1, 2)
        p1, durum, _ = cv2.calcOpticalFlowPyrLK(onceki, kucuk, p0, None, winSize=(21, 21), maxLevel=3)
        iyi = durum.reshape(-1) == 1
        if iyi.sum() < self.en_az_inlier:
            self._noktalar, self.son_inlier = None, 0
            return None
        cv2.setRNGSeed(12345 + self._sayac)  # tekrarlanabilir RANSAC
        A, inl = cv2.estimateAffinePartial2D(p0[iyi], p1[iyi], method=cv2.RANSAC, ransacReprojThreshold=1.5,
                                             maxIters=300, confidence=0.98)
        if A is None or inl is None:
            self._noktalar, self.son_inlier = None, 0
            return None
        inl = inl.reshape(-1) == 1
        self.son_inlier = int(inl.sum())
        self._noktalar = p1[iyi][inl]
        if self.son_inlier < self.en_az_inlier or self.son_inlier < self.en_az_oran * iyi.sum():
            return None
        A = A.astype(np.float64)
        A[:, 2] /= self._olcek  # küçük görüntüdeki öteleme -> tam çözünürlük
        return A


def kutulari_tasi(kutular, A):
    """(N,4) x1,y1,x2,y2 kutularını 2x3 dönüşümle taşır (köşeler dönüştürülüp eksene hizalı kutu alınır)."""
    if A is None or len(kutular) == 0:
        return kutular
    k = np.asarray(kutular, np.float64)
    koseler = np.stack([k[:, [0, 1]], k[:, [2, 1]], k[:, [0, 3]], k[:, [2, 3]]], 1)  # (N,4,2)
    t = koseler @ A[:, :2].T + A[:, 2]
    return np.concatenate([t.min(1), t.max(1)], 1).astype(np.float32)
