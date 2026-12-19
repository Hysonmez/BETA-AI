"""Zaman sıralı, olay hizalı yerel regresyon ve erken uyarı."""
from collections import deque
from statistics import median
import numpy as np
from .dongu import Dongu, ESIK, UFUK, sinir


def sekil(t):
    # Son 30 saniyede beşer gözlemden altı dayanıklı sıcaklık özeti.
    b = [median(t[i:i+5]) for i in range(len(t)-30,len(t),5)]
    return [v-b[-1] for v in b[:-1]]


class Evre(Dongu):
    def __init__(self, model, ornek):
        super().__init__(model)
        self.x = np.asarray(ornek['x'], dtype=float)
        self.y = np.asarray(ornek['y'], dtype=float)
        self.egitim_yasi = np.asarray(ornek['yas'])
        self.skor = 0.
        self.kaynak = 'geçmiş birikiyor'
        self.seri = 0
        self.ilk = deque(maxlen=5)
        self.v3 = None
        self.sapmalar = deque(maxlen=5)
        self.beklenen = deque()
        self.uyumsuz = False
        self.hata = None

    def ekle(self, y, eski):
        # V3 tahmini ve olay etiketi aynen korunur. Yeni uyarıyı ayrı hesapla.
        self.v3 = super().ekle(y, eski, uyari_hesapla=False)
        if eski is None:
            return None
        t = [v[0] for v in self.gecmis]
        simdi = median(t[-5:])
        tahmin = list(self.v3)
        self.skor = 0.
        self.kaynak = 'kısa geçmiş'
        self.cevrimsiz30 = self.baz30
        karar = False
        if len(t)>=30:
            x = np.asarray(sekil(t))
            yas = self.an-self.son_artis
            hizali = self.son_artis>=0 and yas<=self.p+5
            d = np.mean(((self.x-x)/.035)**2, axis=1)
            if hizali:
                d += ((self.egitim_yasi-yas)/4)**2
                d[self.egitim_yasi<0] = np.inf
            ids = np.argsort(d, kind='stable')[:15 if hizali else 25]
            w = np.exp(-.5*(d[ids]-d[ids[0]]))
            w /= w.sum()
            destek = sinir((5.-d[ids[0]])/4)
            degisim, oy = w @ self.y[ids]
            self.skor = sinir(float(oy*destek))
            self.kaynak = 'olay hizalı' if hizali else 'şekil eşleme'
            if destek==0:
                self.kaynak = 'zayıf eşleşme'
            pay = (.90 if hizali else .40)*destek
            # Sıfır çevrim ve sıfır olay değişimiyle aynı aday, ikinci ağ çağrısı olmadan.
            self.cevrimsiz30 = (float((1-pay)*self.baz30[0]+pay*simdi), self.baz30[1])
            tahmin[0] = float((1-pay)*tahmin[0]+pay*(simdi+degisim))
            karar = max(t[-30:])-min(t[-30:])>=.02 and self.skor >= (.60 if hizali else .55) and degisim>.035
        # İlk olayda zaman çıpası yok. Güçlü profil eşleşmesini kısa kopmalara dayanıklı say.
        self.ilk.append(self.oy>=4 and self.uyum>=.60 and self.v3[0]-simdi>=.06)
        self.seri = self.seri+1 if karar else 0
        ilk_karar = self.son_artis<0 and sum(self.ilk)>=3 and self.ilk[-1]
        self.fark = tahmin[0]-simdi
        if (self.seri>=3 or ilk_karar) and self.an-self.son_uyari>UFUK and self.an-self.son_artis>UFUK:
            self.uyari = True
            if ilk_karar:
                self.kaynak = "ilk çevrim"
            self.son_uyari = self.an
        self.kalan = max(0,UFUK-self.an+self.son_uyari) if self.son_uyari>self.son_artis else 0
        # Ayrı iz: gerçekleşmiş 30 sn tahminleriyle kalıcı uyumsuzluğu izle.
        if len(self.beklenen)==UFUK:
            self.hata = abs(self.beklenen.popleft()-y[0])
            self.sapmalar.append(self.hata>=2*ESIK)
            self.uyumsuz = sum(self.sapmalar)>=4
        self.beklenen.append(tahmin[0])
        return tuple(tahmin)
