from collections import deque
import json
from .iklim import KOK, PENCERE, tahmin, sapma
from .evre import Evre
from .motor import Cnn
from .ufuk import ADIM, uzun


def modeller():
    return [json.loads((KOK/'model/iklim7'/n).read_text()) for n in ('iklim.json','ufuk.json','dongu.json','evre.json')]


class Takip:
    def __init__(self, aglar, cnn=None):
        self.cnn = cnn if cnn is not None else Cnn()
        self.kisa, self.uzun, profil, ornek = aglar
        self.dongu = Evre(profil, ornek)
        self.onceki = None
        self.past = deque(maxlen=PENCERE)
        self.gelen = {h:deque() for h in (1,*ADIM)}
        self.hatalar = {h:[0,0.,0.] for h in self.gelen}
        self.son = deque(maxlen=5)
        self.i = -1
        self.kayit = deque(maxlen=60)
        self.olay = deque(maxlen=3)
        self.sayi = 0
        self.durum = ''

    def ekle(self, y):
        self.i += 1
        self.kayit.append(y)
        self.past.append(y)
        oran, kanal = 0., ''
        for h, kuyruk in self.gelen.items():
            if len(kuyruk) == h:
                p = kuyruk.popleft()
                self.hatalar[h][0] += 1
                for j in range(2):
                    self.hatalar[h][j+1] += abs(y[j]-p[j])
                if h==1:
                    oran,kanal = sapma(self.kisa,y,p)
                    self.son.append(kanal if oran>1 else '')
        hedef = None
        self.onceki = uzun(self.uzun,list(self.past),cnn=self.cnn) if len(self.past)==PENCERE else None
        gelecek = self.dongu.ekle(y,self.onceki)
        durum = 'Başlangıç'
        if len(self.past)==PENCERE:
            a = list(self.past)
            hedef = tahmin(self.kisa,a)+gelecek
            for k,h in enumerate(self.gelen):
                self.gelen[h].append(hedef[2*k:2*k+2])
            durum = 'Olağan'
            if oran > 1:
                self.sayi += 1
                durum = 'Anlık sapma · '+kanal
            for ad in ('sicaklik','nem'):
                if self.son.count(ad)>=3:
                    durum = 'Sık sapma · '+ad
            if self.dongu.uyumsuz:
                durum = 'Tahmin uyumsuzluğu'
            if self.dongu.artis or 0<=self.i-self.dongu.son_artis<5:
                durum = 'Isınma eğilimi'
            elif self.dongu.kalan:
                durum = 'Ön uyarı · sıcaklık'
            durum = durum.replace('sicaklik','sıcaklık')
            if durum != self.durum and durum!='Olağan':
                self.olay.appendleft((self.i,durum))
        self.durum = durum
        return dict(s=self.i, olcum=y, tahmin=hedef, durum=durum, oran=oran, kanal=kanal,
                    uyum=self.dongu.uyum, uyari=self.dongu.uyari, artis=self.dongu.artis,
                    skor=self.dongu.skor, kaynak=self.dongu.kaynak, uyumsuz=self.dongu.uyumsuz,
                    fark=self.dongu.fark, kalan=self.dongu.kalan, oy=self.dongu.oy)
