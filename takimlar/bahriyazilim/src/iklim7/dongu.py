"""Nedensel çevrim eşleme. Modelin öğrenilen profili çalışmada değişmez."""
from collections import deque
from statistics import median, fmean

ESIK = 0.08
UFUK = 30


def sinir(x):
    return min(1.,max(0.,x))


class Dongu:
    def __init__(self, model):
        self.p = model['periyot']
        self.profil = model['profil']
        self.gecmis = deque(maxlen=self.p)
        self.son_uyari = self.son_artis = -100
        self.uyum = 0.
        self.faz = None
        self.an = -1
        self.uyari = self.artis = False
        self.fark = 0.
        self.kalan = 0
        self.ardisik = 0
        self.oy = 0

    def ekle(self, y, eski, uyari_hesapla=True):
        self.an += 1
        self.gecmis.append(y)
        self.artis = self.uyari = False
        if eski is None:
            return None
        t,h = zip(*self.gecmis)
        n = len(t)
        anlik = median(t[-5:])
        if n>=15 and self.an-self.son_artis>UFUK:
            self.artis = anlik-median(t[-15:-10]) >= ESIK
            if self.artis:
                self.son_artis = self.an
        # Her blok bitmiş beş gözlemden oluşur. Farkların medyanı ofseti giderir.
        blok = [median(t[n-i-5:n-i]) for i in range(0,n-4,5)]
        nem = [median(h[n-i-5:n-i]) for i in range(0,n-4,5)]
        a,b = self.profil
        adaylar=[]
        for faz in range(self.p):
            dt = [v-a[(faz-2-i*5)%self.p] for i,v in enumerate(blok)]
            taban = median(dt)
            hata = fmean(min(.10,abs(d-taban)) for d in dt)
            adaylar.append((hata,faz,taban))
        en_iyi = sorted(adaylar)[:7]
        hata,self.faz,_ = en_iyi[0]
        mutlak = fmean(abs(v-median(blok)) for v in blok)
        # Zayıf eşleşmede çevrim katkısını azalt. Skor olasılık değildir.
        self.uyum = sinir((n-20)/40)*sinir((mutlak-hata)/.016)*sinir((.045-hata)/.022)
        # Eğitimdeki dalga genliğini açıkça aşan seviye değişiminde son bloğa dön.
        kararlilik = sinir((.22-abs(anlik-median(blok)))/.08)
        nem_karar = sinir((.30-abs(nem[0]-median(nem)))/.15)
        self.uyum *= kararlilik
        dtahmin=[]
        for ileri in (30,60):
            y_t,y_h=[],[]
            for _,faz,taban in en_iyi:
                ofset = median(v-b[(faz-2-i*5)%self.p] for i,v in enumerate(nem))
                y_t.append(taban+a[(faz+ileri)%self.p])
                y_h.append(ofset+b[(faz+ileri)%self.p])
            k=len(dtahmin)
            # İleri tahminlerde uzun geçmiş ile ilk sürümü harmanla.
            pay = sinir((n-15)/65)*kararlilik
            baz_t = (1-pay)*(.6*anlik+.4*eski[k])+pay*median(blok)
            baz_h = (1-pay)*(.5*median(nem)+.5*eski[k+1])+pay*median(nem)
            baz_h = nem_karar*baz_h+(1-nem_karar)*nem[0]
            if ileri == 30:
                self.baz30 = (baz_t, baz_h)
            c=self.uyum
            dtahmin += [(1-c)*baz_t+c*median(y_t),
                        (1-.55*c*nem_karar)*baz_h+.55*c*nem_karar*median(y_h)]
        self.fark = dtahmin[0]-anlik
        # En benzer yedi fazın kaçı, 25 sn içinde 10 sn'lik hızlı artış öngörüyor?
        # 30 sn'lik izlemde beş saniyelik zamanlama payı bırakılır.
        self.oy = sum(any(a[(faz+d)%self.p]-a[(faz+d-10)%self.p]>=ESIK
                          for d in range(1,26)) for _,faz,_ in en_iyi)
        if not uyari_hesapla:
            return tuple(dtahmin)
        karar = self.oy>=5 and self.uyum>=.5 and self.fark>=ESIK/2
        self.ardisik = self.ardisik+1 if karar else 0
        if (self.ardisik>=3 and self.an-self.son_uyari>UFUK
                and self.an-self.son_artis>UFUK):
            self.uyari=True
            self.son_uyari=self.an
        self.kalan = max(0,UFUK-self.an+self.son_uyari) if self.son_uyari>self.son_artis else 0
        return tuple(dtahmin)


def olaylar(uyarilar, artislar, n):
    """Bir uyarı en fazla bir sonraki olayı yakalar. Son eksik pencere sansürlenir."""
    uygun = [s for s in artislar if s>=14]
    bos = set(uygun)
    eslesme,yanlis,eksik = [],[],[]
    for i in uyarilar:
        hedef = min((s for s in bos if i<s<=i+UFUK),default=None)
        if hedef is not None:
            eslesme.append([i,hedef])
            bos.remove(hedef)
        elif i+UFUK<n:
            yanlis.append(i)
        else:
            eksik.append(i)
    return dict(eslesme=eslesme,kacan=sorted(bos),karsiliksiz=yanlis,
                tamamlanmadi=eksik)
