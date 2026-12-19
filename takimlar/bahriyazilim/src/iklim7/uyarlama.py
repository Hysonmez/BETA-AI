"""V7.1 · Isınma eğilimi ve yalnız sonuçlanmış tahminlerle seçim.
1 Hz örneklerde CUSUM gürültü payı 0,002 °C, eşik 0,04 °C.
Bu kurallar eldeki geliştirme kayıtlarında incelendi.
"""
from collections import deque
from statistics import median

UFUK = 30


class Cusum:
    def __init__(self, k=.002, h=.04, ara=UFUK):
        self.k, self.h, self.ara = k, h, ara
        self.t = deque(maxlen=5)
        self.onceki = None
        self.s = 0.
        self.i = -1
        self.son = -10**9

    def ekle(self, sicaklik):
        """Yeni uyarı başladıysa True döndürür."""
        self.i += 1
        self.t.append(sicaklik)
        m = median(self.t)
        yeni = False
        if self.onceki is not None and self.i >= 5:
            self.s = max(0., self.s+(m-self.onceki)-self.k)
            if self.i-self.son <= self.ara:
                # Bekleme süresindeki artışı daha sonra yeni bir olay sayma.
                self.s = 0.
            elif self.s >= self.h:
                self.son, self.s, yeni = self.i, 0., True
        self.onceki = m
        return yeni


class Secici:
    """Adaylar: {'ad': (t30, h30)}. Hedefi sonuçlanan tahminlerle kanal başına seçim."""
    def __init__(self, adlar, varsayilan, k=30, en_az=10):
        self.adlar, self.varsayilan, self.k, self.en_az = list(adlar), varsayilan, k, en_az
        self.bekleyen = deque()
        self.hata = {a: [deque(maxlen=k), deque(maxlen=k)] for a in self.adlar}
        self.secim = [varsayilan, varsayilan]

    def ekle(self, y, adaylar):
        # i anında, i-30'da verilen tahminlerin hedefi y'dir.
        if len(self.bekleyen) == UFUK:
            eski = self.bekleyen.popleft()
            if eski is not None:
                for a, p in eski.items():
                    for j in range(2):
                        self.hata[a][j].append(abs(p[j]-y[j]))
        self.bekleyen.append(adaylar)
        if adaylar is None:
            return None
        out = []
        for j in range(2):
            n = min(len(self.hata[a][j]) for a in self.adlar)
            sec = self.varsayilan
            if n >= self.en_az:
                sec = min(self.adlar, key=lambda a: sum(list(self.hata[a][j])[-n:])/n)
            self.secim[j] = sec
            out.append(adaylar[sec][j])
        return tuple(out)


def nem_egilimi(gecmis, temel):
    """İki ardışık 10 sn değişimin yönü aynıysa sınırlı 20 sn devam varsayımı."""
    if len(gecmis) < 25:
        return temel, False
    h = [row[1] for row in gecmis]
    a, b, c = median(h[-25:-20]), median(h[-15:-10]), median(h[-5:])
    if (c-b)*(b-a) <= 0 or abs(c-a) < .15:
        return temel, False
    return min(100., max(0., h[-1] + min(1., max(-1., c-a)))), True
