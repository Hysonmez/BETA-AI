"""Eski V2 kaydından iki kanallı çevrim profili çıkarır."""
import json
import sys
from pathlib import Path
from statistics import median, fmean
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from iklim7.iklim import KOK, csv_oku


def egit(veri):
    if len(veri)<360:
        raise ValueError("En az 360 ölçüm gerekli")
    # Sadece eğitimde merkezli filtre. Bütün adaylar aynı zamanları kullanır.
    sic = [median(r[0] for r in veri[i-2:i+3]) for i in range(2,len(veri)-2)]
    def uzaklik(k):
        return fmean(min(.20,abs(sic[t]-sic[t-k])) for t in range(160,len(sic)))
    p = min(range(70,161),key=uzaklik)
    profil = []
    for j in range(2):
        seri = [r[j] for r in veri]
        dalga = [median(seri[i::p]) for i in range(p)]
        merkez = median(dalga)
        profil.append([round(median(dalga[(i+d)%p] for d in range(-2,3))-merkez,7)
                       for i in range(p)])
    return dict(periyot=p,profil=profil,uzaklik=round(uzaklik(p),8),
                egitim=len(veri))


if __name__=='__main__':
    m=egit(csv_oku(KOK/'training/iklim7/kalibrasyon420.csv'))
    with Path(sys.argv[1]).open('x') as f:
        json.dump(m,f,separators=(',',':'))
    print('Öğrenilen süre (s)',m['periyot'],'MAE (°C)',m['uzaklik'])
