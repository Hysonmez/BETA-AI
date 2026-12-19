"""Yalnız geliştirme için ayrılan üç oturumdan gözetimli örnek bankası."""
from pathlib import Path
import json
import sys
from statistics import median
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from iklim7.iklim import KOK,csv_oku
from iklim7.dongu import ESIK,UFUK
from iklim7.evre import sekil

KAYITLAR = ('egitim.csv','dogrulama.csv','kalibrasyon420.csv')


def egit():
    m = dict(x=[],y=[],yas=[])
    for dosya in KAYITLAR:
        t = [v[0] for v in csv_oku(KOK/'training/iklim7'/dosya)]
        b = [median(t[max(0,i-4):i+1]) for i in range(len(t))]
        olay = []
        for i in range(14,len(t)):
            if b[i]-b[i-10]>=ESIK and (not olay or i-olay[-1]>UFUK):
                olay.append(i)
        for i in range(29,len(t)-UFUK):
            son = max((s for s in olay if s<=i), default=None)
            m['yas'].append(i-son if son is not None else -1)
            m['x'].append([round(z,6) for z in sekil(t[i-29:i+1])])
            m['y'].append([round(t[i+UFUK]-b[i],6),int(any(4<=s-i<=26 for s in olay))])
    return m


if __name__=='__main__':
    with Path(sys.argv[1]).open('x') as f:
        json.dump(egit(),f,separators=(',',':'))
