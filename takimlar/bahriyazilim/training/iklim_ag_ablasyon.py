"""Ortam tahmininde LSTM/CNN/Ridge ufuk ağlarının katkısı: ağ çıktısı yerine pencere medyanı.
Kullanım: python -I -B iklim_ag_ablasyon.py <takim_klasoru> <cikti.json>"""
import sys, json
from pathlib import Path
import numpy as np
R=Path(sys.argv[1]).resolve(); sys.path[:0]=[str(R/'src'),str(R/'training')]
import iklim7.izle as Z, iklim7.ufuk as U
from ida import Climate, archive
from iklim_tekrar import board
orig=Z.uzun
def run(ser):
    m=Climate(); P=np.full((len(ser),2),np.nan)
    for i,x in enumerate(ser):
        r=m.add(x,'a')
        if r['pred']: P[i]=r['pred'][2:4]
    y=np.array(ser); idx=np.arange(9,len(y)-30); return np.abs(P[idx]-y[idx+30]).mean(0)
out={}
for name,ser in (('o1_11',board()),('arsiv_oda',archive())):
    y=np.array(ser); idx=np.arange(9,len(y)-30); s=np.abs(y[idx]-y[idx+30]).mean(0)
    r={}
    Z.uzun=orig; r['v7']=(run(ser)/s).round(3).tolist()
    Z.uzun=lambda model,pencere,yontem=None,cnn=None: tuple(U.hazirla(pencere)[0][j%2] for j in range(4)); r['aglar_yerine_medyan']=(run(ser)/s).round(3).tolist()
    for meth in ('ridge','cnn','lstm'):
        Z.uzun=lambda model,pencere,yontem=None,cnn=None,_m=meth: orig(model,pencere,_m,None); r['yalniz_'+meth]=(run(ser)/s).round(3).tolist()
    Z.uzun=orig; out[name]=dict(oran_son_deger=r); print(name,r)
Path(sys.argv[2]).write_text(json.dumps(out,indent=1,ensure_ascii=False))
