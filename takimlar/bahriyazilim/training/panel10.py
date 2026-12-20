"""Build a portable offline reader of stored O1 decisions and matching labels."""
import json
from src.task import ROOT
from src.evaluate10 import UNSEEN,Candidate,segment
from training.validate10 import pair
from pathlib import Path
import numpy as np

def read(name):
    return json.loads((ROOT/name).read_text())
def main():
    net=Candidate()
    card=ROOT/'docs/card10'
    old=read('docs/card09/kararlar.json')['rows']
    new=read('docs/card10/kararlar.json')['rows']
    part={'all':pair(old,new),'later':pair(old[1686:],new[1686:]),'prior':pair(old[:1686],new[:1686])}
    (card/'pair.json').write_text(json.dumps(part,indent=2)+'\n')
    cuts=[]
    for i,k in enumerate(UNSEEN):
        ix,t,g,y,*_=segment(ROOT/'test-seti',k)
        p=net.forecast(g[:,:20])[0]['gru']
        for j,index in enumerate(ix):
            n=1686+400*i+j
            r=new[n]
            assert r['ix']==index and abs(y[j,r['slot']]-r['measured'])<1e-4
            cuts.append([k,j+1,r['slot'],r['decision']=='oner',old[n]['decision']=='oner',r['estimate'],r['upper'],r['delay'],
                         p[j].astype(float).round(4).tolist(),y[j,:10].astype(float).round(4).tolist(),r['measured']<=1.5])
    data=dict(pair=part,fresh=read('docs/card10/fresh10.json'),cases=cuts,quality=read('docs/quality10.json'))
    (ROOT/'STABIL-V10.html').write_text((ROOT/'web/panel10.html').read_text().replace('__DATA__',json.dumps(data,separators=(',',':'),allow_nan=False)))
if __name__=='__main__':main()
