"""Create a standalone request explorer using the frozen study and recorded outcomes."""
from pathlib import Path
import json
from .check_v2 import outcomes,records
from .study20 import DOC,STUDY,ROOT,verify
import numpy as np

def render():
    verify()
    tables=[outcomes(DOC/'study'/n) for n,_,_ in STUDY]
    data=[]
    for k,x,t in records():
        r=tables[0][k]
        pairs=[int(r['base_slot']) if int(r['base_yes']) else -1]
        for t0 in tables:
            s=t0[k]
            pairs.append(int(s['slot']) if int(s['yes']) else -1)
        y=np.linalg.norm(x[:,:3].astype('d').reshape(30,30),axis=1)[21:]/np.sqrt(10)
        data.append([k[1],k[2],int(r['reachable']),pairs,y.round(6).tolist(),int(r['base_slot'])])
    tmpl=(ROOT/'training/panel_v2.template').read_text()
    (ROOT/'STABIL-V20.html').write_text(tmpl.replace('DATA_ROWS',json.dumps(data,separators=(',',':'))))

if __name__=='__main__':render()
