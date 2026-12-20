"""Readable paired evidence. Keep outcomes and other sensors outside inference."""
import csv,json
import numpy as np
from .replay110 import DOC,ROOT,cases
from .flow19 import continuous
from .buffer110 import duration100

def build():
    board=DOC/'board'
    events=[]
    gyro={k:(t,x) for k,_,t,x in continuous()}
    with np.load(board/'trace.npz') as z, np.load(ROOT/'docs/v16/predictability/blocks.npz') as checks:
        for key,ix,g,y,t in cases('prior'):
            k=int(key[-2:])
            time,x=gyro[key]
            a=z['v110.prior.'+key]
            for i,r in enumerate(a):
                j=int(r[1])
                eligible=np.flatnonzero((y[i,:9]<=1.5)&(t[i,:9]<=.9000001))
                target=int(ix[i]+2+j)
                u=float(checks[f'{k}_imu2'][target])
                v=float(checks[f'{k}_imu3'][target])
                labels=('approved' if r[2] else 'declined' if j in eligible else
                        'other_slot' if len(eligible)>0 else 'none')
                events.append(dict(key=key,ix=int(ix[i]),slot=j,eligible=' '.join(map(str,eligible)),
                                state=labels,reason=int(r[24]),wave=r[33],hf=r[22],hf_p=r[21],
                                six_upper=r[45] if r[43] else '',rms=r[6],
                                rms100=duration100(time,x,10*target),imu2=u,imu3=v,lead_ms=r[36]))
    with (DOC/'requests.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(events[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(events)
    print({k:sum(r['state']==k for r in events) for k in ('none','other_slot','declined','approved')})
    with (np.load(board/'trace.npz') as z,
          np.load(ROOT/'docs/v19/board/trace.npz') as old,
          np.load(ROOT/'docs/v18/board/trace.npz') as past,
          (DOC/'route85.csv').open('w',newline='') as f):
        w=csv.writer(f,lineterminator='\n')
        w.writerow('ix slot authorised18 authorised19 authorised110 risk19 bound19 bound110 observed'.split())
        for key,*_ in cases('external'):
            tag='.external.'+key
            for i,j,k in zip(past['v18'+tag],old['v19'+tag],z['v110'+tag],strict=True):
                if i[2] or j[2] or k[2]:
                    w.writerow([int(k[0]),int(k[1]),int(i[2]),int(j[2]),int(k[2]),j[14],j[4],k[4],k[6]])
if __name__=='__main__':build()
