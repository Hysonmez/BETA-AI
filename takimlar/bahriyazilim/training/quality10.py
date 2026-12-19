"""Post-hoc, same requests for every method. No matching by error magnitude."""
from src.task import ROOT
import json,numpy as np

def analysis(rows):
    keys=['now','observed','v08','gru']
    report={}
    for field in ('dvl','speed','imu2','imu3','yaw'):
        paired=[r for r in rows if all(r[k][field]>=0 for k in keys)]
        x=np.array([[r[k][field] for k in keys] for r in paired])
        trips=np.array([r['trip'] for r in paired])
        rng=np.random.default_rng(332)
        # Resample complete trips jointly to preserve pairing and serial dependence.
        ids=np.unique(trips)
        sums=np.stack([x[trips==i].sum(0) for i in ids])
        means=sums[rng.integers(len(ids),size=(5000,len(ids)))].sum(1)
        value=dict(n=len(x),excluded=len(rows)-len(x))
        for i,k in enumerate(keys):
            changes=100*(1-means[:,i]/means[:,0])
            value[k]=dict(mean=float(x[:,i].mean()),change=float(100*(1-x[:,i].mean()/x[:,0].mean())),
              interval=np.percentile(changes,[2.5,97.5]).tolist(),
              lower=int(sum(x[:,i]<x[:,0])),higher=int(sum(x[:,i]>x[:,0])),
              same=int(sum(x[:,i]==x[:,0])))
            if field=='dvl':value[k]['same_sample']=sum(r[k]['match']==r['now']['match'] for r in paired)
        report[field]=value
    return report

if __name__=='__main__':
    data=json.loads((ROOT/'run/external10.json').read_text())
    out=analysis(data['rows'])
    (ROOT/'run/quality10.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(out['dvl'])
