"""Build new time-held-out cuts. Retain only relative times, gyro and derived labels."""
from pathlib import Path
import subprocess,hashlib,concurrent.futures,json
import numpy as np
from src.task import ROOT
KEYS={'20-16-07':22000000,'21-11-31':22000000,'20-18-07':45000000,'21-14-08':45000000}

def prepare(key):
    off=KEYS[key]
    path=ROOT/'run'/f'fresh-{key}.raw'
    if not path.exists():
        subprocess.run(['curl','-fsS','--retry','2','--range',f'{off}-{off+27999999}','--max-time','240','--max-filesize','28000000',
        f'https://canoe-data.s3.amazonaws.com/canoe-2025-08-{key}/imu/imu.csv','-o',str(path)],check=True)
    raw=path.read_bytes()
    if len(raw)!=28000000:raise ValueError('short range')
    prev=ROOT/'run'/f'later-{key}.raw'
    if not prev.exists():
        prev=ROOT.parent.parent/'bahrirota-stabil-v08/STABIL/run'/prev.name
    expected=next(x['sha'] for x in json.loads((ROOT/'docs/follow08.json').read_text())['sources'] if x['key']==key)
    if hashlib.sha256(prev.read_bytes()).hexdigest()!=expected:raise ValueError('previous sequence')
    last=float(prev.read_bytes().splitlines()[-2].split(b',')[0])
    a=np.loadtxt(raw.splitlines()[1:-1],delimiter=',',usecols=(0,1,2,3))
    gap=(a[0,0]-last)/1e6
    if gap<10:raise ValueError('overlap')
    t=(a[:,0]-a[0,0])/1e6
    g=np.rad2deg(a[:,1:])
    if np.max(abs(g*131.072-np.round(g*131.072)))>1e-5:raise ValueError('scale')
    dt=np.diff(t,prepend=-.01)
    valid=np.isfinite(a).all(1)&(dt>0)&(dt<=.04)
    ids=np.arange(0,len(t)-349,500)
    ids=np.array([i for i in ids if valid[i:i+350].all() and (np.abs(np.diff(t[i+9:i+350:10])-.1)<.06).all()])
    j=ids[:,None]+np.arange(350)
    blocks=g[j].reshape(-1,35,10,3)
    goal=blocks[:,21:]
    speed=np.sqrt((goal**2).sum(-1).mean(-1))
    # Integrate actual inter-sample intervals over each target block.
    delta=goal*dt[j].reshape(-1,35,10)[:,21:,:,None]
    np.savez_compressed(ROOT/f'test-seti/canoe/suffix-{key}.npz',ix=ids//10+19,
           t=t[j][:,9:290:10]-t[j][:,:1],g=blocks[:,:29].mean(2).astype('f'),speed=speed.astype('f'),
           turn=delta.sum(2).astype('f'),path=np.linalg.norm(delta,axis=-1).sum(2).astype('f'))
    return dict(key=key,sha=hashlib.sha256(raw).hexdigest(),start=off,gap_s=gap,valid=len(ids),excluded=len(range(0,len(t)-349,500))-len(ids))
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(2) as pool:meta=list(pool.map(prepare,KEYS))
    (ROOT/'docs/suffix09.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(meta)
