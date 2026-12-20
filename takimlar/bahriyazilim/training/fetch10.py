"""Download public IMU-only byte ranges, no location or imagery exported."""
import json, subprocess, hashlib
from pathlib import Path
import numpy as np
from src.task import ROOT
def get(key,start,length):
    target=ROOT/'run'/f'{key}-{start}.raw'
    if not target.exists():
        subprocess.run(['curl','-fsS','--range',f'{start}-{start+length-1}','--max-filesize',str(length),'--retry','2','--max-time','120',
                        f'https://canoe-data.s3.amazonaws.com/canoe-2025-08-{key}/imu/imu.csv','-o',str(target)],check=True)
    return target.read_bytes()
def make(source):
    key=source['key']
    start=source['start']+30000000
    row=dict(key=key,offset=start)
    try:
        raw=get(key,start,8400000)
    except subprocess.CalledProcessError as err:
        return dict(row,error=err.returncode)
    old=get(key,source['start'],28000000)
    assert hashlib.sha256(old).hexdigest()==source['sha']
    a=np.loadtxt(raw.splitlines()[1:-1],delimiter=',',usecols=(0,1,2,3))
    gap=(a[0,0]-float(old.splitlines()[-2].split(b',')[0]))/1e6
    assert gap>10
    t=(a[:,0]-a[0,0])/1e6
    g=np.rad2deg(a[:,1:])
    assert np.max(abs(g*131.072-np.round(g*131.072)))<1e-5
    dt=np.diff(t,prepend=-.01)
    valid=np.isfinite(a).all(1)&(dt>0)&(dt<=.04)
    ids=np.arange(0,len(t)-309,500)
    usable=np.array([i for i in ids if valid[i:i+310].all() and (np.abs(np.diff(t[i+9:i+310:10])-.1)<.06).all()],int)
    if not len(usable):return dict(row,error='short')
    j=usable[:,None]+np.arange(310)
    b=g[j].reshape(-1,31,10,3)
    target=ROOT/'data'/f'blind10-{key}.npz'
    np.savez_compressed(target,ix=usable//10+19,t=t[j][:,9:290:10]-t[j][:,:1],g=b[:,:29].mean(2).astype('f'),
                        speed=np.sqrt((b[:,21:]**2).sum(-1).mean(-1)).astype('f'))
    return dict(row,sha=hashlib.sha256(raw).hexdigest(),gap=gap,length=len(raw),n=len(usable),excluded=len(ids)-len(usable))
if __name__=='__main__':
    results=[]
    (ROOT/'run').mkdir(exist_ok=True)
    for source in json.loads((ROOT/'docs/suffix09.json').read_text()):
        results.append(make(source))
        print(results[-1],flush=True)
        (ROOT/'docs/sources10.json').write_text(json.dumps(results,indent=2)+'\n')
