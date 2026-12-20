"""New non-overlapping CANOE time ranges. No coordinates or absolute clock are retained."""
import hashlib,subprocess,json
from pathlib import Path
import numpy as np
from src.task import ROOT
OFFSETS={'20-16-07':65000000,'21-11-31':65000000,'20-18-07':90000000,'21-14-08':90000000}
LENGTH=15000000

def download(key,offset,dst):
    link=f'https://canoe-data.s3.amazonaws.com/canoe-2025-08-{key}/imu/imu.csv'
    header=dst.with_suffix('.headers')
    subprocess.run(['curl','-fsS','--max-time','150','--range',f'{offset}-{offset+LENGTH-1}',
                    '--max-filesize',str(LENGTH),'--retry','2','-D',str(header),link,'-o',str(dst)],check=True)
    if f'content-range: bytes {offset}-{offset+LENGTH-1}/' not in header.read_text().lower():
        raise ValueError('range not confirmed')

def prepare(key,offset,oldpath,out):
    src=ROOT/'run'/f'new-{key}.raw'
    if not src.exists():
        download(key,offset,src)
    raw=src.read_bytes()
    meta=next(r for r in json.loads((ROOT/'docs/sources10.json').read_text()) if r['key']==key)
    old=(oldpath/f"{key}-{meta['offset']}.raw").read_bytes()
    if len(raw)!=LENGTH or offset<=meta['offset']+meta['length'] or hashlib.sha256(old).hexdigest()!=meta['sha']:
        raise ValueError('source or overlap')
    x=np.loadtxt(raw.splitlines()[1:-1],delimiter=',',usecols=(0,1,2,3))
    gap=(x[0,0]-float(old.splitlines()[-2].split(b',')[0]))/1e6
    if gap<20 or not np.isfinite(x).all():
        raise ValueError('invalid gap or recording')
    t=(x[:,0]-x[0,0])/1e6
    g=np.rad2deg(x[:,1:])
    if np.max(np.abs(g*131.072-np.round(g*131.072)))>1.e-5:
        raise ValueError('gyro unit check')
    return save(out,key,t,g,dict(key=key,offset=offset,bytes=LENGTH,sha256=hashlib.sha256(raw).hexdigest(),gap_s=gap))

def save(out,key,t,g,record):
    dt=np.diff(t,prepend=-.01)
    valid=(dt>0)&(dt<=.04)
    ix=np.arange(0,len(t)-309,500)
    start=np.array([k for k in ix if valid[k:k+310].all() and np.all(abs(np.diff(t[k+9:k+310:10])-.1)<.06)],int)
    if not len(start):
        raise ValueError('no valid samples')
    idx=start[:,None]+np.arange(310)
    z=g[idx].reshape(-1,31,10,3)
    np.savez_compressed(out/f'{key}.npz',ix=start//10+19,t=t[idx][:,9::10]-t[idx][:,0:1],
        g=z[:,:29].mean(2).astype('f'),y=np.sqrt((z*z).sum(3).mean(2)).astype('f'))
    return dict(record,n=len(start),excluded=len(ix)-len(start),median_dt=float(np.median(dt)))

if __name__=='__main__':
    import sys
    out=ROOT/'data/fresh14'
    out.mkdir(exist_ok=True)
    logs=[]
    for key,offset in OFFSETS.items():
        logs.append(prepare(key,offset,Path(sys.argv[1]),out))
        print(logs[-1],flush=True)
    (ROOT/'docs/v14/sources.json').write_text(json.dumps(logs,indent=2)+'\n')
