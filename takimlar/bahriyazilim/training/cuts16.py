"""Split the preregistered new CANOE portions. No network needed for normal replay."""
from pathlib import Path
import json,hashlib,subprocess,argparse
import numpy as np
from .cuts14 import save, OFFSETS,LENGTH
from src.task import ROOT
OUT=ROOT/'data/fresh16'
PLAN={'20-16-07':(81000000,6000000),'21-11-31':(81000000,6000000),
      '20-18-07':(110000000,30000000),'21-14-08':(110000000,30000000)}
def collect(tmp,original):
    OUT.mkdir(parents=True,exist_ok=True)
    tmp.mkdir(parents=True,exist_ok=True)
    meta=json.loads((ROOT/'docs/v14/sources.json').read_text())
    manifest=[]
    for key,(start,size) in PLAN.items():
        name=f'canoe-2025-08-{key}'
        url=f'https://canoe-data.s3.amazonaws.com/{name}/imu/imu.csv'
        old=(original/f'new-{key}.raw').read_bytes()
        assert OFFSETS[key]+LENGTH<start
        assert hashlib.sha256(old).hexdigest()==next(v['sha256'] for v in meta if v['key']==key)
        raw=tmp/f'{key}.raw'
        hdr=tmp/f'{key}.headers'
        if not raw.exists() or raw.stat().st_size!=size:
            subprocess.run(['curl','-fsS','--retry','2','--max-time','180','--max-filesize',str(size),
                '--range',f'{start}-{start+size-1}','-D',str(hdr),url,'-o',str(raw)],check=True)
        if f'content-range: bytes {start}-{start+size-1}/' not in hdr.read_text().lower():
            raise ValueError('unexpected range')
        blob=raw.read_bytes()
        assert len(blob)==size
        a=np.loadtxt(blob.splitlines()[1:-1],delimiter=',',usecols=(0,1,2,3))
        gap=(a[0,0]-float(old.splitlines()[-2].split(b',')[0]))/1e6
        if gap<2 or not np.isfinite(a).all():raise ValueError('overlap or invalid')
        t=(a[:,0]-a[0,0])/1.e6
        g=np.rad2deg(a[:,1:])
        assert np.max(abs(g*131.072-np.round(g*131.072)))<1.e-5
        log=save(OUT,key,t,g,dict(key=key,url=url,start=start,size=size,sha256=hashlib.sha256(blob).hexdigest(),gap_s=gap))
        log['npz_sha256']=hashlib.sha256((OUT/f'{key}.npz').read_bytes()).hexdigest()
        manifest.append(log)
        print(key,log['n'],log['excluded'],log['gap_s'],flush=True)
    (ROOT/'docs/v16/cuts.json').write_text(json.dumps(manifest,indent=2)+'\n')
def datasets():
    manifest=json.loads((ROOT/'docs/v16/cuts.json').read_text())
    if [v['key'] for v in manifest]!=list(PLAN):raise ValueError('missing source')
    for item in manifest:
        key=item['key']
        f=OUT/f'{key}.npz'
        if hashlib.sha256(f.read_bytes()).hexdigest()!=item['npz_sha256']:raise ValueError(key)
        with np.load(f,allow_pickle=False) as a:
            yield key,a['ix'],a['g'],a['y'][:,21:],a['t'][:,21:]-a['t'][:,21:22]
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tmp',type=Path)
    p.add_argument('original',type=Path)
    a=p.parse_args()
    collect(a.tmp,a.original)
