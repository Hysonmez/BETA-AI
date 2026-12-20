"""Reassign V0.8 follow-up to development. Reject temporal overlap in both directions."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from src.task import ROOT

def sha(b):return hashlib.sha256(b).hexdigest()

def prepare(base):
    old=base/'bahrirota-stabil-v08/STABIL/run'
    after=base/'bahrirota-stabil-v09/STABIL/run'
    dev=ROOT/'data/v17'
    dev.mkdir(parents=True,exist_ok=True)
    log=[]
    for item in json.loads((ROOT/'docs/follow08.json').read_text())['sources']:
        k=item['key']
        raw=(old/f'later-{k}.raw').read_bytes()
        if sha(raw)!=item['sha']:raise ValueError(k)
        before=(old/f'canoe-2025-08-{k}.part').read_bytes().splitlines()
        early=k in ('20-16-07','21-11-31','28-14-13')
        last=float(before[30000 if early else -2].split(b',')[0])
        a=np.loadtxt(raw.splitlines()[1:-1],delimiter=',',usecols=(0,1,2,3))
        gap1=(a[0,0]-last)/1e6
        gap2=None
        if k!='28-14-13':
            nxt=(after/f'fresh-{k}.raw').read_bytes().splitlines()[1]
            gap2=(float(nxt.split(b',')[0])-a[-1,0])/1e6
        if gap1<10 or (gap2 is not None and gap2<10):raise ValueError('overlap')
        a=a[:len(a)//10*10]
        t=(a[:,0]-a[0,0])/1.e6
        if not np.all(np.isfinite(a)) or not np.all((np.diff(t)>0)&(np.diff(t)<=.04)):raise ValueError('timing')
        v=np.rad2deg(a[:,1:]).reshape(-1,10,3)
        g=v.mean(1).astype('f')
        y=np.sqrt((v**2).sum(2).mean(1)).astype('f')
        path=dev/f'follow-{k}.npz'
        np.savez_compressed(path,t=t[9::10],g=g,y=y)
        log.append(dict(key=k,part='dev' if k.startswith('21-') else 'fit',retired=item['valid'],
                   gap_before=gap1,gap_after=gap2,raw_sha=sha(raw),sha=sha(path.read_bytes()),blocks=len(y)))
    print([(m['key'],m['blocks'],m['gap_before'],m['gap_after']) for m in log])
    (ROOT/'docs/v17/sources.json').write_text(json.dumps(log,indent=2)+'\n')

def follow(part):
    for m in json.loads((ROOT/'docs/v17/sources.json').read_text()):
        if m['part']!=part:continue
        path=ROOT/f"data/v17/follow-{m['key']}.npz"
        if sha(path.read_bytes())!=m['sha']:raise ValueError('input integrity')
        with np.load(path,allow_pickle=False) as z:yield m['key'],z['t'],z['g'],z['y']

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    prepare(p.parse_args().base)
