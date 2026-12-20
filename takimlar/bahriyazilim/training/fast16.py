"""Secondary analysis only. 20 ms versus block-constant inputs on the same vessel times."""
from pathlib import Path
import json,hashlib,csv,subprocess,argparse
import numpy as np
from src.task import ROOT
from src.predict09 import session
from src.fast16 import fast_input,decode,decide
from .eval12 import inputs
from .eval14 import datasets
from .cuts16 import PLAN

DOC=ROOT/'docs/v16/fast'
RANGE=(142_000_000,160_000_000)
NEW=('20-18-07','21-14-08')

def new_cuts(root):
    records=[]
    for key in NEW:
        start,stop=RANGE
        f=root/(key+'.raw')
        old=f.read_bytes()
        info=next(x for x in json.loads((ROOT/'docs/v16/cuts.json').read_text()) if x['key']==key)
        assert hashlib.sha256(old).hexdigest()==info['sha256'] and PLAN[key][0]+PLAN[key][1]<start
        src=root/f'fast-{key}.raw'
        headers=src.with_suffix('.headers')
        if not src.exists() or src.stat().st_size!=stop-start:
            url=f'https://canoe-data.s3.amazonaws.com/canoe-2025-08-{key}/imu/imu.csv'
            subprocess.run(['curl','-fsS','--max-time','180','--max-filesize',str(stop-start),'--retry','2',
                '--range',f'{start}-{stop-1}','-D',str(headers),url,'-o',str(src)],check=True)
        assert f'content-range: bytes {start}-{stop-1}/' in headers.read_text().lower()
        b=src.read_bytes()
        gap=(float(b.splitlines()[1].split(b',')[0])-float(old.splitlines()[-2].split(b',')[0]))/1e6
        assert gap>2 and len(b)==stop-start
        records.append(dict(key=key,offset=start,bytes=stop-start,gap_s=gap,sha256=hashlib.sha256(b).hexdigest()))
    return records

def prepare(root):
    records=new_cuts(root)
    prior=json.loads((ROOT/'docs/v16/cuts.json').read_text())
    for item in prior+records:
        key=item['key']
        pre='fast-' if item in records else ''
        b=(root/f'{pre}{key}.raw').read_bytes()
        assert hashlib.sha256(b).hexdigest()==item['sha256']
        a=np.loadtxt(b.splitlines()[1:-1],delimiter=',',usecols=(0,1,2,3))
        assert np.isfinite(a).all()
        t=(a[:,0]-a[0,0])/1.e6
        v=np.rad2deg(a[:,1:])
        assert abs(v*131.072-np.round(v*131.072)).max()<1.e-5
        ok=(np.diff(t,prepend=-.01)>0)&(np.diff(t,prepend=-.01)<=.04)
        start=np.arange(0,len(t)-309,500)
        idx=np.array([i for i in start if ok[i:i+310].all() and (abs(np.diff(t[i+9:i+310:10])-.1)<.06).all()])
        grid=idx[:,None]+np.arange(310)
        trip=v[grid]
        g=trip[:,:280].reshape(-1,140,2,3).mean(2).astype('f')
        y=np.sqrt((trip[:,210:].reshape(-1,10,10,3)**2).sum(3).mean(2))
        tt=t[grid[:,219::10]]
        dest=DOC/f'cut-{pre}{key}.npz'
        np.savez_compressed(dest,g=g,y=y,t=tt-tt[:,:1])
        if item in records:item.update(n=len(g),excluded=int(len(start)-len(g)))
        else:
            with np.load(ROOT/f'data/fresh16/{key}.npz') as z:
                np.testing.assert_allclose(z['y'][:,21:],y,rtol=1e-5)
                np.testing.assert_allclose(z['g'][:,:28],g.reshape(-1,28,5,3).mean(2),atol=1.e-5,rtol=1.e-5)
        item['cut']=dest.name
        item['cut_hash']=hashlib.sha256(dest.read_bytes()).hexdigest()
    (DOC/'cuts.json').write_text(json.dumps(prior+records,indent=2)+'\n')

def cases(tag):
    if tag in ('prior','seen'):
        for k,ix,g,y,t in datasets(tag):
            _,s=inputs(int(k[-2:]))
            hi=s[ix[:,None]+np.arange(-19,9),:15].reshape(-1,140,3)
            np.testing.assert_allclose(g[:,:28],hi.reshape(-1,28,5,3).mean(2),atol=1.e-5,rtol=1.e-5)
            yield k,hi,y,t
    else:
        for m in json.loads((DOC/'cuts.json').read_text()):
            if (tag=='extra')!=m['cut'].startswith('cut-fast-'):continue
            f=DOC/m['cut']
            assert hashlib.sha256(f.read_bytes()).hexdigest()==m['cut_hash']
            with np.load(f,allow_pickle=False) as z:yield m['key'],z['g'],z['y'],z['t']

def scores(models,g,coarse):
    # Independent leading views: no windows starting beyond the decision.
    assert g.ndim==3 and g.shape[1:]==(140,3)
    out=[]
    for j in range(9):
        x,s=fast_input(g[:,j*5:j*5+100],coarse)
        out.append(np.mean([decode(m.run(None,{'x':x})[0],s) for m in models],0))
    return np.stack(out,1)

def summary(z,y,t):
    slots=decide(z)
    a=np.flatnonzero(slots>=0)
    picked=y[a,slots[a]]
    slow=t[a,slots[a]]>.9000001
    lab=y[:,:9]<=1.5
    return dict(n=len(y),opportunities=int(((y<=1.5)&(t<=.9000001)).any(1).sum()),
         available8=int((lab&(t[:,:9]<=.9000001)).any(1).sum()),
         approved=len(a),wrong=int(sum(picked>1.5)),late=int(sum(slow)),correct=int(sum((picked<=1.5)&~slow)),
         mae=float(np.abs(z[:,:,0]-y[:,:9]).mean()),
         coverage=float((z[:,:,1]>=y[:,:9]).mean()),brier=float(((z[:,:,2]-lab)**2).mean()))

def compute():
    results=[]
    for name in ('coarse','fast'):
        nets=[]
        for seed in (1611,1612):
            f=f'v16/{name}-{seed}.onnx'
            meta=json.loads((DOC/f'{name}-{seed}.json').read_text())
            assert hashlib.sha256((ROOT/'model'/f).read_bytes()).hexdigest()==meta['sha256']
            nets.append(session(f))
        for tag in ('prior','seen','holdout','extra'):
            rows=[]
            for k,g,y,t in cases(tag):rows.append((scores(nets,g,name=='coarse'),y,t))
            results.append(dict(mode=name,group=tag,**summary(*(np.concatenate(c) for c in zip(*rows)))))
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prepare',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.prepare:prepare(a.prepare)
    rows=compute()
    for r in rows:print(r)
    if a.out:a.out.write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    else:
        ref=json.loads((DOC/'results.json').read_text())
        assert len(ref)==len(rows)
        for x,y in zip(rows,ref):
            for k,v in x.items():
                if isinstance(v,float):np.testing.assert_allclose(v,y[k],atol=1.e-5)
                else:assert v==y[k]
        print('fast16 OK')
