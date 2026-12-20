"""Compact six-axis replay inputs, original relative timing, no navigation data."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from src.refine110 import ROOT

DATA=ROOT/'data/refine110'


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(key,folder=DATA):
    manifest=json.loads((folder/'manifest.json').read_text())
    if key not in manifest or Path(key).name!=key:
        raise ValueError('unknown six-axis source')
    blob=(folder/(key+'.npz')).read_bytes()
    m=manifest[key]
    if m['sha256']!=sha(blob):
        raise ValueError('checksum')
    with np.load(io.BytesIO(blob),allow_pickle=False) as z:
        if set(z.files)!={'ix','x','y','t','lead'}:
            raise ValueError('fields')
        ix,x,y,t,lead=[z[k] for k in ('ix','x','y','t','lead')]
    n=m['n']
    if (x.shape!=(n,280,6) or x.dtype!=np.float32 or ix.shape!=(n,) or t.shape!=(n,10)
            or y.shape!=t.shape or lead.shape!=(n,9) or np.any(lead<=20) or np.any(y<0)
            or np.any(np.diff(ix)<50) or np.any(abs(np.diff(t)-.1)>.061) or np.any(t[:,0]!=0)
            or not all(np.isfinite(q).all() for q in (x,y,t,lead))):
        raise ValueError('clip alignment')
    return ix,x,y,t,lead


def clips(key,ix,folder=DATA):
    old,x,*_=read(key,folder)
    if not np.array_equal(old,ix):
        raise ValueError('incorrect request indices')
    return x


def dmdata(dm,i,s=1):
    if i not in (1,2,3,4,5,12,13) or s not in (1,2,3):
        raise ValueError('evaluation only')
    part='test' if i<6 else 'val'
    path=dm/f'{i}-imu{s}.npy'
    digest=sha(path.read_bytes())
    if digest!=json.loads((ROOT/f'docs/dm11-{i}.json').read_text())[f'{part}/trajectory_{i:02d}/imu{s}_data.npy']:
        raise ValueError('IMU source')
    a=np.load(path,allow_pickle=False)
    ix=np.arange(19,len(a)//10-11)
    return np.c_[np.rad2deg(a[:,3:6]),a[:,:3]],a[:,6]-a[0,6],ix,digest


def wave(waves,item):
    key=('fast-' if item['cut'].startswith('cut-fast-') else '')+item['key']
    b=(waves/f'{key}.raw').read_bytes()
    if sha(b)!=item['sha256']:
        raise ValueError('CANOE source')
    a=np.loadtxt(b.splitlines()[1:-1],delimiter=',',usecols=range(7))
    t=(a[:,0]-a[0,0])*1.e-6
    j=np.arange(0,len(t)-309,10)
    ends=t[j[:,None]+np.arange(9,310,10)]
    bad=np.cumsum(np.r_[0,(np.diff(t,prepend=-.01)>.04).astype(int)])
    ok=(np.abs(np.diff(ends)-.1)<.06).all(1)&(bad[j+310]==bad[j])
    ix=j[ok]//10+19
    return np.c_[np.rad2deg(a[:,1:4]),a[:,4:]],t,ix,sha(b)


def all_records(dm,waves):
    for i in (1,2,3,4,5,12,13):
        yield 'prior' if i<6 else 'seen',f'DMIAN-{i:02d}',*dmdata(dm,i)
    for row in json.loads((ROOT/'docs/v16/fast/cuts.json').read_text()):
        extra=row['cut'].startswith('cut-fast-')
        yield 'extra' if extra else 'canoe',('fast-' if extra else '')+row['key'],*wave(waves,row)


def targets(h,t,ix):
    start=(ix[:,None]+2+np.arange(10))*10
    v=h[start[:,:,None]+np.arange(10),:3]
    y=np.sqrt(np.square(v).sum(-1).mean(-1))
    done=t[start+9]
    dt=done-done[:,:1]
    lead=(t[start[:,:9]]-t[start[:,:9]-11])*1.e3
    return y,dt,lead


def build(dm,waves,folder):
    folder.mkdir(parents=True,exist_ok=False)
    manifest={}
    for family,key,h,t,orig,digest in all_records(dm,waves):
        if not np.all(np.diff(t)>0) or not np.isfinite(h).all():
            raise ValueError('record')
        ix=orig[(orig-19)%50==0]
        y,dt,lead=targets(h,t,ix)
        x=h[(ix[:,None]-19)*10+np.arange(280)].astype('f')
        if family in ('prior','seen'):
            f=ROOT/f'data/motion11-{int(key[-2:])}.npz'
            fields=('speed','t')
        else:
            f=ROOT/f'docs/v16/fast/cut-{key}.npz'
            fields=('y','t')
        with np.load(f,allow_pickle=False) as z:
            if 'ix' in z.files:
                np.testing.assert_array_equal(ix,z['ix'])
            else:
                np.testing.assert_allclose(x[:,:,:3].reshape(len(ix),140,2,3).mean(2),z['g'],atol=2.e-5,rtol=2.e-5)
            np.testing.assert_allclose(y,z[fields[0]],atol=.00002)
            np.testing.assert_allclose(dt,z[fields[1]],atol=.00001)
        if family!='extra':
            with np.load(ROOT/f'data/confirm17/{key}.npz',allow_pickle=False) as z:
                np.testing.assert_array_equal(x[:,120:,:3],z['x'][:,:160,:3])
                np.testing.assert_allclose(x[:,120:,3:]-x[:,120:121,3:],z['x'][:,:160,3:],atol=2.e-6)
        out=folder/f'{key}.npz'
        np.savez_compressed(out,x=x,y=y,t=dt,ix=ix,lead=lead)
        manifest[key]=dict(group=family,n=len(ix),source=digest,sha256=sha(out.read_bytes()))
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--build',nargs=2,type=Path)
    p.add_argument('--out',type=Path,default=DATA)
    a=p.parse_args()
    if a.build:
        build(*a.build,a.out)
    for key in json.loads((a.out/'manifest.json').read_text()):
        print(key,len(read(key,a.out)[0]))
