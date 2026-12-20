"""Recorded IMU1 windows for full-lead batch-one replay. No generated timestamps.

Use continuous() or streams() on the device. Rebuilding and checking against prior versions
uses local source archives only and never persists absolute time or positions.
"""
import argparse
from pathlib import Path
import hashlib
import io
import json

import numpy as np


ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/flow19'
COUNTS=(18,49,28,44,34)
KEYS=tuple(f'DMIAN-{i:02d}' for i in range(1,6))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def validate(ix,t,x,n):
    count=(n-1)*500+300
    if (ix.shape!=(n,) or ix.dtype!=np.int64 or t.shape!=(count,) or t.dtype!=np.int64
            or x.shape!=(count,3) or x.dtype!=np.float32 or not np.isfinite(x).all()
            or np.max(np.abs(x))>1000 or not np.array_equal(ix,19+50*np.arange(n))):
        raise ValueError('unexpected request, shape, dtype or range')
    dt=np.diff(t)
    ends=np.diff(t[9::10])
    if (t[0]!=0 or np.any(dt<=0)
            or np.any(ends<40_000_000) or np.any(ends>160_000_000)):
        raise ValueError('clock or block discontinuity')
    return dict(samples=count,min_sample_ns=int(dt.min()),max_sample_ns=int(dt.max()),
                min_block_ns=int(ends.min()),max_block_ns=int(ends.max()),
                block_intervals=int(ends.size))


def continuous(folder=DATA):
    """Yield key, ix, t_ns, x_dps. t_ns is relative to each voyage's first packet.

    t_ns has shape (N,), x_dps (N,3). Request i begins after block ix[i].
    Every intervening reading is retained until the final target has closed.
    """
    folder=Path(folder)
    records=json.loads((folder/'manifest.json').read_text())
    if [r['key'] for r in records]!=list(KEYS):
        raise ValueError('incomplete or reordered recordings')
    for k,n,r in zip(KEYS,COUNTS,records):
        blob=(folder/(k+'.npz')).read_bytes()
        if r['n']!=n or r['sha256']!=digest(blob):
            raise ValueError('flow checksum: '+k)
        with np.load(io.BytesIO(blob),allow_pickle=False) as z:
            if set(z.files)!={'ix','t','x'}:
                raise ValueError('unexpected fields')
            ix,t,x=(z[name] for name in ('ix','t','x'))
        validate(ix,t,x,n)
        yield k,ix,t,x


def cut(ix,t,x):
    indices=(ix[:,None]-19)*10+np.arange(300)
    return t[indices],x[indices]


def streams(folder=DATA):
    """300-sample requests only. For uninterrupted readings use continuous()."""
    for key,ix,time,h in continuous(folder):
        t,x=cut(ix,time,h)
        yield key,ix,t,x


def compare(k,ix,t,x):
    # All labels are for verification only. None are present in the output NPZ.
    i=int(k[-2:])
    with np.load(ROOT/f'data/motion11-{i}.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(ix,z['ix'])
        g,y,clock=z['g'],z['speed'][:,:9],z['t'][:,:9]
    a=x.astype(np.float64).reshape(len(ix),30,10,3)
    speed=np.sqrt(np.sum(a[:,21:]**2,axis=3).mean(axis=2))
    mean=a[:,:29].mean(axis=2)
    delay=(t[:,219::10]-t[:,219:220])*1.e-9
    np.testing.assert_allclose(mean,g,atol=2.e-5,rtol=1.e-5)
    np.testing.assert_allclose(speed,y,atol=2.e-5,rtol=1.e-5)
    np.testing.assert_array_equal(speed<=1.5,y<=1.5)
    np.testing.assert_allclose(delay,clock,rtol=0,atol=1.01e-9)
    np.testing.assert_array_equal(delay<=.9000001,clock<=.9000001)
    with np.load(ROOT/f'data/confirm17/{k}.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ix'],ix)
        np.testing.assert_array_equal(z['x'][:,:,:3],x[:,120:288])
        np.testing.assert_array_less(np.abs(z['ns']-(t[:,120:288]-t[:,120:121])),2)
        np.testing.assert_array_less(np.abs(z['start'][:,:9]-(t[:,210::10]-t[:,120:121])),2)
    return dict(gyro_max_abs=float(abs(mean-g).max()),rms_max_abs=float(abs(speed-y).max()),
                delay_max_abs_ns=float(1.e9*abs(delay-clock).max()))


def build(folder,out):
    out.mkdir(parents=True,exist_ok=False)
    records=[]
    for i,(k,n) in enumerate(zip(KEYS,COUNTS),1):
        path=folder/f'{i}-imu1.npy'
        sha=digest(path.read_bytes())
        known=json.loads((ROOT/f'docs/dm11-{i}.json').read_text())
        if sha!=known[f'test/trajectory_{i:02d}/imu1_data.npy']:
            raise ValueError('DMIAN source')
        data=np.load(path,allow_pickle=False)
        time=data[:,6]
        if not np.isfinite(time).all() or not np.all(np.diff(time)>0):
            raise ValueError('source clock')
        ix=19+np.arange(n,dtype=np.int64)*50
        j=slice(0,(n-1)*500+300)
        t=np.rint((time[j]-time[0])*1.e9).astype('<i8')
        x=np.rad2deg(data[j,3:6]).astype('<f4')
        report=validate(ix,t,x,n)
        ref=compare(k,ix,*cut(ix,t,x))
        target=out/(k+'.npz')
        np.savez_compressed(target,ix=ix,t=t,x=x)
        records.append(dict(key=k,n=n,source_sha256=sha,sha256=digest(target.read_bytes()),
                            **report,**ref))
    (out/'manifest.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',type=Path)
    p.add_argument('--out',type=Path,default=DATA)
    p.add_argument('--compare',action='store_true')
    args=p.parse_args()
    if args.build:
        build(args.build,args.out)
    for key,ix,t,x in streams(args.out):
        if args.compare:
            compare(key,ix,t,x)
        print(key,len(ix),'verified')
