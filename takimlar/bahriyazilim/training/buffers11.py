"""Replay real DVL packets. Missing reference values never drive decisions."""
import hashlib, json
import numpy as np
from src.task import ROOT
from src.quality11 import DEADLINE, CAP, features
from .fetch11 import partition
from .external10 import blocks


def source(i, name):
    f = ROOT/'run/dmian'/f'{i}-{name}.npy'
    key = f'{partition(i)}/trajectory_{i:02d}/{name}_data.npy'
    h = json.loads((ROOT/'docs'/f'dm11-{i}.json').read_text())
    if hashlib.sha256(f.read_bytes()).hexdigest() != h[key]:
        raise ValueError('source mismatch')
    x = np.load(f, allow_pickle=False)
    if (not np.isfinite(x).all() or np.any(np.diff(x[:,-1]) <= 0)
            or x.shape[1] != {'ground_truth':14, 'dvl':13}.get(name,7)):
        raise ValueError('unexpected recording')
    return x


def windows(i, stride):
    imu, d, gt = [source(i,n) for n in ('imu1','dvl','ground_truth')]
    t = d[:,-1]
    # Last ten samples up to each packet. No sample later than the packet.
    k = np.searchsorted(imu[:,-1], t, side='right')-1
    idx = np.maximum(0,k[:,None] + np.arange(-9,1))
    rms = np.rad2deg(np.sqrt(np.mean(np.sum(imu[idx,3:6]**2, axis=2),axis=1)))
    valid = (k>=9) & (t-imu[k,-1]<=.06) & (t-imu[idx[:,0],-1]<=.18)
    p = np.searchsorted(gt[:,-1],t)
    j = p.clip(1,len(gt)-1)
    dt = gt[j,-1] - gt[j-1,-1]
    ref = gt[j-1,:2]+((t-gt[j-1,-1])/dt)[:,None]*(gt[j,:2]-gt[j-1,:2])
    y = np.linalg.norm(d[:,:2]-ref,axis=1)
    y[(p==0)|(p==len(gt))|(dt>.2)] = -1
    start = imu[0,-1]+2.
    for n,a in enumerate(np.arange(start,imu[-1,-1]-DEADLINE,stride)):
        lo, hi = np.searchsorted(t,a), np.searchsorted(t,a+DEADLINE,side='right')
        if hi-lo < 1 or hi-lo > CAP or not valid[lo:hi].all():
            yield n,None
            continue
        sl = slice(lo,hi)
        yield n,(t[sl]-a, d[sl,:3], rms[sl], y[sl])


def prepare(i):
    pending = list(windows(i,5.))
    parsed = [(n,row) for n,row in pending if row is not None]
    if not parsed:
        raise ValueError('no sensor windows')
    ix = np.array([n for n,_ in parsed])
    lengths = np.array([len(row[0]) for _,row in parsed])
    times,velocity,gyro,err = [np.concatenate(a) for a in zip(*(row for _,row in parsed))]
    np.savez_compressed(ROOT/'data'/f'packets11-{i}.npz', ix=ix,total=len(pending),
                        lengths=lengths,t=times,velocity=velocity,rms=gyro,error=err)
    # Reuse V1.0 request origins. Compare simultaneous secondary IMUs as an audit.
    end,center,g,speed=blocks(source(i,'imu1'))
    starts=np.arange(19,len(end)-11,50)
    ix=np.array([j for j in starts if np.all(abs(np.diff(end[j-19:j+12])-.1)<=.06)])
    targets=ix[:,None]+np.arange(2,12)
    h=ix[:,None]+np.arange(-19,10)
    out=dict(ix=ix,g=g[h],speed=speed[targets],t=end[targets]-end[targets[:,:1]],
             excluded=len(starts)-len(ix))
    for name in ('imu2','imu3'):
        _,ct,_,s=blocks(source(i,name))
        r=np.searchsorted(ct,center[targets]).clip(1,len(ct)-1)
        r-=abs(ct[r-1]-center[targets])<abs(ct[r]-center[targets])
        out[name]=np.where(abs(ct[r]-center[targets])<=.06,s[r],-1.)
    np.savez_compressed(ROOT/'data'/f'motion11-{i}.npz',**out)


if __name__=='__main__':
    import sys
    for i in map(int,sys.argv[1:]):
        prepare(i)
