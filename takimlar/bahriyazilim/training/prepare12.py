"""Convert verified DMIAN IMU1 to local relative-time 20/50 ms summaries."""
import json
import hashlib
import sys
import numpy as np
from pathlib import Path
from src.adapt12 import summarize
from src.task import ROOT
from .fetch11 import partition


def prepare(i,folder):
    f=folder/f'{i}-imu1.npy'
    digest=json.loads((ROOT/'docs'/f'dm11-{i}.json').read_text())
    key=f'{partition(i)}/trajectory_{i:02d}/imu1_data.npy'
    if hashlib.sha256(f.read_bytes()).hexdigest()!=digest[key]:
        raise ValueError('source changed')
    x=np.load(f,allow_pickle=False)
    if np.any(np.diff(x[:,-1])<=0) or not np.isfinite(x).all():
        raise ValueError('invalid source')
    t=x[9::10,-1]
    h=summarize(np.rad2deg(x[:10*len(t),3:6]).reshape(-1,10,3))
    np.savez_compressed(ROOT/'data'/f'cal12-{i}.npz',t=t-t[0],h=h)


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'run/dmian'
    for i in range(1,14):
        prepare(i,folder)
