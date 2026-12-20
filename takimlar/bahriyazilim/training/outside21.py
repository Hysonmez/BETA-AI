"""Very short SENSE input check. No evaluation of adaptation possible at this length."""
from pathlib import Path
import argparse,json,hashlib,io
import numpy as np
from .replay21 import ROOT,report

def outside(folder=ROOT/'data/sense21'):
    m=json.loads((folder/'manifest.json').read_text())
    for s in m['segments']:
        p=folder/s['name']
        if p.parent!=folder:raise ValueError('bad filename')
        b=p.read_bytes()
        if hashlib.sha256(b).hexdigest()!=s['sha256']:raise ValueError('motion hash')
        with np.load(io.BytesIO(b),allow_pickle=False) as z:
            if set(z.files)!={'x','t_ns'} or z['x'].shape!=(s['rows'],6):raise ValueError('shape')
            yield p.stem,z['t_ns'],z['x']
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    report(p.parse_args().out,['outside'],external=outside)
