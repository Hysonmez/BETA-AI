"""Assemble only allowlisted, non-test trajectories. Hash the normalized motion arrays."""
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np

def merge(sources,dest):
    dest.mkdir(parents=True,exist_ok=False)
    merged={}
    for folder in sources:
        for name,digest in sorted(json.loads((folder/'fit.json').read_text()).items()):
            path=folder/name
            if (name in merged or Path(name).name!=name or not name.endswith('.npz')
                or json.loads((Path(__file__).resolve().parents[1]/'docs/v20/sources/train.json').read_text()).get(name)!=digest
                or hashlib.sha256(path.read_bytes()).hexdigest()!=digest):
                raise ValueError('unknown data or digest '+name)
            with np.load(path,allow_pickle=False) as z:
                x,t=z['x'],z['t_ns']
                if (set(z.files)!={'t_ns','x'} or x.shape!=(len(t),6) or len(t)<220
                    or not np.isfinite(x).all() or not (np.diff(t)>0).all()
                    or not 9.e6<np.mean(np.diff(t))<11.e6):
                    raise ValueError('not a compatible sequence')
            shutil.copyfile(path,dest/name)
            merged[name]=digest
    (dest/'fit.json').write_text(json.dumps(merged,indent=2)+'\n')
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('dest',type=Path)
    a.add_argument('sources',nargs='+',type=Path)
    p=a.parse_args()
    merge(p.sources,p.dest)
