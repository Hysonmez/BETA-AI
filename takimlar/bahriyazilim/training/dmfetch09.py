"""Read only numerical arrays from the public DMIAN test partition. Do not publish raw tracks."""
from pathlib import Path
import subprocess,concurrent.futures,numpy as np,hashlib,json
REV='2b26499bfd121d593760a967046e34332720411d'
ROOT=Path('run/dmian')
def fetch(pair):
    i,name=pair
    rel=f'test/trajectory_{i:02d}/{name}_data.npy'
    p=ROOT/f'{i}-{name}.npy'
    if not p.exists():
        url=f'https://huggingface.co/datasets/matkodu/dmian-dataset/resolve/{REV}/{rel}'
        subprocess.run(['curl','-fsSL','--max-filesize','10000000','--max-time','160','--retry','2','-o',str(p),url],check=True)
    a=np.load(p,allow_pickle=False)
    print(i,name,a.shape,a.dtype,flush=True)
    return rel,hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        data=dict(pool.map(fetch,[(i,n) for i in range(1,6) for n in ['imu1','imu2','imu3','ground_truth','dvl']]))
    Path('docs/dm-sources09.json').write_text(json.dumps(data,indent=2)+'\n')
