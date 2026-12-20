"""Fetch public DMIAN arrays at a fixed revision. Never include raw data in a release."""
import argparse, concurrent.futures, hashlib, json, subprocess
from pathlib import Path
import numpy as np
from .dmfetch09 import REV

ROOT = Path(__file__).resolve().parents[1]

def partition(i):
    if i not in range(1,14):
        raise ValueError("unknown recording")
    return 'test' if i <= 5 else 'train' if i <= 11 else 'val'

def fetch(pair):
    i, name = pair
    key = f"{partition(i)}/trajectory_{i:02d}/{name}_data.npy"
    path = ROOT / 'run/dmian' / f'{i}-{name}.npy'
    manifest = ROOT / 'docs' / f'dm11-{i}.json'
    if not path.is_file():
        url = f'https://huggingface.co/datasets/matkodu/dmian-dataset/resolve/{REV}/{key}'
        tmp = path.with_suffix('.part')
        subprocess.run(['curl','-fsSL','--proto','=https','--max-filesize','12000000',
            '--max-time','100','--retry','3','-o',str(tmp),url],check=True)
        tmp.replace(path)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if manifest.exists() and json.loads(manifest.read_text())[key]!=digest:
        raise ValueError(f'changed source {key}')
    return key, digest

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['prior','fit','confirm'])
    group=p.parse_args().split
    (ROOT/'run/dmian').mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for i in {'prior':range(1,6),'fit':range(6,12),'confirm':range(12,14)}[group]:
            h=dict(pool.map(fetch,[(i,n) for n in ['imu1','imu2','imu3','dvl','ground_truth']]))
            (ROOT/'docs'/f'dm11-{i}.json').write_text(json.dumps(h,indent=2)+'\n')
            print('verified',i,flush=True)
