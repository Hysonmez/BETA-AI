"""Validate V2.1 locked inputs, prior decisions, same-time outcome labels and replays."""
import argparse,csv,hashlib,json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from src.upgrade21 import Delivery
from .clock20 import audit
from .replay21 import DOC,ROOT,ALL,run,old_results
from .study20 import verify as verify20

SIX=('prior','seen','holdout','new')
PROFILES=('adaptive','fixed','cautious','cautious_fixed')
def records(root):
    with (root/'requests.csv').open() as f:
        for r in csv.DictReader(f):yield r

def key(r):return r['group'],r['key'],int(r['ix'])

def decision(r):
    return tuple(r[k] for k in ('baseline_slot','old_slot','old_yes','old_ok','slot','yes','ok',
                  'reachable','closed','n_mild','n_rough','source'))

def verify(root):
    verify20()
    for line in (DOC/'locked.sha256').read_text().splitlines():
        digest,name=line.split('  ',1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('changed input '+name)
    ref=old_results()
    out={}
    for profile in PROFILES:
        expected={k for k in ref if profile=='adaptive' or k[0] in SIX}
        run=root/profile
        data={}
        previous=None
        for r in records(run):
            k=key(r)
            if k in data or ref[k]!=tuple(int(r[v]) for v in ('old_slot','old_yes','baseline_slot')):
                raise ValueError('reference alignment')
            closed=int(r['closed'])
            if (closed and (previous is None or previous[0]!=k[:2] or previous[1]+1!=closed)):
                raise ValueError('bad request history')
            previous=(k[:2],closed)
            if max(int(r['n_mild']),int(r['n_rough']))>min(48,closed):raise ValueError('memory leak')
            if not 0<=int(r['slot'])<=8:raise ValueError('bad slot')
            ok=float(r['truth'])<=1.5 and float(r['delay'])<=.9000001
            if bool(int(r['ok']))!=ok:raise ValueError('label')
            if int(r['yes']) and not 0<=float(r['mean'])<=float(r['upper'])<=1.5:
                raise ValueError('bound')
            if k[0] not in SIX and (r['yes']!=r['old_yes'] or r['slot']!=r['old_slot']):
                raise ValueError('changed three-axis path')
            data[k]=decision(r)
        if set(data)!=expected:raise ValueError('coverage')
        out[profile]=data
    return out

def main(full):
    d=verify(DOC/'replay')
    print('traces',{k:len(v) for k,v in d.items()})
    print('clock',audit(Delivery))
    if full:
        with TemporaryDirectory() as t:
            p=Path(t)/'repeat'
            run(p,(*ALL,'new'))
            if verify(p)!=d:raise ValueError('prediction mismatch')
        print('All V2.1 decisions reproduced.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--full',action='store_true')
    main(p.parse_args().full)
