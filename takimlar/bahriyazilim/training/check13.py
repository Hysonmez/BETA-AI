"""Run the audit without network, PyTorch, vendor SDK or a physical device."""
import argparse
import json
import csv
import numpy as np
from src.task import ROOT
from . import board13,doppler13,replay13
from .jury11 import verify

REF=ROOT/'docs/denetim13'

def compare(a,b,path='root'):
    if isinstance(a,dict) and isinstance(b,dict) and a.keys()==b.keys():
        for k in a:
            compare(a[k],b[k],path+'/'+k)
    elif isinstance(a,list) and isinstance(b,list) and len(a)==len(b):
        for j,(u,v) in enumerate(zip(a,b)):
            compare(u,v,f'{path}/{j}')
    elif isinstance(a,float) and isinstance(b,(float,int)):
        np.testing.assert_allclose(a,b,atol=2e-5,rtol=2e-5,err_msg=path)
    elif a!=b:
        raise ValueError('different result at '+path)

def run(fast=False):
    out=ROOT/'run/replay13'
    out.mkdir(exist_ok=True,parents=True)
    for file in ('dosyalar.sha256','docs/plan13.sha256','docs/plan12.sha256'):
        verify(ROOT/file)
    board=board13.summary()
    (out/'board.json').write_text(json.dumps(board,allow_nan=False,indent=2)+'\n')
    info=doppler13.run(out)
    result=info['nested']['total']['methods']['nested']
    print('Doppler',info['oof']['n'],result['wins'],result['losses'],result['same'],result['gain'])
    names=['board','doppler']
    csv_names=['doppler']
    if not fast:
        replay13.run(out)
        names.append('timing')
        csv_names+=list(replay13.GROUPS)
    for name in names:
        path=name+'.json'
        compare(json.loads((REF/path).read_text()),json.loads((out/path).read_text()),name)
    for name in csv_names:
        path=name+'.csv'
        def decisions(folder):
            with (folder/path).open() as f:
                for row in csv.DictReader(f):
                    yield tuple(row[k] for k in row if k in ('trip','request','voyage','origin','slot',
                                'slow','neural','rank','nested') or k.endswith('_slot'))
        if list(decisions(out))!=list(decisions(REF)):
            raise ValueError('changed decisions in '+path)
    print('OK',names,csv_names)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fast',action='store_true',help='Skip timing replay')
    run(p.parse_args().fast)
